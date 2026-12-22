import Foundation
import Combine

@MainActor
final class Remote: ObservableObject {
    @Published private(set) var state: Snapshot?
    @Published private(set) var owns = false
    @Published private(set) var pending = ""
    @Published private(set) var message = ""
    @Published private(set) var searching = true
    @Published private(set) var endpoint = UserDefaults.standard.string(forKey:"endpoint") ?? "snappy.local:8080"
    @Published var selected: Routine?
    @Published var speed = 0.5
    @Published var seconds = 2.0
    @Published private(set) var drive = Drive.neutral
    @Published private(set) var armInput = ArmInput.still
    @Published private(set) var uncertain = false
    private var socket: URLSessionWebSocketTask?
    let shutdownKey = ShutdownKey()
    private(set) var connectionID = 0
    @Published private(set) var shutdownNotice = ""
    @Published private(set) var powerTraceEntries: [PowerTrace.Archive.Entry] = []
    var powerTraceFile: URL? { powerTraceEntries.first?.url }
    @Published private(set) var powerTraceSaveFailed = false
    private let powerTraceArchive: PowerTrace.Archive
    private let powerTraceWriter = DispatchQueue(label:"Snappy.PowerTrace", qos:.utility)
    private var powerTrace: PowerTrace.Buffer
    private var foreground = false
    private var nextTry = 0.0, lastFrame = 0.0, requested = 0.0, lastSend = 0.0
    private var sending = false
    private struct TelemetryHold {
        let frame: Int
        let boot: String?
        var acknowledged = false
        var reclaim = false
    }
    private var telemetryHold: TelemetryHold?
    // A take cannot start on a different Hold after a fault or reconnect.
    private(set) var holdID = 0
    private(set) var filmInterruptions = 0
    var active: Bool { foreground }
    private var now: Double { ProcessInfo.processInfo.systemUptime }
    var online: Bool { state != nil && now-lastFrame < 0.6 }
    var djFrameAge: Double { now-lastFrame }
    var freshForSteeringCue: Bool {
        online && now-lastFrame < 0.24 && state?.imu_paused != true && state?.position_retry != true
    }
    var ready: Bool { foreground && online && pending.isEmpty && !uncertain && state?.warning == nil }
    var lowering: Bool { pending == "lower" || state?.lowering == true }
    // Either recovery command may be requested after reconnect. Neither grants ownership.
    var canHold: Bool {
        foreground && online && !lowering && pending != "stop" && pending != "hold" &&
            pending != "torque_on" && state?.controllable == true
    }
    var canLower: Bool {
        guard foreground, online, !lowering, pending != "stop", pending != "torque_on",
              let state else { return false }
        return state.controllable || !state.leftOn.isEmpty
    }
    var canStop: Bool {
        guard let state else { return false }
        return pending != "stop" && (!state.released || owns || uncertain)
    }
    var canArm: Bool { ready && state?.released == true && !owns && !uncertain && state?.shutdown_pending != true }
    var shutdownHint: String? {
        guard foreground, online, let s = state else { return "Connect to Snappy to shut down the Pi." }
        if pending == "shutdown" || s.shutdown_pending == true { return "Shutdown requested. Keep power connected." }
        guard pending.isEmpty, !owns, !uncertain, s.released, s.missing.isEmpty else {
            return "Wait for confirmed torque off and all 22 servos."
        }
        guard let paired = s.shutdown_key else { return "Pi shutdown needs the paired runtime update." }
        guard paired == shutdownKey?.identity else { return "This phone isn’t paired for shutdown." }
        guard s.shutdown_challenge != nil else { return "Waiting for the Pi…" }
        return nil
    }
    func shutdown(connection:Int) {
        guard connection == connectionID, shutdownHint == nil, let challenge = state?.shutdown_challenge,
              let signature = shutdownKey?.sign(challenge) else { return }
        shutdownNotice = ""
        request("shutdown",["challenge":challenge,"signature":signature])
    }
    var canRun: Bool { ready && owns && state?.mode == "hold" }
    var steering: Bool { ready && owns && state?.walking == true }
    var carrying: Bool { steering && state?.handover?.carrying == true }
    var canOffer: Bool { canRun && state?.neutral_pose != nil }
    var raceManualReady: Bool {
        guard let s = state else { return false }
        return ready && owns && freshForSteeringCue && drive == .neutral && armInput == .still &&
            s.missing.isEmpty && !s.imuWaiting && !s.lowering && s.shutdown_pending != true
    }
    func raceOffer() {
        guard raceManualReady, canOffer, let s = state, s.neutral_pose == "down",
              s.handover == nil, s.routines.contains(.carryStride) else { return }
        selected = .carryStride
        run(.carryStride)
    }
    func raceClawsDown() {
        guard raceManualReady, let s = state else { return }
        if let h = s.handover {
            guard s.mode == "policy", h.owner, ["ready","open"].contains(h.phase),
                  h.actions.contains("finish") else { return }
            handover("finish")
        } else if canRun && (s.neutral_pose == "up" || s.parkedRaceOffer) {
            posture("home")
        }
    }
    func runPercent(_ routine: Routine) -> Int? {
        if routine == .roll { return state?.roll_percent }
        if routine == .backflip { return state?.backflip_percent }
        if routine.script { return state?.rave_percent == 51 ? 51 : nil }
        if routine == .raisedWalk || routine == .carryStride, let trial = state?.gait_trial_percent { return trial }
        guard let limit = state?.limits?.policy_percent, (0...100).contains(limit) else { return nil }
        return Int(limit.rounded())
    }
    var canConfirmRun: Bool {
        guard let selected, selected.confirmedRun, canRun, runPercent(selected) != nil,
              state?.routines.contains(selected) == true else { return false }
        if selected == .recover { return state?.back_ready == true && state?.neutral_pose == nil }
        return state?.neutral_pose == "down"
    }
    var timedTrial: Bool {
        (selected == .smoothSwing || selected == .wideDance) &&
            state?.timed_return == true && state?.neutral_pose != nil
    }
    var status: String {
        guard let s = state else { return shutdownNotice.isEmpty ? (searching ? "Searching…" : "Offline") : "Check Pi" }
        if s.shutdown_pending == true || pending == "shutdown" { return "Shutting down…" }
        if pending == "stop" { return "Releasing torque…" }
        if lowering { return "Lowering…" }
        if telemetryHold != nil { return "Waiting for Hold confirmation…" }
        if !s.leftOn.isEmpty { return "Torque left on" }
        if uncertain || !s.torque_unknown.isEmpty { return "Check torque" }
        if !pending.isEmpty { return "Waiting for Pi…" }
        if s.released { return "Torque off" }
        if s.imuWaiting && s.warning == nil { return "IMU recovering…" }
        if !owns { return s.mode == "hold" ? "Holding · torque on" : "Monitoring · " + s.mode }
        return s.mode == "policy" ? Routine.allCases.first { $0.playbackID == s.policy }?.title ?? "Policy" : s.mode.capitalized
    }

    init(powerTraceURL: URL = PowerTrace.Archive.defaultURL) {
        let archive = PowerTrace.Archive(legacyURL: powerTraceURL)
        let existing = archive.entries()
        powerTraceArchive = archive
        powerTrace = PowerTrace.Buffer(archived: !existing.isEmpty)
        powerTraceEntries = existing
        #if DEBUG
        if CommandLine.arguments.contains("-simulatedPi") { endpoint = "127.0.0.1:18080" }
        #endif
    }

    static func url(_ address: String) -> URL? {
        guard address.range(of:"^[A-Za-z0-9.-]+(:[0-9]{1,5})?$",options:.regularExpression) != nil,
              var c = URLComponents(string:"ws://" + address), c.host != nil,
              (1...65535).contains(c.port ?? 8080) else { return nil }
        c.port = c.port ?? 8080
        c.path = "/ws"
        return c.url
    }

    func configure(_ address: String, connect: Bool) {
        guard pending != "shutdown", !owns, state == nil || state?.released == true,
              Self.url(address) != nil else { return }
        close()
        shutdownNotice = ""
        endpoint = address
        UserDefaults.standard.set(address, forKey:"endpoint")
        searching = connect
        nextTry = 0
        tick()
    }

    func activate(_ active: Bool) {
        foreground = active
        if !active {
            close()
        } else {
            nextTry = 0
            tick()
        }
    }

    private func close(recognized: Bool = true, loss: PowerTrace.Loss? = nil) {
        if pending == "shutdown" {
            shutdownNotice = "Shutdown unconfirmed. Keep power connected and check the Pi."
        }
        // Never request a torque cut on loss of focus, stale frames or transport errors.
        // A hold also zeros the Pi's walk command. Bypass the freshness gate here:
        // telemetry may have stalled while the outgoing side still works.
        let shouldHold = recognized && owns && !lowering && pending != "stop"
        let finishing = ["hold", "lower", "stop"].contains(pending)
        if owns || finishing || state?.released == false { uncertain = true }
        if shouldHold && pending != "hold" { send(["op":"hold"]) }
        if shouldHold || finishing { socket?.finishAfterCommand() }
        else { socket?.cancel(with:.goingAway,reason:nil) }
        filmInterruptions += 1
        socket = nil
        armInput = .still
        state = nil
        pending = ""
        telemetryHold = nil
        owns = false
        drive = .neutral
        sending = false
        nextTry = now + (recognized && loss != nil ? 0.6 : 2)
        guard let trace = powerTrace.finish(loss, now: now, lastFrame: lastFrame) else { return }
        powerTraceWriter.async { [weak self, archive = powerTraceArchive] in
            let entries = try? archive.save(trace)
            Task { @MainActor in
                if let entries { self?.powerTraceEntries = entries }
                self?.powerTraceSaveFailed = entries == nil
            }
        }
    }

    func tick() {
        guard foreground, searching else { return }
        if socket == nil {
            guard now >= nextTry, let url = Self.url(endpoint) else { return }
            #if DEBUG && targetEnvironment(simulator)
            let filmTest = endpoint == "127.0.0.1:18080" && CommandLine.arguments.contains("-filmFixture")
            let ws = URLSession.shared.webSocketTask(with:filmTest ? url.appendingPathComponent("film") : url)
            #else
            let ws = URLSession.shared.webSocketTask(with:url)
            #endif
            connectionID += 1
            socket = ws
            lastFrame = now
            ws.resume()
            receive(ws)
            return
        }
        if waitForTelemetryHold() { return }
        if now-lastFrame >= (state == nil ? 6 : 0.6) {
            close(loss: .telemetryTimeout)
            return
        }
        if !pending.isEmpty && now-requested > 10 {
            close(loss: .commandTimeout)
            return
        }
        let period = carrying && armInput != .still ? 0.035 : 0.08
        guard owns, online, pending != "stop", !sending, now-lastSend >= period else { return }
        if !steering { drive = .neutral }
        lastSend = now
        sending = true
        send(steering ? command : ["op":"heartbeat"], pulse:true)
    }

    private func waitForTelemetryHold() -> Bool {
        guard socket != nil else { return false }
        if telemetryHold != nil {
            if now-requested >= 0.9 || now-lastFrame >= 1.5 {
                close(loss: online ? .commandTimeout : .telemetryTimeout)
            }
            return true
        }
        guard let state, now-lastFrame >= 0.6, owns, pending.isEmpty,
              state.controllable, !state.lowering, state.leftOn.isEmpty, state.torque_unknown.isEmpty else { return false }
        telemetryHold = .init(frame:state.frames,boot:state.power?.boot_id)
        filmInterruptions += 1
        drive = .neutral
        armInput = .still
        request("hold")
        return true
    }

    private func receive(_ ws: URLSessionWebSocketTask) {
        ws.receive { [weak self] result in
            Task { @MainActor in
                guard let self, self.socket === ws else { return }
                var loss = PowerTrace.Loss.receiveError
                do {
                    let data: Data
                    switch try result.get() {
                    case .string(let text): data = Data(text.utf8)
                    case .data(let bytes): data = bytes
                    @unknown default: self.close(loss: .invalidMessage); return
                    }
                    loss = .invalidMessage
                    let packet = try JSONDecoder().decode(Packet.self,from:data)
                    if let s = packet.state {
                        guard s.recognized else { self.message = "Unexpected robot"; self.close(recognized:false); return }
                        self.update(s)
                        guard self.socket === ws else { return }
                    }
                    if let reply = packet.reply {
                        if self.telemetryHold != nil {
                            if reply.hasPrefix("hold:") {
                                guard reply == "hold: holding" else { self.close(loss:.telemetryTimeout); return }
                                self.telemetryHold?.acknowledged = true
                                self.confirmTelemetryHold()
                            }
                            self.receive(ws)
                            return
                        }
                        if reply.hasPrefix(self.pending + ":") || reply.hasPrefix("busy") {
                            if self.pending == "shutdown" {
                                self.shutdownNotice = reply == "shutdown: accepted"
                                    ? "Pi accepted shutdown. Confirm it has halted before unplugging the battery."
                                    : "Shutdown declined. " + reply
                                self.pending = ""
                                if reply == "shutdown: accepted" {
                                    self.searching = false
                                    self.close()
                                    return
                                }
                            }
                            // An enable race with another client must never grant us control.
                            if self.pending == "torque_on" && reply != "torque_on: 22 servos on" {
                                self.owns = false
                                self.uncertain = true
                            }
                            // Lower can acknowledge the start of the ramp seconds before release.
                            let lowering = self.pending == "lower" && reply.hasPrefix("lower: lowering")
                            if self.pending != "stop" && !lowering { self.pending = "" }
                            self.message = reply
                        }
                    }
                    self.receive(ws)
                } catch {
                    self.close(loss: loss)
                    self.message = error.localizedDescription
                }
            }
        }
    }

    private func update(_ s: Snapshot) {
        // Check the age of the previous frame before a late packet can make
        // stale input look current between two watchdog ticks.
        if waitForTelemetryHold() && socket == nil { return }
        if let recovery = telemetryHold,
           s.frames < recovery.frame || (recovery.boot != nil && s.power?.boot_id != recovery.boot) {
            close(recognized:false, loss:.telemetryTimeout)
            return
        }
        if state == nil { message = ""; shutdownNotice = "" }
        let receivedAt = now
        if state?.frames != s.frames {
            lastFrame = receivedAt
            powerTrace.record(.init(s, uptime: receivedAt))
        }
        if s.mode == "hold" && state?.mode != "hold" { holdID += 1 }
        if state?.walking == true && (!s.walking || s.policy != state?.policy || s.imu_paused == true || s.position_retry == true) &&
            (state?.handover != nil || s.mode == "policy") {
            filmInterruptions += 1
        }
        if s.filmFault || s.frames < (state?.frames ?? 0) { filmInterruptions += 1 }
        state = s
        if !carrying { armInput = .still }
        if s.lowering || !s.leftOn.isEmpty {
            owns = false
            drive = .neutral
        }
        if s.mode == "off" && pending != "torque_on" {
            if (pending == "stop" || pending == "lower") && s.leftOn.isEmpty && !s.lowering {
                pending = ""
                message = s.released ? "Torque off" : "Check torque"
            }
            uncertain = !s.released
            owns = false
        } else if pending.isEmpty && s.controllable && s.torque_unknown.isEmpty {
            // The Pi confirms torque is still on. Keep a reconnected client passive.
            uncertain = false
        }
        if let choice = selected, !s.routines.contains(choice) { selected = nil }
        if selected == nil { selected = s.routines.first }
        if !steering && drive != .neutral { release() }
        confirmTelemetryHold()
    }

    var canReclaim: Bool {
        guard let s = state else { return false }
        return !owns && ready && canHold && s.mode == "hold" && s.leftOn.isEmpty &&
            s.torque_unknown.isEmpty && !s.imuWaiting && s.missing.isEmpty && s.shutdown_pending != true
    }

    func reclaimHold() {
        guard canReclaim, let state else { return }
        drive = .neutral
        armInput = .still
        telemetryHold = .init(frame:state.frames,boot:state.power?.boot_id,reclaim:true)
        request("hold")
    }

    private func confirmTelemetryHold() {
        guard let recovery = telemetryHold, recovery.acknowledged, online, owns || recovery.reclaim,
              let state, state.frames > recovery.frame, state.mode == "hold",
              !state.lowering, state.leftOn.isEmpty, state.torque_unknown.isEmpty else { return }
        telemetryHold = nil
        pending = ""
        if recovery.reclaim {
            guard canReclaim else { return }
            owns = true
            message = "Snappy control restored · holding"
        } else {
            message = "Hold confirmed after telemetry stalled."
        }
    }

    private func send(_ fields: [String:Any], pulse: Bool = false) {
        guard let ws = socket, let data = try? JSONSerialization.data(withJSONObject:fields) else { return }
        ws.send(.string(String(decoding:data,as:UTF8.self))) { [weak self] error in
            Task { @MainActor in
                guard let self, self.socket === ws else { return }
                if pulse { self.sending = false }
                if error != nil { self.close(loss: .sendError) }
            }
        }
    }

    private func request(_ op: String, _ args: [String:Any] = [:]) {
        pending = op
        requested = now
        message = ""
        send(args.merging(["op":op]) { _,new in new })
    }

    func arm() {
        guard canArm else { return }
        owns = true
        request("torque_on")
    }
    func stop() {
        guard socket != nil, canStop else { return }
        telemetryHold = nil
        armInput = .still
        uncertain = true
        owns = false
        drive = .neutral
        request("stop")
    }
    func hold() {
        guard canHold else { return }
        armInput = .still
        release()
        request("hold")
    }
    func lower() {
        guard canLower else { return }
        telemetryHold = nil
        armInput = .still
        drive = .neutral
        uncertain = true
        owns = false
        request("lower")
    }
    func runSelected() {
        guard let selected else { return }
        if selected.confirmedRun { run(selected,confirmed:selected) }
        else { run() }
    }

    func run() {
        if let selected, !selected.confirmedRun { run(selected,duration:timedTrial ? 8 : nil) }
    }
    func run(_ r: Routine, duration:Double? = nil, confirmed:Routine? = nil, sprint:Bool = false) {
        guard canRun, state?.routines.contains(r) == true else { return }
        if sprint {
            guard r == .walk, let duration, (1.0...10.84).contains(duration),
                  state?.hasRaceSprint == true, state?.timed_return == true, state?.neutral_pose == "down",
                  freshForSteeringCue, owns, drive == .neutral else { return }
        }
        if r.confirmedRun && (confirmed != r || !canConfirmRun || duration != nil || selected != r) { return }
        if r.handover && (!canOffer || duration != nil) { return }
        release()
        var fields: [String:Any] = ["name":r.id,"seconds":seconds,"open_loop":r.script]
        if sprint { fields["name"] = Routine.raceID; fields["confirm_race"] = true }
        if r == .roll { fields["confirm_roll"] = true }
        if r == .backflip { fields["confirm_backflip"] = true }
        if r == .recover { fields["confirm_recovery"] = true }
        if r.script { fields["confirm_script"] = r.id }
        if let duration, state?.timed_return == true { fields["duration_s"] = duration }
        request("policy",fields)
    }
    var stairActive: Bool {
        guard let phase = state?.stair_stage else { return false }
        return ["approaching","finding","placed","climbing","withdrawing"].contains(phase)
    }
    var stairAction: String? {
        guard ready, owns, let s = state, s.handover == nil, s.missing.isEmpty, !s.imuWaiting else { return nil }
        if s.stair_stage == "ready", canRun, s.neutral_pose == "down" { return "find" }
        if s.stair_stage == "placed", s.mode == "plan", s.stair_token?.isEmpty == false { return "climb" }
        return nil
    }
    func filmStairs(_ distance: Int) {
        guard stairAction == "find", state?.stair_film == true, freshForSteeringCue,
              [10,15,20,25,30].contains(distance) else { return }
        request("stairs",["action":"film","distance_cm":distance])
    }
    func advanceStairs(_ action: String, token: String?) {
        guard action == stairAction, token == state?.stair_token else { return }
        var packet: [String:Any] = ["action":action]
        if let token { packet["token"] = token }
        request("stairs",packet)
    }

    func posture(_ op: String) {
        guard canRun else { return }
        if ["getup","sitdown"].contains(op) { request(op) }
        if ["home","zero"].contains(op) { request("pose",["name":op,"seconds":seconds]) }
    }
    func move(_ index: Int) {
        guard owns, ready, state?.mode == "policy", state?.moves.indices.contains(index) == true else { return }
        request("move",["value":index])
    }
    func steer(_ value: Drive) {
        guard steering else { return }
        drive = value
    }
    private var command: [String:Any] {
        var packet = drive.packet
        if carrying { packet["arm"] = armInput.axes }
        return packet
    }
    func raceThrow(followedBySprint: Bool) {
        guard carryStill, state?.race_throw == true,
              state?.handover?.actions.contains("drop_return") == true else { return }
        if followedBySprint && state?.hasRaceSprint != true { return }
        request("grasp",["action":followedBySprint ? "race_throw_sprint" : "race_throw","confirmed":true])
    }
    func handover(_ action:String) {
        guard ready, let h = state?.handover, h.actions.contains(action),
              drive == .neutral, armInput == .still else { return }
        if action == "release_held", h.in_hold == true {
            request("grasp",["action":action, "confirmed":true])
        } else if owns && h.owner {
            request("grasp",["drop","drop_return"].contains(action) ? ["action":action, "confirmed":true] : ["action":action])
        }
    }
    func aim(_ value:ArmInput) {
        guard carrying else { armInput = .still; return }
        let previous = armInput
        armInput = value
        let reversing = zip(value.axes,previous.axes).contains { $0 * $1 < 0 }
        // Never wait for the next heartbeat to start, reverse or release.
        // The regular pulse coalesces intermediate drag samples.
        if value == .still || previous == .still || reversing {
            lastSend = now
            send(command)
        }
    }
    func release() {
        drive = .neutral
        if owns && online { send(command) }
    }
}

private extension URLSessionWebSocketTask {
    func finishAfterCommand() {
        DispatchQueue.main.asyncAfter(deadline:.now()+0.35) { self.cancel(with:.goingAway,reason:nil) }
    }
}
