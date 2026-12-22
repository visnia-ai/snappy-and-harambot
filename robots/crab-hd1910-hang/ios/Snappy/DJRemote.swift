import Foundation
import Observation

@MainActor
protocol DJTransport: AnyObject {
    func send(_ message: [String: Any])
    func close()
}

extension DJLink: DJTransport {}

@MainActor @Observable
final class DJRemote {
    enum Torque: String { case off, on, unknown }
    typealias TransportFactory = @MainActor (DJPairing, @escaping (Data) -> Void, @escaping (String) -> Void) -> any DJTransport

    private struct Reply: Decodable {
        let type: String
        let tick, stand_id: Int?
        let state, message, stage, reason: String?
        let dj_version, ready_seconds: Int?
        let can_walk, race_walk: Bool?
        let running, torque_off, arm_reach, extended: Bool?
    }

    private let defaults: UserDefaults
    private let makeLink: TransportFactory
    private let loadPairing: () -> DJPairing?
    private let storePairing: (DJPairing) -> Bool
    private let recoveryKey = "HarambotDJTorqueUnverified"
    private var pairing: DJPairing?
    private var link: (any DJTransport)?
    private var stand: Int?
    private var stamp: Int?
    private var lastPing = 0.0
    private var retry: Task<Void,Never>?
    private var attempts = 0
    private(set) var raceSupported = false
    private(set) var generation = 0
    private var version = 0
    private var running = false
    private var watch: Task<Void, Never>?
    private var stopDeadline: Double?
    private var performing = false
    private var readyUntil: Double?
    private var extended = false
    private var now: Double { ProcessInfo.processInfo.systemUptime }

    private(set) var stage = "checking"
    private(set) var status = "DJ off"
    private(set) var enabled = false
    private(set) var torque: Torque = .off
    var powered: Bool { torque != .off }
    var connected: Bool { link != nil }
    var stopping: Bool { stopDeadline != nil }
    var idle: Bool { fresh && version == 3 && !running && torque == .off }
    var session: Int? { stand }
    var canStop: Bool { connected && stamp != nil && powered && !stopping && (running || version == 3) }
    var current: Bool { version == 3 && running && fresh && !stopping && stand != nil }
    private var fresh: Bool { connected && stamp != nil && now-lastPing < 0.35 }
    var framingSeconds: Int? {
        guard stage == "ready", let readyUntil else { return nil }
        return max(0, Int(ceil(readyUntil - now)))
    }
    var canExtend: Bool { current && !performing && !extended && (framingSeconds ?? 0) > 0 }
    var ready: Bool { current && (stage == "ready" && (framingSeconds ?? 0) > 0 || stage == "playing" && performing) }
    var savedPairing: DJPairing? { pairing ?? loadPairing() }

    var refusal: String? {
        if !connected { return "Reconnect Harambot" }
        if stamp == nil { return "Waiting for Harambot connection" }
        if version != 3 { return "Update Harambot’s DJ service" }
        if stopping { return "Waiting for Harambot torque readback" }
        if !fresh { return "Waiting for fresh Harambot heartbeat" }
        if torque == .off { return "Enable Harambot Stand" }
        if stage == "fault" { return "DJ return failed · support Harambot before Stop" }
        if !running { return "Harambot torque unverified · check robot" }
        if stand == nil { return "Waiting for Harambot Stand" }
        switch stage {
        case "stand": return "Prepare DJ"
        case "preparing": return "Waiting for DJ hover"
        case "returning": return "Waiting for DJ return"
        case "tail": return "Return DJ to Stand"
        case "ready": return ready ? nil : "DJ framing time expired"
        default: return ready ? nil : "Waiting for current DJ phase"
        }
    }

    init(defaults: UserDefaults = .standard, makeLink: TransportFactory? = nil,
         loadPairing: @escaping () -> DJPairing? = { DJPairing.load() },
         storePairing: @escaping (DJPairing) -> Bool = { $0.save() }) {
        self.defaults = defaults
        self.makeLink = makeLink ?? { pairing, receive, failed in
            DJLink(pairing, channel: "dj", receive: receive, failed: failed)
        }
        self.loadPairing = loadPairing
        self.storePairing = storePairing
        if defaults.bool(forKey: recoveryKey) {
            torque = .unknown
            enabled = true
            status = "Harambot torque unverified · reconnect"
        }
    }

    private func setTorque(_ next: Torque) {
        guard torque != next else { return }
        torque = next
        defaults.set(next != .off, forKey: recoveryKey)
        FilmDiagnostics.record("harambot torque " + next.rawValue)
    }

    func arm() {
        guard idle, let stamp, now-lastPing < 0.3 else { return }
        running = true
        setTorque(.unknown)
        status = "Support torso · starting Stand"
        FilmDiagnostics.record("harambot arm requested")
        link?.send(["type": "arm", "tick": stamp])
        neutral()
    }

    func stop() {
        guard canStop else { return }
        performing = false
        stopDeadline = now + 10
        stand = nil
        setTorque(.unknown)
        status = "Checking torque release…"
        FilmDiagnostics.record("harambot stop requested")
        link?.send(["type": "stop"])
    }

    func connect(_ pairing: DJPairing) {
        #if targetEnvironment(simulator)
        guard pairing.host == "127.0.0.1" else {
            status = "Simulator · use a loopback DJ fixture"
            return
        }
        #endif
        guard !connected, !powered || savedPairing == nil || pairing == savedPairing else { return }
        retry?.cancel()
        retry = nil
        generation += 1
        let epoch = generation
        self.pairing = pairing
        enabled = true
        status = "Connecting to Harambot…"
        FilmDiagnostics.record("harambot connecting")
        link = makeLink(pairing, { [weak self] data in if self?.generation == epoch { self?.receive(data, pairing) } },
                        { [weak self] message in if self?.generation == epoch { self?.fail(message,retryable:message != DJLink.untrusted) } })
        let start = now
        watch = Task { [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(for: .milliseconds(100))
                guard !Task.isCancelled, let self else { return }
                if self.stamp == nil ? self.now-start > 6 : self.now-self.lastPing > 0.85 {
                    self.fail("Lost Harambot link.", retryable:true)
                    return
                }
                if let deadline = self.stopDeadline, self.now >= deadline {
                    self.stopDeadline = nil
                    self.status = "Release unverified · retry Stop or use the physical cutoff"
                    FilmDiagnostics.record("harambot stop timed out")
                }
            }
        }
    }

    private func receive(_ data: Data, _ pairing: DJPairing) {
        guard let r = try? JSONDecoder().decode(Reply.self, from: data) else { fail("Invalid DJ reply."); return }
        switch r.type {
        case "hello":
            guard stamp == nil, let running = r.running, let v = r.dj_version,
                  (2...3).contains(v), r.arm_reach == true, let t = r.tick else {
                fail("Update the Harambot DJ service."); return
            }
            stamp = t
            lastPing = now
            version = v
            raceSupported = r.race_walk == true
            self.running = running
            setTorque(.unknown)
            status = v == 2 ? "Update DJ service · Stop available for active Stand" :
                running ? "Checking Stand…" : "Checking Harambot torque…"
            FilmDiagnostics.record("harambot connected protocol \(v) running \(running)")
            if loadPairing() != pairing && !storePairing(pairing) { status += " · pairing unsaved" }
            neutral()
        case "starting", "ramping", "view", "prepared", "frozen": break
        case "torque":
            guard !stopping, !(running && r.torque_off == true) else { return }
            running = false
            setTorque(r.torque_off == true ? .off : .unknown)
            status = torque == .off ? "Connected · torque off" : "Torque unverified · check Harambot"
        case "ended":
            stand = nil
            performing = false
            running = false
            stage = "checking"
            readyUntil = nil
            stopDeadline = nil
            setTorque(r.torque_off == true ? .off : .unknown)
            status = torque == .off ? "Harambot torque off" : "Release unverified · use the physical cutoff"
            FilmDiagnostics.record("harambot ended · torque " + torque.rawValue)
        case "ready", "state":
            guard !stopping, stamp != nil, running else { return }
            walkAllowed = r.can_walk == true
            // During acceleration Harambot revokes the Stand ID before Walk begins.
            // Keep the existing drive alive, without authorizing a new launch.
            if r.state == "stand", r.stand_id == nil, walkAllowed, raceSpeed != 0,
               now < raceUntil, stage == "stand" || stage == "accelerating" {
                stand = nil
                stage = "accelerating"
                status = "Harambot starting Walk"
                return
            }
            if r.state == "walk", walkAllowed {
                stage = "walk"
                stand = nil
                status = "Harambot walking"
                return
            }
            if r.state != "stand" || r.stand_id == nil {
                if stand != nil { FilmDiagnostics.record("harambot left Stand") }
                stand = nil
                performing = false
                stage = "checking"
                readyUntil = nil
                if version == 3 { status = "Waiting for Harambot Stand" }
                return
            }
            if stand != r.stand_id {
                stand = r.stand_id
                stage = "checking"
                readyUntil = nil
                performing = false
                setTorque(.on)
                FilmDiagnostics.record("harambot Stand session \(stand ?? 0)")
            }
        case "dj":
            guard version == 3, !stopping, let stand, r.stand_id == stand, let next = r.stage else { return }
            if stage != next {
                let knownReasons = ["requested", "Stand interrupted", "control released", "control connection lost",
                                    "lost DJ heartbeat", "take timeout", "framing expired", "tail expired",
                                    "hover unconfirmed", "timing hold", "clock discontinuity", "missing music", "early end"]
                let reason = r.reason.flatMap { knownReasons.contains($0) ? " · " + $0 : nil } ?? ""
                FilmDiagnostics.record("harambot phase " + Self.loggedStage(next) + reason)
            }
            stage = next
            readyUntil = r.ready_seconds.flatMap { (0...60).contains($0) ? now + Double($0) : nil }
            extended = r.extended == true
            switch next {
            case "stand": status = "Stand · prepare DJ"
            case "preparing": status = "Lifting over keyboard…"
            case "ready": status = "DJ ready · hovering"
            case "playing": status = "DJ following Seven"
            case "tail": status = "Hover · return DJ"
            case "returning": status = "Returning · " + (r.reason ?? "")
            case "fault": status = "Return did not settle · support Harambot before Stop"
            default: fail("Unknown DJ state."); return
            }
            if next != "playing" && next != "ready" { performing = false }
        case "ping":
            guard let t = r.tick, let previous = stamp, t > previous, now-lastPing < 0.85 else {
                fail("Stale DJ link.",retryable:true); return
            }
            if now-lastPing >= 0.35 {
                FilmDiagnostics.record("harambot ping gap ms " + String(Int((now-lastPing)*1000)))
                raceUntil = 0
                raceSpeed = 0
                raceLook = 0
            }
            attempts = 0
            stamp = t
            lastPing = now
            if !performing { neutral() }
        default: fail(r.message ?? "DJ unavailable. Check Harambot.")
        }
    }

    private static func loggedStage(_ stage: String) -> String {
        ["stand", "preparing", "ready", "playing", "tail", "returning", "fault"].contains(stage) ? stage : "unexpected"
    }

    private var raceUntil = 0.0
    private var raceSpeed = 0.0
    private var walkAllowed = false
    var raceStand: Bool { current && stage == "stand" && walkAllowed }
    var raceStarting: Bool { running && fresh && !stopping && stage == "accelerating" && walkAllowed && raceSpeed != 0 && now < raceUntil }
    var raceWalk: Bool { running && fresh && !stopping && stage == "walk" && walkAllowed }
    private var raceLook = 0.0
    func raceDrive(_ speed: Double, look: Double = 0) {
        let changed = raceSpeed != speed || raceLook != look
        raceLook = look
        raceSpeed = speed
        raceUntil = now + 0.24
        if changed { neutral() }
    }
    private func neutral() {
        if let stamp, raceSpeed != 0, now < raceUntil, raceStand || raceWalk || raceStarting {
            link?.send(["type":"heartbeat", "tick":stamp, "direction":raceSpeed < 0 ? "backward" : "forward", "speed":abs(raceSpeed), "look":raceLook])
        } else {
            raceSpeed = 0
            cue("keep")
        }
    }
    private func cue(_ action: String, _ seconds: Double? = nil) {
        guard let stamp else { return }
        var packet: [String: Any] = ["type": "heartbeat", "tick": stamp, "speed": 0]
        if raceLook != 0 && now < raceUntil && (raceStand || raceWalk) { packet["look"] = raceLook }
        if version == 3, let stand, !stopping {
            var command: [String: Any] = ["stand": stand, "action": action]
            if let seconds { command["seconds"] = seconds }
            packet["dj"] = command
        }
        link?.send(packet)
    }

    func prepare() {
        guard current, stage == "stand" else { return }
        FilmDiagnostics.record("harambot prepare requested")
        cue("prepare")
    }
    func extend() {
        guard canExtend else { return }
        FilmDiagnostics.record("harambot framing extension requested")
        cue("extend")
    }
    func follow(_ seconds: Double) {
        guard ready else { return }
        performing = true
        cue("play", min(61.44, seconds))
    }
    func finish() {
        if performing { cue("tail") }
        performing = false
    }
    func withdraw() {
        if current && ["preparing", "ready", "playing", "tail"].contains(stage) { cue("return") }
        performing = false
    }

    private func fail(_ message: String, retryable: Bool = false) {
        closeLink()
        status = message + (powered ? " Torque unverified · reconnect." : "")
        let cause = message == DJLink.connectionClosed ? "peer closed" :
            message == "Lost Harambot link." ? "heartbeat timeout" : retryable ? "transport" : "session"
        FilmDiagnostics.record("harambot link lost · " + cause)
        guard retryable, enabled, attempts < 3, let pair = pairing, pair == loadPairing() else { return }
        attempts += 1
        status = "Reconnecting Harambot · " + String(attempts) + "/3"
        retry = Task { [weak self] in
            try? await Task.sleep(for:.milliseconds(650))
            guard !Task.isCancelled, let self, self.enabled, !self.connected else { return }
            self.connect(pair)
        }
    }
    func suspend() { fail("Reconnect DJ after interruption.") }
    func resumeNeutral() {
        guard enabled, !connected, let pair = pairing, pair == loadPairing() else { return }
        attempts = 0
        connect(pair)
    }
    func disconnect() {
        guard !powered else { return }
        closeLink()
        enabled = false
        status = "DJ off"
        FilmDiagnostics.record("harambot disconnected")
    }
    private func closeLink() {
        retry?.cancel()
        retry = nil
        generation += 1
        raceSupported = false
        raceSpeed = 0
        walkAllowed = false
        raceLook = 0
        if powered { setTorque(.unknown) }
        watch?.cancel()
        watch = nil
        link?.close()
        link = nil
        stand = nil
        stamp = nil
        stopDeadline = nil
        readyUntil = nil
        performing = false
        running = false
        stage = "checking"
    }
}
