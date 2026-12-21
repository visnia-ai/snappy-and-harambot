import SwiftUI

func policyName(_ id: String) -> String {
    switch id {
    case "fours": "All fours"
    case "pushup": "Push-ups"
    case "reverse_somersault": "Backward somersault"
    case "reverse_somersault_monkey": "Backward Somersault Monkey"
    case "chest_beat": "Chest beat"
    case "timing_hold": "Motion paused"
    default: id.replacingOccurrences(of: "_", with: " ").capitalized
    }
}

private struct Event: Decodable {
    let type: String
    var tick: Int?
    var state: String?
    var stand_id: Int?
    var salute_from: Int?
    var can_walk: Bool?
    var walk_limits: WalkLimits?
    var steering: Bool?
    var arm_reach: Bool?
    var look: Bool?
    var pitch_deg: Double?
    var policies: [String]?
    var policy: String?
    var accepted: Bool?
    var message: String?
    var torque_off: Bool?
    var voltage_v: Double?
    var running: Bool?
    var idle_voltage_v: Double?
}

@MainActor @Observable
final class RobotCamera {
    let avoidance = ObstacleAvoidance()
    var frame: UIImage?
    private(set) var jpeg: Data?
    private(set) var receivedAt = ContinuousClock.now
    var running = false
    var error: String?
    private var link: RobotLink?
    private var deadline = ContinuousClock.now

    func start(_ pairing: Pairing) {
        guard !running else { return }
        running = true
        error = nil
        deadline = .now + .seconds(14)
        link = RobotLink(pairing, channel: "camera") { [weak self] data in
            guard let self else { return }
            if let image = UIImage(data: data) {
                self.jpeg = data
                self.receivedAt = .now
                self.avoidance.observe(data, at: self.receivedAt)
                self.frame = image
                self.deadline = .now + .seconds(2)
            } else {
                let event = try? JSONDecoder().decode(Event.self, from: data)
                self.stop(event?.message ?? "Invalid camera frame.")
            }
        } failed: { [weak self] _ in
            self?.stop("Camera unavailable. Check the Pi camera.")
        }
    }

    func checkTimeout() {
        avoidance.checkTimeout()
        if running && ContinuousClock.now > deadline { stop("Camera timed out.") }
    }

    func stop(_ message: String? = nil) {
        link?.close()
        link = nil
        frame = nil
        jpeg = nil
        avoidance.invalidate()
        running = false
        error = message
    }
}

@MainActor @Observable
final class Remote {
    enum Phase { case offline, connecting, idle, starting, ramping, ready, stopping, shutdown }

    var phase: Phase = .offline
    var paired = Pairing.load()
    var mac = Pairing.load(.mac)
    private(set) var ai: AIMode?
    /// A new id each time the Pi reports torque coming on ("ramping"), kept across app launches. The Mac's AI bridge
    /// clears its temporary notes (the scratch pad's run/) when the id changes: told at once, and at every AI call.
    private(set) var runID = UserDefaults.standard.string(forKey: "harambotRun")
    /// Auto-connect: while the app is in front and offline, try the paired Pi every few seconds. Off after the user
    /// stops it or disconnects, or after a reply that retrying won't fix (pairing refused, certificate changed).
    private(set) var searching = false
    var foreground = true
    /// Pauses auto-connect while the connection settings are open, so a new pairing isn't raced by the old one.
    var settingsOpen = false {
        didSet { if settingsOpen && autoAttempt && phase == .connecting { disconnect(retry: true) } }
    }
    private(set) var stick: StickPosition?
    private(set) var mode: JoystickMode = .walk
    private(set) var leftArm = StickPosition(.leftArm)
    private(set) var rightArm = StickPosition(.rightArm)
    private(set) var armReach = false
    private var armOrigins: [StickControl: StickPosition] = [:]
    private(set) var standID: Int?
    enum WalkStart: Equatable { case stand(Int), fours(UUID) }
    // The Pi only assigns stand_id when upright. Invalidate an all-fours countdown on any exit.
    private var foursID: UUID?
    var onAllFours: Bool { phase == .ready && state == "fours" && !pending }
    var walkStart: WalkStart? {
        if onAllFours, let foursID { return .fours(foursID) }
        if standing, let standID { return .stand(standID) }
        return nil
    }
    private(set) var saluteFrom: Int?
    private var limits: WalkLimits?
    private var lastMove = ContinuousClock.now
    private struct FilmWalk {
        let shot: FilmShot
        let start, deadline: ContinuousClock.Instant
    }
    private var filmWalk: FilmWalk?

    // Invert the same dead zones and normalization as a manual joystick input.
    private func filmInput(_ shot: FilmShot, at t: Double) -> StickPosition? {
        if shot == .monkey {
            // The Pi maps joystick travel to the knuckle-walk range, separate from upright limits.
            return StickPosition(.joystick, y: StickPosition.forwardTravel(MonkeyTiming.drive))
        }
        guard let limits else { return nil }
        let top = min(limits.maximum, limits.forward ?? limits.maximum)
        let low = limits.minimum ?? 0.02
        let command = shot == .chair ? ChairRoute.command(at: t) : (speed: PortalTiming.forward, yaw: 0.0)
        guard top >= command.speed, low >= 0, low < command.speed else { return nil }
        let y = StickPosition.forwardTravel((command.speed - low) / (top - low))
        var x = 0.0
        if command.yaw != 0 {
            guard let turn = limits.turn, turn >= abs(command.yaw) else { return nil }
            let travel = StickPosition.forwardTravel(abs(command.yaw) / turn)
            x = command.yaw > 0 ? travel : -travel
        }
        guard hypot(x, y) <= 1 else { return nil }
        return StickPosition(.joystick, x: x, y: y)
    }

    func canFilmWalk(_ shot: FilmShot) -> Bool {
        guard foreground, walkStart != nil, walkEnabled, !controlling, ai == nil, !benchSupply,
              leftArm.distance == 0, rightArm.distance == 0, filmInput(shot, at: 0) != nil else { return false }
        switch shot {
        case .monkey: return onAllFours && FilmGuide.monkeyAvailable
        case .portal: return standing && FilmGuide.portalAvailable
        case .chair: return standing && ChairGuide.available && filmInput(shot, at: 1) != nil
        default: return false
        }
    }

    func startFilmWalk(_ shot: FilmShot, until end: ContinuousClock.Instant) -> Bool {
        guard let duration = shot.walkDuration, canFilmWalk(shot), let drive = filmInput(shot, at: 0),
              end > .now, beginControl(.joystick) else { return false }
        lastMove = .now
        filmWalk = FilmWalk(shot: shot, start: lastMove, deadline: min(end, lastMove + .seconds(duration)))
        drag(.joystick, x: drive.x, y: drive.y)
        return true
    }

    func finishFilmWalk() {
        guard filmWalk != nil else { return }
        filmWalk = nil
        release(.joystick)
    }

    // A take can temporarily supply a forward command or a Stand pose. The Pi
    // validates the speed against its active gait and checks the Stand ID.
    enum FilmSignal: Equatable {
        case walk, dash(UUID), look(Int, dip: Bool)

        func fields(state: String, origin: WalkStart?, canWalk: Bool) -> [String: Any]? {
            switch self {
            case .walk:
                guard canWalk, state == "stand" || state == "walk" else { return nil }
                return ["direction": "forward", "speed": 0.16]
            case .dash(let id):
                guard canWalk, origin == .fours(id) else { return nil }
                return ["direction": "forward", "speed": 0.18]
            case .look(let id, let dip):
                guard origin == .stand(id) else { return nil }
                let pose: [String: Any] = ["stand_id": id, "left": 0, "right": 0,
                                           "yaw": 0.84, "pitch": dip ? 0.62 : 0.42]
                return ["speed": 0, "pose": pose]
            }
        }
    }

    private var lastPing: ContinuousClock.Instant?
    private var filmSignal: (value: FilmSignal, until: ContinuousClock.Instant)?
    private(set) var filmInterruptions = 0
    private(set) var acceptedPolicy: String?
    func supportsFilmSpeed(_ speed: Double) -> Bool {
        guard walkEnabled, let limits else { return false }
        return min(limits.maximum, limits.forward ?? limits.maximum) >= speed &&
            (limits.minimum ?? 0.02) <= speed
    }

    var filmLinkReady: Bool {
        guard let lastPing, ContinuousClock.now - lastPing <= .milliseconds(400) else { return false }
        return foreground && phase == .ready && !benchSupply && ai == nil && !controlling &&
            !camera.avoidance.enabled && leftArm.distance == 0 && rightArm.distance == 0
    }

    func holdFilmSignal(_ value: FilmSignal, until: ContinuousClock.Instant) -> Bool {
        guard filmLinkReady, !pending, filmWalk == nil,
              value.fields(state: state, origin: walkStart, canWalk: walkEnabled) != nil else { return false }
        if filmSignal?.value == value { return true }
        guard until > .now else { return false }
        filmSignal = (value, until)
        heartbeat()
        return filmSignal != nil
    }

    func clearFilmSignal() {
        guard filmSignal != nil else { return }
        filmSignal = nil
        if phase == .ready { heartbeat() } // neutral speed and, in Stand, a centred head
    }

    var policies: [String] = []
    var selected = ""
    var state = ""
    // nil shows the phase instruction. An empty message leaves the subtitle hidden.
    private(set) var feedback: String?
    var warning = false
    var canWalk = false
    var pending = false
    let camera = RobotCamera()
    private var startedForAvoidance = false
    /// The Pi raises the head for the obstacle view on request and reports where the camera then points.
    private var looks = false

    func setAvoidance(_ enabled: Bool) {
        guard connected, !controlling, ai == nil, let paired else { return }
        camera.avoidance.setEnabled(enabled)
        if enabled {
            startedForAvoidance = !camera.running
            if startedForAvoidance { camera.start(paired) }
        } else if startedForAvoidance {
            camera.stop()
            startedForAvoidance = false
        }
    }
    private(set) var battery: BatteryReading?
    private(set) var initialCharge: Int?
    private(set) var motionVoltage: String?
    var benchSupply = false {
        didSet {
            initialCharge = nil
            updateBattery(battery?.volts)
        }
    }

    private var link: RobotLink?
    private var candidate: Pairing?
    private var preview: [String] = []
    private var tick = 0
    private var deadline = ContinuousClock.now
    private var autoAttempt = false
    private var nextAttempt = ContinuousClock.now

    init() {
        searching = paired != nil
    }

    var connected: Bool { phase != .offline && phase != .connecting }
    var motion: Bool { [.starting, .ramping, .ready, .stopping].contains(phase) }
    var walkEnabled: Bool { mode == .walk && phase == .ready && canWalk && limits != nil && !pending }
    var standing: Bool { phase == .ready && state == "stand" && standID != nil && !pending }
    var controlling: Bool { stick != nil || !armOrigins.isEmpty }
    var canSwitchMode: Bool { ai == nil && standing && !controlling }
    var canRun: Bool { canRunPolicy(selected) }
    func canRunPolicy(_ policy: String) -> Bool {
        ai == nil && phase == .ready && !pending && !controlling && policies.contains(policy)
    }
    var canStartAI: Bool {
        ai == nil && foreground && (phase == .idle || standing || (phase == .ready && state == "fours")) &&
        !controlling && !pending && leftArm.distance == 0 && rightArm.distance == 0
    }

    func startAI() {
        guard canStartAI, let mac, let paired else { return }
        report(nil)
        let session = AIMode(robot: self)
        ai = session
        session.start(mac: mac, pi: paired)
    }

    func endAI(_ error: String? = nil) {
        guard let session = ai else { return }
        ai = nil
        if phase == .ready { heartbeat() }
        session.close()
        if let error { report(error, error: true) }
    }

    func runAI(_ policy: String) {
        guard ai != nil, phase == .ready, !pending, policies.contains(policy) else { return }
        pending = true
        send("policy", ["policy": policy])
    }

    func enabled(_ control: StickControl) -> Bool {
        guard ai == nil else { return false }
        switch control {
        case .leftArm, .rightArm: return mode == .arms && standing
        case .joystick: return (mode == .head ? standing : walkEnabled) && (stick == nil || stick?.control == control)
        case .stepLeft, .stepRight: return walkEnabled && (stick == nil || stick?.control == control)
        }
    }

    var status: String {
        switch phase {
        case .offline: paired == nil ? "Not paired" : searching ? "Connecting…" : "Offline"
        case .connecting: "Connecting…"
        case .idle: "Connected"
        case .starting: "Starting…"
        case .ramping: "Positioning…"
        case .ready: policyName(state)
        case .stopping: "Stopping…"
        case .shutdown: "Shutting down…"
        }
    }

    func connect(_ pairing: Pairing, auto: Bool = false) {
        guard phase == .offline else { return }
        phase = .connecting
        candidate = pairing
        autoAttempt = auto
        searching = true
        if !auto { report(nil) }
        deadline = .now + .seconds(auto ? 6 : 10)
        link = RobotLink(pairing, channel: "control") { [weak self] data in
            self?.receive(data)
        } failed: { [weak self] message in
            self?.disconnect(message, error: true, retry: message != RobotLink.untrusted)
        }
    }

    /// Stops auto-connect, and a connection attempt in progress.
    func stopSearching() {
        searching = false
        if phase == .connecting { disconnect() }
    }

    private func search() {
        guard searching, foreground, !settingsOpen, phase == .offline, let paired, ContinuousClock.now >= nextAttempt else { return }
        connect(paired, auto: true)
    }

    private func receive(_ data: Data) {
        guard let event = try? JSONDecoder().decode(Event.self, from: data) else {
            disconnect("Invalid reply from Harambot.", error: true)
            return
        }
        switch event.type {
        case "hello":
            guard phase == .connecting, let candidate, let stamp = event.tick else { return }
            guard event.steering == true else {
                disconnect("Update the Pi phone service for joystick turning.", error: true)
                return
            }
            limits = event.walk_limits
            armReach = event.arm_reach == true
            looks = event.look == true
            camera.avoidance.raised = looks
            tick = stamp
            if paired != candidate {
                if !candidate.save() { report("Couldn’t save pairing on this phone.", error: true) }
            }
            paired = candidate
            self.candidate = nil
            if autoAttempt && !warning { report(nil) }
            autoAttempt = false
            preview = event.policies ?? []
            updatePolicies(preview)
            // The Pi keeps a motion session powered while no phone is connected. Its state follows this reply.
            phase = event.running == true ? .starting : .idle
            if event.running == true, battery == nil {
                // No reading at rest exists during a held session: the Pi kept the one from before it.
                battery = BatteryReading(event.idle_voltage_v, estimateCharge: !benchSupply)
                if initialCharge == nil { initialCharge = battery?.percent }
            }
            deadline = .now + .seconds(2)
        case "ping":
            guard let stamp = event.tick, connected else { return }
            if let lastPing, ContinuousClock.now - lastPing > .milliseconds(400) {
                filmInterruptions += 1
                filmSignal = nil
            }
            lastPing = .now
            tick = stamp
            deadline = .now + .seconds(2)
            heartbeat()
            if phase == .idle { updateBattery(event.voltage_v) }
            if phase == .ready {
                motionVoltage = BatteryReading(event.voltage_v, estimateCharge: false)?.voltageLabel
            }
        case "view":
            if let pitch = event.pitch_deg { camera.avoidance.view(pitchDegrees: pitch) }
        case "error":
            disconnect(event.message ?? "Harambot refused the connection.", error: true)
        case "shutdown":
            phase = .idle
            disconnect("Pi shutdown scheduled.", retry: true)  // reconnects once the Pi is powered back on
        case "ended":
            endAI()
            battery = nil
            motionVoltage = nil
            let verified = event.torque_off == true
            let reason = event.message == "Stopped in Studio." ? "" : (event.message ?? "")
            resetMotion()
            phase = .idle
            if verified {
                report(reason, error: !reason.isEmpty)
            } else {
                report(reason.isEmpty ? "Torque release unverified." : "Torque release unverified. \(reason)", error: true)
            }
        case "blocked":
            filmInterruptions += 1
            if phase == .shutdown { phase = .idle }
            release()
            pending = false
            ai?.policyResult(false, event.message)
            report(event.message ?? "Command blocked.", error: true)
        case "ramping" where phase == .starting:
            phase = .ramping
            let run = UUID().uuidString
            runID = run
            UserDefaults.standard.set(run, forKey: "harambotRun")
            if let mac { RunNotice.send(run, to: mac) }
        case "state", "ready":
            guard motion && phase != .stopping else { return }
            phase = .ready
            state = event.state ?? ""
            if state == "timing_hold" { filmInterruptions += 1 }
            if state != "fours" { foursID = nil }
            else if foursID == nil { foursID = UUID() }
            saluteFrom = event.salute_from
            let session = state == "stand" ? event.stand_id : nil
            if session != standID { resetPose(session) }
            canWalk = event.can_walk == true
            // On all fours the camera looks at the floor between the hands: its picture says nothing of the way ahead.
            camera.avoidance.upright = state != "fours"
            if let stick, !enabled(stick.control) { release() }
            updatePolicies(event.policies ?? [])
            if state == "timing_hold" { endAI("Motion paused. AI mode ended.") }
        case "policy" where phase == .ready:
            pending = false
            let accepted = event.accepted == true
            acceptedPolicy = accepted ? event.policy : nil
            if !accepted { filmInterruptions += 1 }
            ai?.policyResult(accepted, event.message)
            let name = policyName(event.policy ?? selected)
            report(event.message ?? (accepted ? "\(name) accepted." : "\(name) refused."), error: !accepted)
        default:
            break
        }
    }

    func checkTimeouts() {
        camera.checkTimeout()
        ai?.check()
        if phase != .offline && ContinuousClock.now > deadline {
            disconnect("No response from Harambot. Check Wi-Fi and local network access.", error: true, retry: true)
        }
        search()
    }

    func arm() {
        guard phase == .idle else { return }
        endAI()
        phase = .starting
        report(nil)
        send("arm")
        heartbeat()
    }

    private func resetPose(_ session: Int? = nil) {
        standID = session
        // A held Walk control survives the transition into Walk. Pose gestures never do.
        if mode != .walk { stick = nil }
        mode = .walk
        armOrigins.removeAll()
        leftArm = StickPosition(.leftArm)
        rightArm = StickPosition(.rightArm)
    }

    func setMode(_ mode: JoystickMode) {
        guard canSwitchMode else { return }
        self.mode = mode
        report(nil)
    }

    func beginControl(_ control: StickControl) -> Bool {
        guard enabled(control), stick == nil, armOrigins[control] == nil else { return false }
        report(nil)
        if control.isArm {
            // Each thumb resumes from its own held position, wherever it touches down.
            armOrigins[control] = control == .leftArm ? leftArm : rightArm
        } else {
            stick = StickPosition(control)
            if control.isStep { heartbeat() }
        }
        return true
    }

    func drag(_ control: StickControl, x: Double, y: Double) {
        guard enabled(control) else { return }
        let previous, next: StickPosition
        if let origin = armOrigins[control] {
            previous = control == .leftArm ? leftArm : rightArm
            next = StickPosition(control, x: origin.x + x, y: armReach ? origin.y + y : 0)
            guard previous != next else { return }
            if control == .leftArm { leftArm = next } else { rightArm = next }
        } else {
            guard control == .joystick, let stick else { return }
            previous = stick
            next = StickPosition(control, x: x, y: y)
            guard previous != next else { return }
            self.stick = next
        }
        // Bound traffic during fast drags, but never delay movement onset or neutral.
        if previous.distance == 0 || next.distance == 0 || ContinuousClock.now - lastMove >= .milliseconds(50) {
            heartbeat()
        }
    }

    func release(_ control: StickControl? = nil) {
        if control == nil && filmSignal != nil {
            filmInterruptions += 1
            clearFilmSignal()
        }
        if let control, control.isArm {
            // Flush both positions together. The other thumb may still be moving.
            if armOrigins.removeValue(forKey: control) != nil { heartbeat() }
            return
        }
        if let control, control != stick?.control { return }
        armOrigins.removeAll()
        filmWalk = nil
        guard stick != nil else { return }
        stick = nil
        if mode == .head { camera.avoidance.invalidate(settle: .milliseconds(700)) }
        // A quick walk release can precede the Pi's Walk event. Always send a plain stop for walking.
        if mode == .head { heartbeat() } else { beat(["speed": 0]) }
    }

    /// A heartbeat, with the request for the raised head while obstacle avoidance is on.
    private func beat(_ fields: [String: Any]) {
        var fields = fields
        if looks && camera.avoidance.enabled { fields["look"] = NoseCamera.look }
        send("heartbeat", fields)
    }

    func run() { runPolicy(selected) }

    func runPolicy(_ policy: String) {
        guard canRunPolicy(policy) else { return }
        acceptedPolicy = nil
        pending = true
        report(nil)
        send("policy", ["policy": policy])
    }

    func stop() {
        guard motion, phase != .stopping else { return }
        phase = .stopping
        filmSignal = nil
        filmInterruptions += 1
        send("stop")
        endAI()
        resetPose()
        filmWalk = nil
        stick = nil
        report(nil)
    }

    func shutdown() {
        guard phase == .idle else { return }
        endAI()
        camera.stop()
        phase = .shutdown
        report(nil)
        send("shutdown")
    }

    func forgetPairing() {
        guard phase == .offline else { return }
        guard Pairing.forget() else {
            report("Couldn’t remove the saved pairing.", error: true)
            return
        }
        paired = nil
        report(nil)
    }

    /// retry: keep auto-connect on (the Pi may come back); otherwise it stops until the user connects again.
    func disconnect(_ message: String = "", error: Bool = false, retry: Bool = false) {
        endAI()
        camera.avoidance.setEnabled(false)
        startedForAvoidance = false
        // A failed auto attempt stays quiet: the status already says it is searching.
        let quiet = autoAttempt && phase == .connecting && retry
        if !retry { searching = false }
        autoAttempt = false
        nextAttempt = .now + .seconds(3)
        if phase == .ready {
            // No stop: the Pi holds the session with torque on, and the next connection takes it over.
            report(error ? "Connection lost. Harambot keeps torque on." : "Harambot keeps torque on. Reconnect to stop it.",
                   error: error)
        } else if motion {
            // Starting or stopping: the Pi ends such a session when the phone goes.
            report("Connection ended. Torque release unverified.", error: true)
        } else if phase == .shutdown {
            report("Pi shutdown unconfirmed.", error: true)
        } else if !quiet {
            report(message, error: error)
        }
        camera.stop()
        link?.close()
        link = nil
        candidate = nil
        limits = nil
        // A session the Pi holds takes no idle reading until it ends: keep the last estimate for the reconnect.
        if phase != .ready {
            battery = nil
            initialCharge = nil
        }
        motionVoltage = nil
        preview = []
        resetMotion()
        phase = .offline
    }

    private func updateBattery(_ volts: Double?) {
        // A loaded voltage can sag substantially. Compare only readings taken at rest.
        battery = BatteryReading(volts, estimateCharge: phase == .idle && !benchSupply)
        if initialCharge == nil { initialCharge = battery?.percent }
    }

    func heartbeat() {
        let previous = lastMove
        lastMove = .now
        if let signal = filmSignal {
            if filmLinkReady, !pending, lastMove < signal.until,
               let fields = signal.value.fields(state: state, origin: walkStart, canWalk: walkEnabled) {
                beat(fields)
                return
            }
            // An expired command must never be replayed by a later heartbeat.
            if lastMove < signal.until { filmInterruptions += 1 }
            filmSignal = nil
        }
        if let walk = filmWalk {
            let time = walk.start.duration(to: lastMove).components
            let t = Double(time.seconds) + Double(time.attoseconds) / 1e18
            guard lastMove < walk.deadline, lastMove - previous <= .milliseconds(400),
                  foreground, walkEnabled, !benchSupply, ai == nil, stick?.control == .joystick,
                  state == walk.shot.walkingState || (walk.shot != .monkey && state == "stand" && t < 0.6),
                  let input = filmInput(walk.shot, at: t) else {
                finishFilmWalk()
                return
            }
            stick = input
        }
        if let ai, phase == .ready {
            beat(ai.heartbeat(standID: standing ? standID : nil))
            return
        }
        if standing, mode != .walk || stick == nil, let standID {
            let look = mode == .head ? stick ?? .center : .center
            // A pose always carries neutral walking input. Releasing the stick centers the head.
            var pose: [String: Any] = ["stand_id": standID, "left": leftArm.turn, "right": -rightArm.turn,
                                       "yaw": look.turn, "pitch": -look.drive]
            if armReach {
                pose["left_forward"] = leftArm.drive
                pose["right_forward"] = rightArm.drive
            }
            beat(["speed": 0, "pose": pose])
            return
        }
        guard walkEnabled, let stick, let limits else {
            beat(["speed": 0])
            return
        }
        switch stick.control {
        case .joystick where stick.distance > 0:
            if stick.drive == 0 && stick.turn == 0 {
                beat(["speed": 0])
            } else {
                beat(["direction": ["drive": stick.drive, "turn": stick.turn]])
            }
        case .joystick, .leftArm, .rightArm:
            beat(["speed": 0])
        case .stepLeft, .stepRight:
            let left = stick.control == .stepLeft
            beat(["direction": left ? "left" : "right",
                  "speed": min(limits.maximum, left ? limits.left : limits.right)])
        }
    }

    private func send(_ type: String, _ fields: [String: Any] = [:]) {
        link?.send(fields.merging(["type": type, "tick": tick]) { _, new in new })
    }

    private func updatePolicies(_ values: [String]) {
        policies = values
        if !values.contains(selected) { selected = values.first ?? "" }
    }

    private func resetMotion() {
        filmInterruptions += 1
        filmSignal = nil
        acceptedPolicy = nil
        lastPing = nil
        resetPose()
        foursID = nil
        filmWalk = nil
        stick = nil
        canWalk = false
        pending = false
        state = ""
        updatePolicies(preview)
    }

    private func report(_ message: String?, error: Bool = false) {
        let closed = message == RobotLink.connectionClosed
        feedback = closed ? "" : message
        warning = error && !closed
    }
}
