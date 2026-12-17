import AVFoundation
import SwiftUI

struct Landmark: Identifiable {
    let id: String
    let label: String
    let found: Bool
    let image: UIImage?
}

/// A held Stand pose from the Mac, in the manual controls' fractions: arm lifts 0...1, the rest -1...1.
private struct MacPose: Decodable {
    var left, right, yaw, pitch, leftForward, rightForward: Double?

    enum CodingKeys: String, CodingKey {
        case left, right, yaw, pitch
        case leftForward = "left_forward", rightForward = "right_forward"
    }

    /// Nil unless every value is finite and in range; missing values are neutral.
    var checked: MacPose? {
        let lifts = [left, right].map { $0 ?? 0 }, turns = [yaw, pitch, leftForward, rightForward].map { $0 ?? 0 }
        guard lifts.allSatisfy({ $0.isFinite && (0...1).contains($0) }),
              turns.allSatisfy({ $0.isFinite && (-1...1).contains($0) }) else { return nil }
        return MacPose(left: lifts[0], right: lifts[1], yaw: turns[0], pitch: turns[1],
                       leftForward: turns[2], rightForward: turns[3])
    }
}

private struct MacEvent: Decodable {
    let type: String
    var tick, id: Int?
    var name, text, view, label, sdp, voice: String?
    var found: Bool?
    var seconds: Double?
    var pose: MacPose?
}

/// The phone owns the motion lease. The Mac names an action; for a pose or a short walk it may add fractions of the
/// manual controls' ranges and a bounded duration, which this phone checks. Never joint angles, power or torque.
/// The Mac's "ready" names the voice: "dictation" (Dictation: this phone transcribes and reads answers aloud) or, by
/// default, a call from this phone to OpenAI (VoiceCall) that the Mac's Codex negotiates. The Mac runs the agent.
@MainActor @Observable
final class AIMode {
    private unowned let robot: Remote
    private let call = VoiceCall()
    private var dictation: Dictation?
    private var link: RobotLink?
    private var startup: Task<Void, Never>?
    private var action: Task<Void, Never>?
    private var lastID = 0
    private var deadline = ContinuousClock.now + .seconds(30)
    private var lastSpeech = ContinuousClock.now
    private let ownsCamera: Bool
    private(set) var live = false
    private var macReady = false
    private var callDeadline = ContinuousClock.now + .seconds(60)
    private(set) var askingPermission = true
    private(set) var status = "Connecting…"
    private(set) var heard = ""
    private(set) var speech = ""
    private(set) var map: [Landmark] = []
    private var captures: [Int: Data] = [:]
    private(set) var proposal: String?
    private var approved: Bool?
    private var policyReply: (Bool, String?)?
    private var current: String?
    private var until = ContinuousClock.now
    /// The Mac's held pose: arms, and the head between views, in Stand until `holdUntil`.
    private var hold: MacPose?
    private var holdUntil = ContinuousClock.now

    private static let views: [String: (Double, Double)] = [
        "front": (0, 0), "left": (0.85, 0), "right": (-0.85, 0),
        "lower_left": (0.85, 0.75), "lower_right": (-0.85, 0.75), "down": (0, 0.75), "up": (0, -0.75)
    ]
    private static let turns = ["turn_left", "turn_right"]
    private static let steps = ["forward", "backward", "step_left", "step_right"]
    private static let policies = ["stand", "sit", "wave", "fours", "dance", "chest_beat", "pushup",
                                   "kick", "somersault", "reverse_somersault", "reverse_somersault_monkey"]

    init(robot: Remote) {
        self.robot = robot
        ownsCamera = !robot.camera.running
    }

    private var fixture: Bool {
        #if targetEnvironment(simulator) && DEBUG
        return robot.mac?.host == "127.0.0.1" && robot.paired?.host == "127.0.0.1" &&
            ProcessInfo.processInfo.arguments.contains("-simulatedVoice")
        #else
        return false
        #endif
    }

    private var tick: Int { Int(ProcessInfo.processInfo.systemUptime * 1000) }
    private var fresh: Bool {
        robot.camera.jpeg != nil && ContinuousClock.now - robot.camera.receivedAt < .milliseconds(650)
    }

    private var available: [String] {
        guard live, fresh, robot.foreground, !robot.pending, ContinuousClock.now < deadline else { return [] }
        // "frame" is the camera as it is; "pose" holds the arms and head (Stand only).
        if robot.phase == .idle { return ["front", "frame"] }
        guard robot.phase == .ready else { return [] }
        var names = robot.standing ? Array(Self.views.keys) + ["frame", "pose"] : ["front", "frame"]
        guard !robot.benchSupply else { return names }
        if (robot.standing || robot.state == "fours") && robot.canWalk {
            names += Self.steps
            if robot.standing { names += Self.turns }
        }
        names += Self.policies.filter { robot.policies.contains($0) }
        return names
    }

    func start(mac: Pairing, pi: Pairing) {
        startup = Task { [weak self] in
            guard let self else { return }
            if !fixture {
                let allowed = await AVAudioApplication.requestRecordPermission()
                guard !Task.isCancelled else { return }
                guard allowed else {
                    robot.endAI("Allow microphone access in Settings to use AI mode.")
                    return
                }
                while !robot.foreground {
                    do { try await Task.sleep(for: .milliseconds(100)) } catch { return }
                }
            }
            askingPermission = false
            if ownsCamera { robot.camera.start(pi) }
            status = "Starting camera…"
            while !fresh {
                do { try await Task.sleep(for: .milliseconds(100)) } catch { return }
            }
            guard !Task.isCancelled else { return }
            deadline = .now + .seconds(24)
            status = "Connecting to Mac…"
            let run: [String: Any] = robot.runID.map { ["run": $0] } ?? [:]
            link = RobotLink(mac, channel: "ai", extra: run) { [weak self] data in
                self?.receive(data)
            } failed: { [weak self] message in
                self?.robot.endAI(message)
            }
        }
    }

    private func receive(_ data: Data) {
        guard let event = try? JSONDecoder().decode(MacEvent.self, from: data) else {
            robot.endAI("Invalid reply from the Mac.")
            return
        }
        switch event.type {
        case "ready" where !macReady:
            macReady = true
            status = "Starting the voice call…"
            deadline = .now + .seconds(20)
            callDeadline = .now + .seconds(20)
            publish()
            if fixture {
                link?.send(["type": "offer", "sdp": "fixture"])
                return
            }
            if event.voice == "dictation" {
                startDictation()
                return
            }
            do {
                try call.start { [weak self] sdp in
                    self?.link?.send(["type": "offer", "sdp": sdp])
                } failed: { [weak self] message in
                    self?.robot.endAI(message)
                }
            } catch {
                robot.endAI("Couldn’t start the voice call on this iPhone.")
            }
        case "answer":
            if let sdp = event.sdp, !fixture { call.accept(sdp) }
        case "live" where !live:
            live = true
            deadline = .now + .seconds(2)
            status = "Listening"
            publish()
        case "pong":
            if let stamp = event.tick, (tick-1000...tick).contains(stamp) { deadline = .now + .seconds(1.5) }
        case "heard": heard = event.text ?? ""
        case "speech" where dictation != nil:
            // The agent's whole answer: shown, and read aloud with the microphone muted.
            speech = String((event.text ?? "").suffix(240))
            dictation?.speak(event.text ?? "")
        case "speech":
            if ContinuousClock.now - lastSpeech > .seconds(1.5) { speech = "" }
            lastSpeech = .now
            speech = String((speech + (event.text ?? "")).suffix(240))
        case "status": status = event.text ?? ""
        case "landmark":
            guard let view = event.view, let label = event.label else { return }
            map.removeAll { $0.id == view }
            let image = event.id.flatMap { captures.removeValue(forKey: $0) }.flatMap { UIImage(data: $0) }
            map.insert(Landmark(id: view, label: label, found: event.found == true, image: image), at: 0)
            if map.count > 60 { map.removeLast() }
        case "action":
            guard let id = event.id, id > lastID, let stamp = event.tick, let name = event.name,
                  (tick-850...tick).contains(stamp), action == nil, available.contains(name) else {
                robot.endAI("Expired or unavailable AI action.")
                return
            }
            lastID = id
            action = Task { [weak self] in await self?.perform(name, seconds: event.seconds, pose: event.pose) }
        case "cancel": cancel()
        case "error": robot.endAI(event.text ?? "AI mode unavailable.")
        default: robot.endAI("Unexpected reply from the Mac.")
        }
    }

    private func startDictation() {
        status = "Starting dictation…"
        startup = Task { [weak self] in
            let allowed = await Dictation.authorize()
            guard let self, !Task.isCancelled, link != nil else { return }
            guard allowed else {
                robot.endAI("Allow speech recognition for Harambot in Settings to use AI mode.")
                return
            }
            let dictation = Dictation()
            do {
                try dictation.start { [weak self] words in
                    self?.heard = words
                } said: { [weak self] words in
                    self?.link?.send(["type": "say", "text": words])
                } failed: { [weak self] message in
                    self?.robot.endAI(message)
                }
            } catch {
                dictation.stop()
                robot.endAI("Couldn’t start dictation on this iPhone.")
                return
            }
            self.dictation = dictation
        }
    }

    /// From the Mac's "ready" on (never before the pairing token): it also keeps the link alive while the call starts.
    private func publish() {
        guard macReady else { return }
        link?.send(["type": "state", "tick": tick, "robot": robot.phase == .idle ? "unpowered" : robot.state,
                    "available": available])
    }

    func check() {
        guard !askingPermission else { return }
        if !robot.camera.running || (live && !fresh) {
            robot.endAI(robot.camera.error ?? "Camera stalled. AI mode ended.")
        } else if ContinuousClock.now > deadline {
            robot.endAI("Mac connection timed out. Check the AI bridge.")
        } else if macReady && !live && ContinuousClock.now > callDeadline {
            robot.endAI("The voice call didn’t start. Check the Mac’s Codex sign-in and network.")
        } else {
            publish()
        }
    }

    func heartbeat(standID: Int?) -> [String: Any] {
        let now = ContinuousClock.now
        let active = live && fresh && robot.foreground && now < deadline
        // A hold ends at its time, when the robot leaves Stand, or for good as soon as AI mode can't vouch for it.
        if hold != nil && (!active || now >= holdUntil || standID == nil) { release() }
        let moving = active && now < until ? current : nil
        if let moving, Self.views[moving] == nil {
            guard robot.canWalk && !robot.benchSupply && !robot.pending else { return still(standID) }
            switch moving {
            case "turn_left", "turn_right":
                return ["direction": ["drive": 0.0, "turn": moving == "turn_left" ? 0.75 : -0.75]]
            case "forward", "backward": return ["direction": moving, "speed": 0.055]
            case "step_left", "step_right": return ["direction": moving == "step_left" ? "left" : "right", "speed": 0.04]
            default: return still(standID)
            }
        }
        guard let standID else { return ["speed": 0] }
        // Stand: the arms from the hold; the head from the view being taken, else the hold.
        let held = hold ?? MacPose()
        var (yaw, pitch) = (held.yaw ?? 0, held.pitch ?? 0)
        if let moving, let view = Self.views[moving] { (yaw, pitch) = view }
        var pose: [String: Any] = ["stand_id": standID, "left": held.left ?? 0, "right": held.right ?? 0,
                                   "yaw": yaw, "pitch": pitch]
        if robot.armReach {
            pose["left_forward"] = held.leftForward ?? 0
            pose["right_forward"] = held.rightForward ?? 0
        }
        return ["speed": 0, "pose": pose]
    }

    private func still(_ standID: Int?) -> [String: Any] {
        guard let standID else { return ["speed": 0] }
        return ["speed": 0, "pose": ["stand_id": standID, "left": 0, "right": 0, "yaw": 0, "pitch": 0]]
    }

    private func release() {
        guard hold != nil else { return }
        hold = nil
        robot.camera.avoidance.invalidate(settle: .milliseconds(700))
    }

    func confirm(_ answer: Bool) { approved = answer }

    func policyResult(_ ok: Bool, _ message: String?) { policyReply = (ok, message) }

    private func perform(_ name: String, seconds: Double?, pose: MacPose?) async {
        do {
            try Task.checkCancellation()
            if name == "frame" {
                // The camera as it is: the first frame newer than the request.
                let asked = ContinuousClock.now
                while robot.camera.receivedAt <= asked && ContinuousClock.now < asked + .milliseconds(1500) {
                    try await Task.sleep(for: .milliseconds(30))
                }
                guard available.contains(name), robot.camera.receivedAt > asked, let jpeg = robot.camera.jpeg else {
                    finish(false, "No fresh camera frame.")
                    return
                }
                finish(true, "Frame captured.", jpeg: jpeg)
                return
            }
            if name == "pose" {
                guard let pose = pose?.checked, let seconds, seconds.isFinite, (2...30).contains(seconds) else {
                    finish(false, "Invalid pose.")
                    return
                }
                hold = pose
                holdUntil = .now + .seconds(seconds)
                robot.camera.avoidance.invalidate(settle: .milliseconds(1300))
                robot.heartbeat()
                // Past the slew (arms 200°/s, head 100°/s on the Pi), then a newer frame.
                try await Task.sleep(for: .milliseconds(1200))
                let settled = ContinuousClock.now
                while robot.camera.receivedAt <= settled && ContinuousClock.now < settled + .milliseconds(1500) {
                    try await Task.sleep(for: .milliseconds(30))
                }
                guard hold != nil, available.contains(name), robot.camera.receivedAt > settled,
                      let jpeg = robot.camera.jpeg else {
                    release()
                    finish(false, "The pose didn’t hold or no fresh camera view.")
                    return
                }
                let reach = robot.armReach || (pose.leftForward == 0 && pose.rightForward == 0)
                    ? "" : " This Pi has no forward arm swing: the arms only lifted."
                finish(true, "Posed; it holds for \(Int(seconds.rounded())) s in all, then returns to neutral.\(reach)",
                       jpeg: jpeg)
                return
            }
            if Self.views[name] != nil {
                current = name
                until = .now + .seconds(2)
                robot.heartbeat()
                // Wait past the neck slew, then require a newer frame even if the previous JPEG still decodes.
                try await Task.sleep(for: .milliseconds(name == "front" ? 650 : 1150))
                let settled = ContinuousClock.now
                while robot.camera.receivedAt <= settled && ContinuousClock.now < until {
                    try await Task.sleep(for: .milliseconds(30))
                }
                guard available.contains(name), robot.camera.receivedAt > settled, let jpeg = robot.camera.jpeg else {
                    finish(false, "No fresh camera view.")
                    return
                }
                finish(true, "View captured.", jpeg: jpeg)
                return
            }
            if !Self.turns.contains(name) {
                proposal = name
                approved = nil
                let expires = ContinuousClock.now + .seconds(12)
                while approved == nil && ContinuousClock.now < expires {
                    try await Task.sleep(for: .milliseconds(60))
                }
                proposal = nil
                guard approved == true else { finish(false, "Action declined or timed out."); return }
            }
            guard available.contains(name) else { finish(false, "Action unavailable now."); return }
            release()  // walking and tricks take the arms and head back
            if Self.policies.contains(name) {
                policyReply = nil
                robot.runAI(name)
                let expires = ContinuousClock.now + .seconds(3)
                while policyReply == nil && ContinuousClock.now < expires {
                    try await Task.sleep(for: .milliseconds(50))
                }
                let (ok, message) = policyReply ?? (false, "No policy acknowledgement.")
                finish(ok, message ?? (ok ? "Pi accepted \(policyName(name))." : "Pi declined the policy."))
            } else {
                let turn = Self.turns.contains(name)
                let initialStand = robot.standID
                let asked = seconds.map { $0.isFinite ? min(max($0, 0.3), 3) : 0 } ?? (turn ? 0.95 : 0.55)
                let duration: Duration = .milliseconds(Int(asked * 1000))
                current = name
                until = .now + duration
                robot.heartbeat()
                try await Task.sleep(for: duration)
                neutral()
                try await Task.sleep(for: .milliseconds(750))
                // The worker issues a fresh ID when it returns to Stand. Sampling Walk at the
                // end of the timer races the neutral heartbeat. All fours has no separate walking state.
                var settled: Bool {
                    initialStand == nil ? robot.state == "fours" : robot.standing && robot.standID != initialStand
                }
                let settleBy = ContinuousClock.now + .milliseconds(750)
                while !settled && ContinuousClock.now < settleBy {
                    try await Task.sleep(for: .milliseconds(50))
                }
                guard settled else {
                    finish(false, "Couldn’t verify the motion state.")
                    return
                }
                let length = String(format: "%.2g", asked)
                finish(true, "Sent \(length) s of \(policyName(name).lowercased()). Travel is unmeasured.")
            }
        } catch { /* cancel() has already cleared input. */ }
    }

    private func neutral() {
        if let current {
            if Self.views[current] != nil && current != "front" {
                robot.camera.avoidance.invalidate(settle: .milliseconds(700))
            }
            self.current = nil
            robot.heartbeat()
        }
    }

    private func finish(_ ok: Bool, _ message: String, jpeg: Data? = nil) {
        neutral()
        action = nil
        publish()
        var result: [String: Any] = ["type": "result", "id": lastID, "ok": ok, "message": message]
        if let jpeg {
            captures = captures.filter { $0.key > lastID - 8 }
            captures[lastID] = jpeg
            result["jpeg"] = jpeg.base64EncodedString()
        }
        link?.send(result)
    }

    private func cancel() {
        action?.cancel()
        release()
        proposal = nil
        if action != nil { finish(false, "Action cancelled.") }
    }

    func close() {
        live = false
        startup?.cancel()
        link?.close()
        link = nil
        action?.cancel()
        if current != nil || hold != nil { robot.camera.avoidance.invalidate(settle: .milliseconds(700)) }
        current = nil
        hold = nil
        call.stop()
        dictation?.stop()
        dictation = nil
        if ownsCamera && !robot.camera.avoidance.enabled { robot.camera.stop() }
    }
}
