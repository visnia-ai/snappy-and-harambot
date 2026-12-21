import AVFoundation
import SwiftUI

enum FilmShot: String, CaseIterable {
    case portal = "Portal walk"
    case monkey = "Monkey walk"
    case banana = "Banana"
    case chair = "Overhead chair"
    case combo = "Salute + backward roll"
    case backward = "Backward somersault"
    case plate = "Empty background"
    case free = "Free take"

    var guided: Bool { walkDuration != nil || self == .backward || self == .combo || self == .banana }
    var walkDuration: Double? {
        switch self {
        case .monkey: MonkeyTiming.duration
        case .portal: PortalTiming.duration
        case .chair: ChairRoute.duration
        default: nil
        }
    }

    var walkingState: String { self == .monkey ? "fours" : "walk" }
    var release: Double { PortalTiming.lead + (walkDuration ?? 0) }

    var duration: Double? {
        switch self {
        case .monkey: 8
        case .portal: 9
        case .chair: 21
        case .plate: 5
        case .backward, .combo, .banana, .free: nil
        }
    }

    func cue(at t: Double, timed: Bool, bananaFrame: Int) -> String {
        switch self {
        case .banana: return BananaShot.cue(frame: bananaFrame)
        case .monkey:
            if t < PortalTiming.lead {
                return timed ? "Hold · walk in \(Int(ceil(PortalTiming.lead-t)))" : "Line up the eyes and knuckles"
            }
            if t < 4 { return "Stay low · track back" }
            if t < release { return "Arc toward the front" }
            return "Hold the finish"
        case .chair:
            if t < PortalTiming.lead {
                return timed ? "Hold · walk in \(Int(ceil(PortalTiming.lead-t)))" : "Match chair and start · hold overhead"
            }
            if t < 7.6 { return "Hold steady · curve right" }
            if t < 12.2 { return "Keep the chair in frame" }
            if t < release { return "Follow the return to center" }
            return "Hold for the finish"
        case .combo:
            if t < RollTiming.lead {
                return timed ? "Hold · salute in \(Int(ceil(RollTiming.lead-t)))" : "Match mint · leave room on the left"
            }
            if t < RollTiming.lead + RollTiming.salute { return "Salute · hold steady" }
            if t < RollTiming.lead + RollTiming.salute + 2.4 { return "Backward roll · keep still" }
            return "Hold for the landing"
        case .backward:
            if t < RollTiming.lead { return "Match the mint outline" }
            if t < RollTiming.lead + 2.4 { return "Keep the phone still" }
            if t < RollTiming.lead + RollTiming.duration { return "Hold for the landing" }
            return "Hold the final pose"
        case .plate: return "Hold still · empty mat"
        case .free: return "Free take"
        case .portal:
            if t < PortalTiming.lead { return timed ? "Hold · walk in \(Int(ceil(PortalTiming.lead-t)))" : "Line up the eyes and feet" }
            if t < 3.42 { return "Track back · stay centered" }
            if t < PortalTiming.release { return "Portal · follow the outline" }
            if t < PortalTiming.push { return "Hold · let him settle" }
            if t < PortalTiming.hold { return "Move closer · aim at the nose" }
            return "Hold on the nose"
        }
    }
}

@Observable @MainActor
final class FilmTake {
    enum Phase { case idle, rehearsal, starting, recording, finishing }
    let camera = FilmCamera()
    private(set) var phase: Phase = .idle
    private(set) var shot = FilmShot.portal
    private(set) var bananaShot = BananaShot.walk
    private(set) var heldFrame: Int?
    var bananaFrame: Int {
        guard shot == .banana else { return 0 }
        return heldFrame ?? BananaGuide.frame(bananaShot, elapsed: guideTime)
    }
    var walk = false
    var showGuide = true
    var format = ""
    private(set) var verticalFOV = FilmGuide.defaultFOV

    func select(_ next: FilmShot) {
        guard !busy else { return }
        cancelWalk()
        shot = next
        heldFrame = nil
        if next.guided { showGuide = true }
        notice = nil
    }

    func selectBanana(_ next: BananaShot) {
        guard !busy else { return }
        select(.banana)
        bananaShot = next
    }

    func holdBanana(_ frame: Int?) {
        guard !busy, shot == .banana else { return }
        heldFrame = frame.flatMap { bananaShot.frames.contains($0) ? $0 : nil }
        showGuide = true
        notice = nil
    }

    private var performance: BananaPerformance?
    var performing: Bool { performance != nil }
    private(set) var performanceCue: String?

    var performanceBlock: String? {
        guard let robot, visible, robot.foreground, !busy, shot == .banana, issue == nil,
              !format.isEmpty, unsaved == nil, BananaGuide.available else { return "Camera unavailable" }
        if heldFrame != nil { return "Reset the held frame to perform" }
        return BananaPerformance.unavailable(bananaShot, robot: robot)
    }

    func recordPerformance() {
        guard let robot, performanceBlock == nil else { return }
        walk = false
        showGuide = true
        performance = BananaPerformance(shot: bananaShot, robot: robot)
        record()
    }

    private func endPerformance() {
        guard performing else { return }
        performance = nil
        performanceCue = nil
        robot?.clearFilmSignal()
    }

    func cancelPerformance() {
        guard performing else { return }
        endPerformance()
        notice = "Performance canceled · camera only"
    }

    var issue: String?
    var notice: String?
    var unsaved: URL?
    private(set) var elapsed: Double = 0
    private var robot: Remote?
    private var start = ContinuousClock.now
    private var pendingWalk: Remote.WalkStart?
    private var walking = false
    private var walkBegan: Double?
    private var rollStand: Int?
    private var rollBegan: Double?
    private(set) var rollRequested = false
    private static let rollPolicy = "reverse_somersault"

    var canStartRoll: Bool {
        guard let robot, let rollStand, visible, shot == .backward, phase == .recording,
              !rollRequested, robot.foreground, robot.standing, robot.standID == rollStand,
              !robot.benchSupply,
              robot.leftArm.distance == 0, robot.rightArm.distance == 0,
              robot.canRunPolicy(Self.rollPolicy), FilmGuide.rollAvailable else { return false }
        #if targetEnvironment(simulator)
        return robot.paired?.host == "127.0.0.1"
        #else
        return camera.recording
        #endif
    }

    // Only the explicit button during a confirmed recording can run this policy.
    func startRoll() {
        guard let robot, canStartRoll else { return }
        rollRequested = true
        robot.runPolicy(Self.rollPolicy)
    }

    private enum SequenceStep {
        case idle, lead, waitingForSalute, salute, waitingForRoll, rolling, tail
    }
    private var step = SequenceStep.idle
    private var stepTime = 0.0
    var sequencing: Bool { step != .idle }

    var trickReady: Bool {
        guard let robot, shot == .combo, visible, robot.foreground, robot.standing,
              !robot.benchSupply, !robot.camera.avoidance.enabled,
              robot.leftArm.distance == 0, robot.rightArm.distance == 0,
              robot.canRunPolicy("salute"), robot.canRunPolicy(Self.rollPolicy),
              FilmGuide.comboAvailable, issue == nil, !format.isEmpty, unsaved == nil else { return false }
        #if targetEnvironment(simulator)
        return robot.paired?.host == "127.0.0.1"
        #else
        return true
        #endif
    }

    func recordTrick() {
        guard !busy, trickReady else { return }
        rollStand = robot?.standID
        step = .lead
        showGuide = true
        record()
    }

    private func advanceTrick(_ robot: Remote) {
        let age = elapsed - stepTime
        let rollTime = RollTiming.lead + RollTiming.salute
        func change(_ next: SequenceStep) { step = next; stepTime = elapsed }
        func cancel() {
            resetRoll()
            notice = "Sequence canceled · camera only"
        }
        guard phase == .recording, robot.phase == .ready, robot.foreground, !robot.benchSupply,
              robot.ai == nil, !robot.controlling, !robot.camera.avoidance.enabled else { cancel(); return }
        switch step {
        case .idle: break
        case .lead:
            guard trickReady, robot.standID == rollStand, elapsed < RollTiming.lead + 0.25 else { cancel(); return }
            guideTime = min(elapsed, RollTiming.lead)
            if elapsed >= RollTiming.lead {
                change(.waitingForSalute)
                robot.runPolicy("salute")
            }
        case .waitingForSalute:
            if robot.state == "salute" { change(.salute) }
            else if age > 0.8 { cancel() }
        case .salute:
            guideTime = RollTiming.lead + min(age, RollTiming.salute - 0.02)
            if age > 3.8 { cancel(); return }
            if robot.state == "salute" { return }
            // Only a completed, steady salute from this take authorizes the second command.
            guard age > 2, let origin = rollStand, robot.saluteFrom == origin, trickReady,
                  robot.standID != origin else { cancel(); return }
            change(.waitingForRoll)
            robot.runPolicy(Self.rollPolicy)
        case .waitingForRoll:
            if robot.state == Self.rollPolicy { change(.rolling) }
            else if age > 0.8 { cancel() }
        case .rolling:
            guideTime = rollTime + min(RollTiming.duration, age)
            if robot.standing { change(.tail) }
            else if robot.state != Self.rollPolicy || age > 9 { cancel() }
        case .tail:
            guideTime = rollTime + RollTiming.duration
            if age >= 1 { stop() }
        }
    }

    private(set) var guideTime = 0.0
    private var file: URL?
    private var visible = false
    private var clock: Task<Void, Never>?
    private var waiting: Task<Void, Never>?

    var busy: Bool { phase != .idle }
    var live: Bool { phase == .starting || phase == .recording }
    var motionRequested: Bool { pendingWalk != nil || walking }

    func open(_ robot: Remote) async {
        self.robot = robot
        if robot.onAllFours { select(.monkey) }
        visible = true
        camera.onStart = { [weak self] url in self?.started(url) }
        camera.onFinish = { [weak self] url, problem in
            guard let self else { return }
            Task { await self.finished(url, problem) }
        }
        #if targetEnvironment(simulator)
        format = "Simulator"
        #else
        guard await AVCaptureDevice.requestAccess(for: .video) else {
            issue = "Allow Camera in Settings to film."
            return
        }
        let mic = await AVCaptureDevice.requestAccess(for: .audio)
        guard visible && !Task.isCancelled else { return }
        do {
            let settings = try await camera.prepare(microphone: mic)
            verticalFOV = settings.verticalFOV
            format = settings.label
            if !visible { camera.stop(shutdown: true) }
        } catch { issue = error.localizedDescription }
        #endif
    }

    func rehearse() {
        guard !busy, shot.guided else { return }
        showGuide = true
        heldFrame = nil
        walk = false
        notice = nil
        phase = .rehearsal
        beginClock()
    }

    func record() {
        guard let robot, !busy, issue == nil, visible, robot.foreground, !format.isEmpty, unsaved == nil else { return }
        if walk {
            #if targetEnvironment(simulator)
            // Simulated recording must never cause a physical action.
            guard robot.paired?.host == "127.0.0.1" else { walk = false; return }
            #endif
            guard robot.canFilmWalk(shot), let origin = robot.walkStart else {
                walk = false
                notice = shot == .monkey ? "Walk canceled · check All fours" : "Walk canceled · check Stand"
                return
            }
            pendingWalk = origin
        }
        walk = false
        notice = nil
        phase = .starting
        let url = URL.documentsDirectory.appendingPathComponent("Harambot-\(UUID().uuidString).mov")
        file = url
        #if targetEnvironment(simulator)
        started(url)
        #else
        camera.capture(url)
        waiting = Task {
            try? await Task.sleep(for: .seconds(4))
            if !Task.isCancelled, phase == .starting {
                stop()
                phase = .idle
                issue = "Recording didn’t start. Reopen Film."
            }
        }
        #endif
    }

    private func started(_ url: URL) {
        guard phase == .starting, file?.lastPathComponent == url.lastPathComponent,
              visible, robot?.foreground == true else {
            camera.stop()
            return
        }
        waiting?.cancel()
        phase = .recording
        if shot == .backward, let robot, robot.standing { rollStand = robot.standID }
        beginClock()
    }

    private func beginClock() {
        start = .now
        walkBegan = nil
        guideTime = 0
        clock = Task { [weak self] in
            while !Task.isCancelled {
                guard self != nil else { return }
                self?.advance()
                try? await Task.sleep(for: .milliseconds(16))
            }
        }
    }

    private func advance() {
        guard let robot, visible, robot.foreground, phase == .recording || phase == .rehearsal
        else { stop(); return }
        #if !targetEnvironment(simulator)
        if phase == .recording && !camera.recording { stop(); return }
        #endif
        let delta = start.duration(to: .now).components
        elapsed = Double(delta.seconds) + Double(delta.attoseconds) / 1e18
        if shot == .banana {
            if phase == .recording, let performance {
                switch performance.advance(robot, elapsed: elapsed, start: start) {
                case .playing(let time, let cue):
                    guideTime = time
                    performanceCue = cue
                case .done: stop()
                case .canceled:
                    #if DEBUG
                    print("Film interrupted", bananaShot, elapsed, robot.state, robot.filmLinkReady,
                          robot.filmInterruptions, robot.pending, robot.acceptedPolicy ?? "-")
                    #endif
                    cancelPerformance()
                }
                return
            }
            // Manual Record and Rehearse never issue robot commands.
            guideTime = elapsed
            if phase == .rehearsal && elapsed >= BananaShot.lead + BananaGuide.duration(bananaShot) + 1 {
                stop()
            }
            return
        }
        if shot == .combo {
            if phase == .rehearsal || !sequencing {
                guideTime = elapsed
                if phase == .rehearsal && elapsed >= RollTiming.lead + RollTiming.salute + RollTiming.duration + 1 {
                    stop()
                }
            } else {
                advanceTrick(robot)
            }
            return
        }
        if shot == .backward {
            if phase == .rehearsal {
                guideTime = elapsed
                if elapsed >= RollTiming.lead + RollTiming.duration + 1 { stop() }
            } else {
                // Hold the framing reference until the Pi confirms the roll.
                if rollBegan == nil && robot.state == Self.rollPolicy { rollBegan = elapsed }
                if let rollBegan { guideTime = RollTiming.lead + elapsed - rollBegan }
            }
            return
        }
        if let origin = pendingWalk {
            guard robot.canFilmWalk(shot), robot.walkStart == origin, phase == .recording, elapsed < PortalTiming.lead + 0.25 else {
                cancelWalk()
                notice = "Walk canceled"
                return
            }
            if elapsed >= PortalTiming.lead {
                pendingWalk = nil
                walking = robot.startFilmWalk(shot, until: start + .seconds(shot.release))
                if !walking { notice = "Walk canceled" }
            }
        }
        if walking {
            if walkBegan == nil && robot.state == shot.walkingState { walkBegan = elapsed }
            if elapsed >= shot.release {
                cancelWalk()
            } else if !robot.walkEnabled || !robot.controlling ||
                        (walkBegan != nil && robot.state != shot.walkingState) ||
                        (walkBegan == nil && elapsed > PortalTiming.lead + 0.6) {
                cancelWalk()
                notice = "Walk interrupted"
            }
        }
        // All fours stays in the same state during a stride. Upright walks wait for Walk.
        // Never extend the motion deadline to compensate for a delayed reply.
        if walking && walkBegan == nil {
            guideTime = PortalTiming.lead
        } else if let walkBegan {
            guideTime = PortalTiming.lead + elapsed - walkBegan
        } else {
            guideTime = elapsed
        }
        if let duration = shot.duration, elapsed >= duration { stop() }
    }

    func cancelWalk() {
        pendingWalk = nil
        walking = false
        walk = false
        robot?.finishFilmWalk()
    }

    private func resetRoll() {
        step = .idle
        stepTime = 0
        rollBegan = nil
        rollStand = nil
        rollRequested = false
    }

    func stop() {
        endPerformance()
        resetRoll()
        cancelWalk()
        waiting?.cancel()
        clock?.cancel()
        elapsed = 0
        guideTime = 0
        if phase == .rehearsal {
            phase = .idle
        } else if live {
            phase = .finishing
            #if targetEnvironment(simulator)
            phase = .idle
            notice = "Simulator · no file"
            #else
            camera.stop()
            #endif
        }
    }

    private func finished(_ url: URL, _ problem: String?) async {
        guard file?.lastPathComponent == url.lastPathComponent else { return }
        endPerformance()
        resetRoll()
        cancelWalk()
        clock?.cancel()
        waiting?.cancel()
        phase = .finishing
        elapsed = 0
        guideTime = 0
        defer { phase = .idle; file = nil }
        if let problem {
            notice = problem
            if FileManager.default.fileExists(atPath: url.path) { unsaved = url }
            return
        }
        do {
            let recorded = await FilmCamera.recordedFormat(url)
            try await FilmCamera.save(url)
            try? FileManager.default.removeItem(at: url)
            notice = recorded.map { "Saved · " + $0 } ?? "Saved to Photos"
        } catch {
            // Keep the original file when Photos permission or the import fails.
            unsaved = url
            notice = "Use Share to save this take"
        }
    }

    func close() {
        visible = false
        stop()
        camera.stop(shutdown: true)
    }
}
