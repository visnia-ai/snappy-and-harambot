import Foundation

extension BananaShot {
    var cameraOnly: Bool { self == .fruit || self == .detail || self == .edit }

    var actionHint: String {
        switch self {
        case .edit: "Full edit · guide only"
        case .fruit, .detail: "Timed camera only"
        case .walk: "Walk 2.64 s · stop · look left"
        case .look: "Turn head left"
        case .eyes: "Look left · nod"
        case .dash: "All fours · 4.8 s forward · clear path"
        case .bites: "3 push-ups · allow room to rise"
        }
    }
}

/// One explicit take, driven by FilmTake's confirmed recording clock. No queued
/// tasks survive Stop. All times are source seconds, before the storyboard edit.
@MainActor
final class BananaPerformance {
    enum Result {
        case playing(Double, String? = nil)
        case done
        case canceled
    }

    static func unavailable(_ shot: BananaShot, robot: Remote) -> String? {
        if shot == .edit { return "Choose an individual shot" }
        if shot.cameraOnly { return nil }
        #if targetEnvironment(simulator)
        guard robot.paired?.host == "127.0.0.1" else { return "Simulator requires the test robot" }
        #endif
        guard robot.connected else { return "Connect to Harambot" }
        guard !robot.benchSupply else { return "Battery power required" }
        guard !robot.camera.avoidance.enabled else { return "Turn off the obstacle view" }
        guard robot.standing || (shot == .bites && robot.onAllFours) else {
            return shot == .bites ? "Start in Stand or All fours" : "Enable motion and wait for Stand"
        }
        guard robot.leftArm.distance == 0, robot.rightArm.distance == 0 else { return "Center both arms" }
        guard robot.filmLinkReady else { return "Waiting for a fresh robot signal" }
        switch shot {
        case .walk:
            guard robot.supportsFilmSpeed(0.16) else { return "Select Walk · 16 cm/s required" }
        case .dash:
            guard robot.walkEnabled, robot.canRunPolicy("fours") else { return "Select Walk · All fours required" }
        case .bites:
            guard robot.canRunPolicy("pushup") else { return "Push-ups unavailable" }
        default: break
        }
        return nil
    }

    private let shot: BananaShot
    private let origin: Remote.WalkStart?
    private let interruptions: Int
    private var lastTime = 0.0
    private var began = false
    private var sawWalk = false
    private var returnedStand: Int?
    private var fours: UUID?
    private var sentDrive = false
    private var actionStart: Double?
    private var sawDescent = false
    private var finishedDips = false

    init(shot: BananaShot, robot: Remote) {
        self.shot = shot
        origin = robot.walkStart
        interruptions = robot.filmInterruptions
    }

    func advance(_ robot: Remote, elapsed: Double, start: ContinuousClock.Instant) -> Result {
        let t = elapsed - BananaShot.lead
        let zero = start + .seconds(BananaShot.lead)
        if shot.cameraOnly {
            return t >= BananaGuide.duration(shot) + 1 ? .done : .playing(elapsed)
        }
        guard robot.filmLinkReady, robot.filmInterruptions == interruptions, elapsed - lastTime <= 0.4 else {
            return .canceled
        }
        lastTime = elapsed
        if !began {
            guard t < 0.25, robot.walkStart == origin, Self.unavailable(shot, robot: robot) == nil else {
                return .canceled
            }
            if t < 0 { return .playing(elapsed) }
            began = true
            switch shot {
            case .dash: robot.runPolicy("fours")
            case .bites: robot.runPolicy("pushup")
            default: break
            }
        }

        switch shot {
        case .walk: return walk(robot, t, zero)
        case .look, .eyes:
            guard case .stand(let id) = origin, robot.walkStart == origin else { return .canceled }
            // The close-up begins partway through the turn. For the eye insert,
            // first reach the same gaze, then dip at the start of the usable clip.
            let pre = shot == .look ? 0.42 : 0.95
            let end = pre + BananaGuide.duration(shot) + 1
            if t >= end { return .done }
            guard robot.holdFilmSignal(.look(id, dip: shot == .eyes && t >= pre + 0.04),
                                       until: zero + .seconds(end)) else { return .canceled }
            return .playing(BananaShot.lead + max(0, t - pre), t < pre ? "Turning left" : nil)
        case .dash: return dash(robot, t, zero)
        case .bites: return bites(robot, t)
        case .fruit, .detail, .edit: return .canceled
        }
    }

    private func walk(_ robot: Remote, _ t: Double, _ zero: ContinuousClock.Instant) -> Result {
        // Simulation ticks 50 → 182. Frame 0 is already mid-stride at tick 84.
        let release = 2.64
        let guide = BananaShot.lead + max(0, t - 0.68)
        if t < release {
            if robot.state == "walk" { sawWalk = true }
            guard sawWalk ? robot.state == "walk" : (robot.state == "stand" && t < 0.6) else { return .canceled }
            if !sentDrive {
                guard robot.holdFilmSignal(.walk, until: zero + .seconds(release)) else { return .canceled }
                sentDrive = true
            }
            return .playing(guide, t < 0.68 ? "Starting walk" : nil)
        }
        guard sawWalk else { return .canceled }
        if returnedStand == nil {
            robot.clearFilmSignal()
            guard t < release + 1.5, ["walk", "stand"].contains(robot.state) else { return .canceled }
            guard robot.standing, let id = robot.standID, origin != .stand(id) else {
                return .playing(min(guide, BananaShot.lead + 2.3), "Waiting for Stand")
            }
            returnedStand = id
        }
        guard let id = returnedStand, robot.walkStart == .stand(id) else { return .canceled }
        // Never start the turn until the Pi confirms a new Stand after this walk.
        if t < 3.26 { return .playing(guide) }
        if actionStart == nil { actionStart = t }
        let turn = actionStart ?? t
        if t >= turn + 1.42 { return .done }
        guard robot.holdFilmSignal(.look(id, dip: false), until: zero + .seconds(turn + 1.42)) else {
            return .canceled
        }
        return .playing(BananaShot.lead + 2.58 + (t - turn))
    }

    private func dash(_ robot: Remote, _ t: Double, _ zero: ContinuousClock.Instant) -> Result {
        if fours == nil {
            guard t < 1.2, ["stand", "fours"].contains(robot.state) else { return .canceled }
            if robot.pending { return .playing(BananaShot.lead, "Waiting for All fours") }
            guard robot.acceptedPolicy == "fours" else { return .canceled }
            guard case .fours(let id) = robot.walkStart else {
                guard robot.walkStart == origin else { return .canceled }
                return .playing(BananaShot.lead, "Waiting for All fours")
            }
            fours = id
            actionStart = t
        }
        guard let id = fours, let down = actionStart, robot.walkStart == .fours(id),
              robot.walkEnabled else { return .canceled }
        // Fours is announced on entry, before the hands land. Leave the first
        // 1.2 seconds stationary, including the low-voltage arm lead.
        let age = t - down
        if age < 1.2 { return .playing(BananaShot.lead + min(0.92, age + 0.08), "Settling on all fours") }
        let drive = age - 1.2
        // 18 cm/s for 4.8 s follows the 4.4 s guide with lower peak demand.
        let duration = 4.8
        if drive < duration && !sentDrive {
            guard robot.holdFilmSignal(.dash(id), until: zero + .seconds(down + 1.2 + duration)) else {
                return .canceled
            }
            sentDrive = true
        } else if drive >= duration {
            robot.clearFilmSignal()
            if drive >= duration + 1.2 { return .done }
        }
        let reference = min(drive, duration) * 4.4 / duration + max(0, drive - duration)
        return .playing(BananaShot.lead + 0.92 + reference)
    }

    private func bites(_ robot: Remote, _ t: Double) -> Result {
        // One pushup request already includes three repetitions. It may first
        // descend from Stand, and the installed controller may rise afterwards.
        if actionStart == nil {
            guard t < 7 else { return .canceled }
            if robot.pending {
                return t < 1.2 ? .playing(BananaShot.lead, "Waiting for Push-ups") : .canceled
            }
            guard robot.acceptedPolicy == "pushup" else { return .canceled }
            if robot.state == "pushup_down" {
                sawDescent = true
                return .playing(BananaShot.lead, "Lowering to all fours")
            }
            guard robot.state == "pushup" else {
                guard !sawDescent, t < 1.2, robot.walkStart == origin else { return .canceled }
                return .playing(BananaShot.lead, "Waiting for Push-ups")
            }
            actionStart = t
        }
        let age = t - (actionStart ?? t)
        guard age < 14 else { return .canceled }
        if robot.state != "pushup" {
            guard age > 5, ["fours","fours_up","stand"].contains(robot.state) else { return .canceled }
            finishedDips = true
        }
        if finishedDips && age >= BananaGuide.duration(.bites) + 1 { return .done }
        return .playing(BananaShot.lead + 0.04 + age)
    }
}
