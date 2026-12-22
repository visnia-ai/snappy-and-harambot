import Foundation
import simd

enum TakeMode: String, CaseIterable {
    case free = "Free take"
    case timed = "Timed take"
    case plate = "Empty background"
}

enum PartyShot: String, CaseIterable {
    case stunts = "Take One"
    case solo = "Cue the music"
    case prop = "Knife entrance"
    case straight = "3 m straight · Snappy only"
    var performance: Bool { self == .stunts || self == .solo || self == .prop }
    var routines: [Routine] { self == .stunts ? [.walk,.roll,.walk,.backflip] : [policy] }
    case entrance = "01 · Cold open"
    case hello = "02 · Hello"
    case through = "03 · Portal"
    case route = "04 · Gift detour"
    case cake = "05 · Cake reveal"
    case swing = "06 · Party groove"
    case dance = "07 · Dance"
    case trick = "08 · Trick"
    case roll = "09 · Alternate trick"
    case bye = "10 · Bow"
    var policy: Routine {
        switch self {
        case .prop,.entrance,.cake: return .carryStride
        case .stunts: return .walk
        case .solo: return .wideDance
        case .hello: return .salute
        case .straight,.through,.route: return .walk
        case .swing: return .smoothSwing
        case .dance: return .wideDance
        case .trick: return .backflip
        case .roll: return .roll
        case .bye: return .bow
        }
    }
    var seconds: Double {
        switch self { case .stunts: return 27
        case .straight: return 10.84
        case .solo: return 6
        case .prop,.route: return 7
        case .swing,.dance: return 8
        case .hello: return 4
        default: return 5 }
    }
    // The manual timer uses whole seconds. A preset sends its exact duration to the Pi.
    var timerSeconds: Int { Int(seconds.rounded(.up)) }
    var loaded: Bool { policy == .carryStride }
    var drives: Bool { policy == .walk || loaded }
    var summary: String {
        switch self {
        case .stunts: return "Walk → roll → turn back → backflip"
        case .straight: return "Traction sprint · timed · leave room past the line"
        case .solo: return "Wide dance · 6 s then return to Hold"
        case .prop: return "Carry forward · 5.2 s then stop with grip"
        case .entrance: return "Automatic · Snappy’s right 2.5 s"
        case .through: return "Automatic · forward 2.5 s"
        case .route: return "Automatic · right 2.5 s, pause, forward 2.5 s"
        case .cake: return "Automatic · right 1.5 s, settle"
        default: return policy.title
        }
    }
    func input(_ t: Double) -> Drive {
        // Start from confirmed Walk. Allow for the phone's 80 ms command interval.
        if self == .straight { return t >= 0.42 && t < seconds ? .raceSprint : .neutral }
        guard t >= 0.5 && t < seconds else { return .neutral }
        switch self {
        case .prop where t < 5.7: return Drive(fwd:0.55)
        case .stunts where t < 3.45: return Drive(fwd:0.7)
        case .entrance,.route:
            if t < 3 { return Drive(side:-0.5) }
        case .through where t < 3: return Drive(fwd:0.5)
        case .cake where t < 2: return Drive(side:-0.5)
        default: break
        }
        if self == .route && t >= 3.75 && t < 6.25 { return Drive(fwd:0.5) }
        return .neutral
    }
    func prompt(_ t: Double) -> String {
        if self == .stunts {
            switch t {
            case ..<6: return "Approach camera"
            case ..<14: return "Barrel roll"
            case ..<21: return "Turn to starting heading"
            default: return "Backflip"
            }
        }
        let v = input(t)
        if v.side < 0 { return "Snappy’s right" }
        if v.fwd > 0 { return "Forward ↑" }
        return "Still"
    }
}

struct FilmPlan {
    var shot: PartyShot?
    mutating func choose(_ s: PartyShot) {
        shot = s
        mode = .timed
        lead = 3
        action = s.timerSeconds
        tail = 2
    }
    var mode: TakeMode = .free
    var lead = 2
    var action = 5
    var tail = 1
    // Only the camera-only and rehearsal clocks use this. A linked flip
    // always uses its complete Pi trajectory, including the landing.
    var flipVideoSeconds = 12

    func actionSeconds(for routine: Routine?) -> Double {
        if routine?.flip == true { return Double(flipVideoSeconds) }
        if shot == .solo { return 9.6 } // includes both posture changes in rehearsal
        return routine?.scriptSeconds ?? shot?.seconds ?? Double(action)
    }

    func duration(for routine: Routine?) -> Double? {
        switch mode {
        case .free: return nil
        case .plate: return 5
        case .timed: return Double(lead + tail) + actionSeconds(for: routine)
        }
    }

    func cue(at t: Double, for routine: Routine?) -> String {
        switch mode {
        case .free: return "Free take"
        case .plate: return "Empty background · keep still"
        case .timed:
            if t < Double(lead) { return "Ready in \(lead - Int(t))" }
            let end = Double(lead) + actionSeconds(for: routine)
            if t < end, let shot, shot.drives, shot.policy == routine {
                return shot.prompt(t-Double(lead))
            }
            if t < end { return "Action · \(Int(ceil(end - t))) s" }
            return "Hold the shot"
        }
    }
}

extension Remote {
    var carrySession: Bool {
        #if targetEnvironment(simulator)
        guard endpoint == "127.0.0.1:18080" else { return false }
        #endif
        guard active, freshForSteeringCue, owns, ready, !uncertain, carrying, selected == .carryStride,
              let s = state, s.mode == "policy", s.policy == Routine.carryStride.id,
              s.handover?.owner == true, s.handover?.carrying == true, !s.filmFault,
              s.imu_paused != true, armInput == .still else { return false }
        return true
    }
    var carryStill: Bool {
        guard carrySession, drive == .neutral, let v = state?.command_si, v.count == 3 else { return false }
        return v.allSatisfy { $0.isFinite && abs($0) < 0.0001 }
    }
    func shotHint(_ plan: FilmPlan) -> String? {
        if plan.shot == .straight && state?.hasRaceSprint != true { return "Install the Traction sprint on Snappy" }
        if plan.shot?.drives == true && !freshForSteeringCue { return "Waiting for fresh steering feedback" }
        if let shot = plan.shot, shot.performance {
            guard selected == shot.policy, plan.action == shot.timerSeconds, plan.mode == .timed,
                  let state, shot.routines.allSatisfy(state.routines.contains) else {
                return "Select this performance again with the matching policies installed"
            }
            if shot == .stunts {
                guard let rates = state.film_gyro, !rates.isEmpty else { return "Take One needs the Pi Film gyro update and active Hold" }
                guard StuntApproval(self) != nil else { return "Wait for claws-down Hold and both flip limits" }
            }
            if shot == .prop && state.handover?.grip_nearly_closed == true { return "Check the prop in Carry before recording" }
        }
        guard plan.shot?.loaded == true else { return filmHint }
        guard plan.mode == .timed, carryStill, state?.filmStance == true,
              state?.handover?.actions.contains("present") == true else {
            return "Set the pose in Carry · long step and release both sticks"
        }
        return nil
    }
    var filmHint: String? {
        #if targetEnvironment(simulator)
        guard endpoint == "127.0.0.1:18080" else { return "Simulator · camera only" }
        #endif
        guard online, let state else { return "Offline · camera only" }
        guard !uncertain, !state.filmFault else { return state.warning ?? "Check power and torque" }
        guard canRun else { return "Policy cues need an active Hold" }
        if state.timed_return == true && state.neutral_pose == nil { return "Start from a neutral stand" }
        guard state.filmStance else { return "Get up on level ground before cueing" }
        guard let selected, state.routines.contains(selected) else { return "No compatible policy" }
        if selected.handover { return "Use the dashboard for the manual handover." }
        if selected.flip && (!canConfirmRun || state.timed_return != true) {
            return "A single flip needs claws-down Hold and a Pi with landing recovery."
        }
        if selected == .recover { return "Start back recovery from the dashboard." }
        if selected.script && (!canConfirmRun || state.timed_return != true) {
            return "Choreography needs claws-down Hold and the 51% playback runtime."
        }
        return nil
    }
}

/// A single explicit policy request, scoped to one recording and one uninterrupted Hold.
/// A loaded take only steers the existing owner’s Carry session.
@MainActor
private final class FilmLeg {
    typealias Stage = FilmMotion.Stage
    var automatic: Drive?
    func actionTime(_ t: Double) -> Double { t - changed }
    private(set) var stage: Stage = .lead
    let routine: Routine
    let shot: PartyShot?
    private var frameSeen = -1
    private var frameAt = 0.0
    private var lastDrive = Drive.neutral
    private var sawMotion = false
    private var sawStop = false
    private var stoppedAt: Double?
    private let origin: Int
    private let interruptions: Int
    private let returnPose: String?
    private let confirmedDrive: Int?
    private let lead, duration: Double
    private var policyID: String { shot == .straight ? Routine.raceID : routine.id }
    private var playbackID: String { shot == .straight ? Routine.raceID : routine.playbackID }
    private var lastTime = 0.0
    private var changed = 0.0
    private var requestFrame = 0
    private var sawBlend = false

    init?(_ robot: Remote, plan: FilmPlan) {
        guard plan.mode != .plate, plan.shot != .stunts, robot.shotHint(plan) == nil, let selected = robot.selected else { return nil }
        shot = plan.shot
        if let shot {
            guard plan.mode == .timed, selected == shot.policy, plan.action == shot.timerSeconds,
                  shot.loaded || (robot.state?.timed_return == true && robot.state?.neutral_pose == "down"),
                  robot.drive == .neutral else { return nil }
        }
        origin = robot.holdID
        interruptions = robot.filmInterruptions
        returnPose = robot.state?.timed_return == true ? robot.state?.neutral_pose : nil
        routine = selected
        confirmedDrive = selected.flip ? robot.runPercent(selected) : nil
        lead = plan.mode == .timed ? Double(plan.lead) : 0
        duration = shot == .solo ? 6 : plan.actionSeconds(for: selected)
    }

    func cancel(_ robot: Remote) {
        if shot?.loaded == true {
            if robot.drive != .neutral { robot.release() }
            stage = .interrupted
            return
        }
        if robot.owns && (stage == .starting || stage == .running || (stage == .holding && returnPose != nil)) {
            robot.hold()
        }
        stage = .interrupted
    }

    // t starts only after the video output acknowledges this recording.
    func advance(_ robot: Remote, at t: Double, recording: Bool) {
        guard stage != .done, stage != .interrupted else { return }
        guard recording, robot.active, robot.online, robot.owns, !robot.uncertain,
              let state = robot.state, !state.filmFault, robot.filmInterruptions == interruptions,
              state.routines.contains(routine), t >= lastTime, t - lastTime < 0.4 else {
            cancel(robot)
            return
        }
        if let shot, shot.drives {
            if state.frames != frameSeen { frameSeen = state.frames; frameAt = t }
            guard t - frameAt < 0.24, robot.freshForSteeringCue,
                  robot.selected == routine, shot.loaded || state.timed_return == true,
                  t - lastTime < 0.2 else { cancel(robot); return }
        }
        lastTime = t
        let age = t - changed
        if let shot, shot.loaded {
            guard robot.carrySession, robot.holdID == origin, robot.drive == lastDrive,
                  shot != .prop || state.handover?.grip_nearly_closed != true,
                  let measured = state.command_si, measured.count == 3, measured.allSatisfy({ $0.isFinite })
            else { cancel(robot); return }
            if stage == .lead {
                guard robot.carryStill, state.filmStance, state.handover?.actions.contains("present") == true,
                      t < lead + 0.2 else { cancel(robot); return }
                if t >= lead { stage = .running; changed = t }
                return
            }
            guard stage == .running else { cancel(robot); return }
            let next = shot.input(age)
            if next != lastDrive {
                if next == .neutral { robot.release(); stoppedAt = age } else { robot.steer(next) }
                lastDrive = next
            }
            if next != .neutral {
                let forward = shot == .prop
                let speed = forward ? measured[0] : -measured[1]
                guard abs(measured[forward ? 1 : 0]) < 0.0001, abs(measured[2]) < 0.0001,
                      speed >= 0 else { cancel(robot); return }
                if speed > 0.0001 { sawMotion = true }
            }
            if let stoppedAt, age - stoppedAt >= 0.3 {
                guard robot.carryStill else { cancel(robot); return }
                sawStop = true
            }
            if age > 1.1 && !sawMotion { cancel(robot); return }
            if age >= duration {
                guard sawMotion, sawStop, robot.carryStill else { cancel(robot); return }
                stage = .done
            }
            return
        }
        // An unsuccessful landing can already be in Hold. Preserve the Pi's
        // diagnostic and keep filming instead of sending a second Hold.
        if routine.flip, stage == .running || stage == .holding,
           robot.canRun, robot.holdID != origin, state.note != "done, returned down" {
            stage = .interrupted
            return
        }
        switch stage {
        case .lead:
            guard robot.holdID == origin, robot.selected == routine, robot.filmHint == nil,
                  !routine.flip || robot.runPercent(routine) == confirmedDrive,
                  t < lead + 0.25 else { cancel(robot); return }
            if t >= lead {
                requestFrame = state.frames
                stage = .starting
                changed = t
                if routine.script || routine.flip { robot.run(routine,confirmed:routine) }
                else { robot.run(routine,duration:duration,sprint:shot == .straight) }
            }
        case .starting:
            // A staged posture transition can take 9.3 s. Don't start the action clock
            // until both the reply and fresh telemetry identify our requested policy.
            guard age < 13, robot.holdID == origin,
                  robot.pending == "policy" || (robot.pending.isEmpty && robot.message == "policy: to policy:" + policyID)
            else { cancel(robot); return }
            if state.mode == "hold" && !sawBlend && age < 2 { return }
            guard state.policy == playbackID else { cancel(robot); return }
            if state.mode == "blend" { sawBlend = true; return }
            guard state.mode == "policy" else { cancel(robot); return }
            if robot.ready && state.frames > requestFrame {
                stage = .running
                changed = t
            }
        case .running:
            if let pose = returnPose {
                if returning(state, to:pose) {
                    stage = .holding
                    changed = t
                } else if robot.canRun && robot.holdID != origin && state.note == "done, returned " + pose {
                    stage = .done
                } else if (!routine.flip && age > duration + 2.5) || !robot.ready || state.mode != "policy" ||
                            state.policy != playbackID || robot.holdID != origin {
                    cancel(robot)
                }
                if let value = automatic ?? shot.flatMap({ $0.drives ? $0.input(age) : nil }) {
                    guard stage == .running else {
                        if robot.drive != .neutral { robot.release() }
                        return
                    }
                    guard robot.steering, !robot.carrying else { cancel(robot); return }
                    if value != robot.drive {
                        if value == .neutral { robot.release() } else { robot.steer(value) }
                    }
                }
                return
            }
            guard robot.ready, state.mode == "policy", state.policy == playbackID,
                  robot.holdID == origin else { cancel(robot); return }
            if age >= duration {
                stage = .holding
                changed = t
                robot.hold()
            }
        case .holding:
            if let pose = returnPose {
                if robot.canRun && robot.holdID != origin && state.note == "done, returned " + pose {
                    stage = .done
                } else if age > 12 || !returning(state, to:pose) {
                    cancel(robot)
                }
                return
            }
            if robot.canRun && robot.holdID != origin && robot.message == "hold: holding" {
                stage = .done
            } else if age >= 2 { cancel(robot) }
        case .done, .interrupted: break
        }
    }

    private func returning(_ state: Snapshot, to pose: String) -> Bool {
        state.mode == "blend" && state.note == (routine.flip ? "recovering landing" : "returning " + pose)
    }

    func cue(at t: Double) -> String {
        switch stage {
        case .lead: return "\(routine.title) in \(max(1, Int(ceil(lead-t))))"
        case .starting: return "Transition to \(routine.title)"
        case .running:
            if let shot, shot.drives { return shot.prompt(t-changed) }
            if routine.flip { return "\(routine.title) · one attempt" }
            return "\(routine.title) · \(max(1, Int(ceil(duration-t+changed)))) s"
        case .holding:
            if routine.flip { return "Recovering landing" }
            return returnPose == nil ? "Waiting for Hold" : "Returning to stand"
        case .done: return "Hold the shot"
        case .interrupted: return "Cue interrupted"
        }
    }
}

/// One explicit authorization for the two named attempts in a single recording.
/// An unrelated Hold, change in drive ceiling or reconnect invalidates it.
struct StuntApproval: Equatable {
    let hold, interruptions, connection: Int
    let walk, roll, backflip: Int

    @MainActor init?(_ robot: Remote) {
        guard robot.canRun, robot.selected == .walk, robot.freshForSteeringCue,
              let s = robot.state, s.neutral_pose == "down", s.timed_return == true,
              s.filmStance, s.handover == nil, s.film_gyro?.isEmpty == false,
              robot.drive == .neutral, PartyShot.stunts.routines.allSatisfy(s.routines.contains),
              let w = robot.runPercent(.walk), let r = robot.runPercent(.roll),
              let f = robot.runPercent(.backflip), [w,r,f].allSatisfy({ (1...100).contains($0) }) else { return nil }
        hold = robot.holdID
        interruptions = robot.filmInterruptions
        connection = robot.connectionID
        walk = w
        roll = r
        backflip = f
    }

    @MainActor func current(_ robot: Remote) -> Bool {
        robot.connectionID == connection && robot.filmInterruptions == interruptions &&
        robot.runPercent(.walk) == walk && robot.runPercent(.roll) == roll &&
        robot.runPercent(.backflip) == backflip
    }
}

/// Integrate body-axis rates, including when inverted. Snapshots overlap. Do not
/// integrate the same sample twice or extrapolate across a hole in the history.
struct FilmHeading {
    private var orientation = simd_quatd(real:1,imag:.zero)
    private var last: Double?
    var degrees: Double {
        let front = orientation.act(SIMD3<Double>(1,0,0))
        return atan2(front.y,front.x)*180 / .pi
    }
    var upright: Bool { orientation.act(SIMD3<Double>(0,0,1)).z > 0.94 }
    mutating func update(_ samples: [[Double]]?) -> Bool {
        guard let samples, let end = samples.last, end.count == 4, samples.count <= 16,
              samples.allSatisfy({ $0.count == 4 && $0.allSatisfy(\.isFinite) }) else { return false }
        guard var previous = last else { last = end[0]; return true }
        guard end[0] >= previous, samples.contains(where: { $0[0] == previous }) else { return false }
        for row in samples where row[0] > previous {
            let dt = row[0] - previous
            let rate = SIMD3(row[1],row[2],row[3])
            let speed = simd_length(rate)
            guard dt <= 0.06, speed.isFinite, speed*dt < .pi/2 else { return false }
            if speed > 0 {
                orientation = simd_normalize(orientation * simd_quatd(angle:dt*speed,axis:rate/speed))
            }
            previous = row[0]
        }
        last = previous
        return true
    }
}

@MainActor
final class FilmMotion {
    enum Stage { case lead, starting, running, holding, done, interrupted }
    let shot: PartyShot?
    private let approval: StuntApproval?
    private var leg: FilmLeg
    private var index = 0
    private var offset = 0.0
    private var settledAt: Double?
    private var lastTime = 0.0
    private var heading = FilmHeading()
    private var turnSign = 0.0
    private var lostRollHistory = false
    private var stoppedTurn = false
    private var sawDrive = false
    private var stopped = false
    private var lastFrame = -1
    private var frameAt = 0.0
    private(set) var issue: String?
    var routine: Routine { leg.routine }
    var stage: Stage {
        if stopped { return .interrupted }
        if settledAt != nil { return .holding }
        return leg.stage
    }

    init?(_ robot: Remote, plan: FilmPlan, approval: StuntApproval? = nil) {
        shot = plan.shot
        var first = plan
        if plan.shot == .stunts {
            guard let approval, approval == StuntApproval(robot), robot.shotHint(plan) == nil else { return nil }
            self.approval = approval
            first.shot = nil
            first.action = 4
        } else { self.approval = nil }
        guard let unit = FilmLeg(robot,plan:first) else { return nil }
        leg = unit
    }

    func cancel(_ robot: Remote) {
        guard !stopped else { return }
        stopped = true
        if leg.stage != .done && leg.stage != .interrupted { leg.cancel(robot) }
        if approval != nil && robot.selected == routine { robot.selected = .walk }
    }

    private func interrupt(_ robot: Remote, _ reason: String) {
        issue = reason
        cancel(robot)
    }

    func advance(_ robot: Remote, at t: Double, recording: Bool) {
        guard stage != .done && stage != .interrupted else { return }
        guard let approval else { leg.advance(robot,at:t,recording:recording); return }
        let steps = PartyShot.stunts.routines
        guard recording, robot.active, robot.owns, !robot.uncertain, approval.current(robot),
              let s = robot.state, !s.filmFault, s.handover == nil, s.timed_return == true,
              steps.allSatisfy(s.routines.contains), robot.selected == routine,
              t >= lastTime, t-lastTime < 0.2, t < 50, robot.freshForSteeringCue else {
            interrupt(robot,"Take One lost readiness"); return
        }
        lastTime = t
        if lastFrame != s.frames { lastFrame = s.frames; frameAt = t }
        guard t-frameAt < 0.24 else { interrupt(robot,"Lost Pi feedback"); return }
        // Losing just the overlapping gyro window is not a request to freeze
        // a running flip. The Pi still owns landing. Do not start another leg.
        if index < 3 && !lostRollHistory && !heading.update(s.film_gyro) {
            guard routine == .roll && [.starting,.running,.holding].contains(leg.stage) else {
                interrupt(robot,"Turn tracking interrupted"); return
            }
            lostRollHistory = true
        }
        if routine == .walk, leg.stage == .running, s.mode == "policy" {
            let age = leg.actionTime(t-offset)
            let turning = index == 2
            guard let measured = s.command_si, measured.count == 3, measured.allSatisfy(\.isFinite),
                  abs(measured[1]) < 0.0001, abs(measured[turning ? 0 : 2]) < 0.0001,
                  robot.drive == (leg.automatic ?? .neutral) else {
                interrupt(robot,"Unexpected steering"); return
            }
            let speed = turning ? measured[2]*turnSign : measured[0]
            guard speed >= -0.0001 else { interrupt(robot,"Wrong way"); return }
            if speed > 0.0001 { sawDrive = true }
            if age > 1.15 && !sawDrive { interrupt(robot,"Steering unconfirmed"); return }
            if turning {
                if heading.degrees * turnSign >= -12 { stoppedTurn = true }
                if age > 5.55 && !stoppedTurn { interrupt(robot,"Turn incomplete"); return }
                leg.automatic = age >= 0.5 && !stoppedTurn ? Drive(turn:0.75*turnSign) : .neutral
            } else {
                leg.automatic = PartyShot.stunts.input(age)
            }
        }
        leg.advance(robot,at:t-offset,recording:true)
        if leg.stage == .interrupted { interrupt(robot,"Check \(routine.title) and landing"); return }
        guard leg.stage == .done else { return }
        if lostRollHistory { interrupt(robot,"Roll finished · turn tracking lost"); return }
        if settledAt == nil { settledAt = t }
        guard robot.canRun, robot.holdID == approval.hold + index + 1,
              s.note == "done, returned down", robot.drive == .neutral else {
            interrupt(robot,"Return to Hold unconfirmed"); return
        }
        let elapsed = t - (settledAt ?? t)
        guard elapsed < 1.6 else { interrupt(robot,"Standing pose unconfirmed"); return }
        guard elapsed >= 0.32, s.neutral_pose == "down", s.filmStance else { return }
        guard routine != .walk || sawDrive else { interrupt(robot,"No steering response"); return }
        if index < 3 && !heading.upright { interrupt(robot,"Heading confidence lost"); return }
        switch index {
        case 0:
            guard abs(heading.degrees) < 20 else { interrupt(robot,"Approach off heading"); return }
        case 1:
            guard (30...155).contains(abs(heading.degrees)) else { interrupt(robot,"Unexpected roll heading"); return }
            turnSign = heading.degrees < 0 ? 1 : -1
        case 2:
            guard stoppedTurn && abs(heading.degrees) <= 16 else { interrupt(robot,"Check heading before backflip"); return }
        default:
            robot.selected = .walk
            settledAt = nil
            return
        }
        let next = steps[index+1]
        robot.selected = next
        var plan = FilmPlan()
        plan.mode = .timed
        plan.lead = 0
        plan.action = 6
        guard let fresh = FilmLeg(robot,plan:plan) else {
            robot.selected = .walk
            interrupt(robot,"Next move unavailable"); return
        }
        index += 1
        offset = t
        sawDrive = false
        settledAt = nil
        leg = fresh
    }

    func cue(at t: Double) -> String {
        if lostRollHistory { return "Finishing roll · no further moves" }
        if settledAt != nil { return "Checking claws-down Hold" }
        if approval != nil && leg.stage == .running {
            if index == 0 { return "1/4 · Approach camera" }
            if index == 2 { return stoppedTurn ? "3/4 · Settling" : "3/4 · Turn back" }
        }
        return leg.cue(at:t-offset)
    }
}
