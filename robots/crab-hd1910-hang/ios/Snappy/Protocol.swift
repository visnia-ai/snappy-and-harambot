import Foundation

enum Routine: String, CaseIterable, Identifiable {
    // Film requests this versioned package explicitly. It never replaces manual Walk.
    static let raceID = "race-traction-v1"
    case walk = "crab-hang3-walk-stride13-7v4-s0"
    case raisedWalk = "walk-claws-up-bench1"
    case grasp = "crab-hang3-grasp-block-drive-7v4-s0"
    case carryStride = "crab-hang3-grasp-block-stride-7v4-s0"
    case smoothSwing = "arms-up-swing-late2-smooth-trial"
    case wideDance = "crab-dance-late2-wide-trial"
    case salute = "crab-hang3-salute2-late-7v4-s0"
    case recover = "recover-from-back"
    case roll = "barrel-roll-measured-trial"
    case backflip = "backflip-measured-trial"
    case gentle = "rave-gentle", bob = "rave-bob", scuttle = "rave-scuttle", bow = "rave-bow"
    case combined = "rave-combined", rave = "rave-full"
    var id: String { rawValue }
    // Older Pi versions also advertise every archived trial in the policies directory.
    // Keep the original handover available until the new gait is installed.
    static func available(in policies: [String]) -> [Routine] {
        let installed = Set(policies)
        return allCases.filter { installed.contains($0.id) && ($0 != .grasp || !installed.contains(carryStride.id)) }
    }
    var handover: Bool { self == .grasp || self == .carryStride }
    var flip: Bool { self == .roll || self == .backflip }
    var scriptSeconds: Double? {
        switch self {
        case .gentle, .bob, .scuttle, .bow: return 3.84
        case .combined: return 15.36
        case .rave: return 61.44
        default: return nil
        }
    }
    var script: Bool { scriptSeconds != nil }
    var confirmedRun: Bool { flip || script || self == .recover }
    var playbackID: String { script ? id + " (script only)" : id }
    var title: String {
        switch self {
        case .walk: return "Walk"
        case .salute: return "Salute"
        case .raisedWalk: return "Walk · claws up"
        case .grasp: return "Grasp & carry"
        case .smoothSwing: return "Smooth swing"
        case .wideDance: return "Wide dance"
        case .roll: return "Barrel roll"
        case .backflip: return "Backflip"
        case .recover: return "Recover from back"
        case .carryStride: return "Carry · long step"
        case .gentle: return "Gentle bob"
        case .bob: return "Full bob"
        case .scuttle: return "Scuttle"
        case .bow: return "Bow"
        case .combined: return "Rave · 15 s"
        case .rave: return "Crab Rave · full"
        }
    }
    var symbol: String {
        switch self {
        case .walk: return "figure.walk"
        case .smoothSwing: return "waveform.path"
        case .wideDance: return "music.note"
        case .raisedWalk: return "figure.arms.open"
        case .grasp, .carryStride: return "shippingbox"
        case .roll, .backflip: return "arrow.triangle.2.circlepath"
        case .recover: return "arrow.uturn.up.circle"
        case .gentle, .bob, .scuttle, .bow, .combined, .rave: return "music.note.list"
        case .salute: return "hand.raised"
        }
    }
}

struct Drive: Equatable {
    var fwd = 0.0, side = 0.0, turn = 0.0
    static let neutral = Drive()
    // Both filmed passes and the timed straight use the walker's own heading correction.
    static let raceSprint = Drive(fwd: 1)
    static func pad(x: Double, y: Double, speed: Double) -> Drive {
        let d = hypot(x,y)
        guard d.isFinite, d > 0.1 else { return .neutral }
        let k = min(1,max(0,speed)) / max(1,d)
        return Drive(fwd: -y*k, turn: -x*k)
    }
    var packet: [String:Any] { ["op":"command", "fwd":fwd, "side":side, "turn":turn] }
}

struct HandState: Decodable {
    let phase: String
    let actions: [String]
    let owner: Bool
    let offset: [Double]
    let grip_nearly_closed: Bool?
    let in_hold: Bool?
    var carrying: Bool { phase == "carry" }
    var guide: String {
        if grip_nearly_closed == true { return "The claw closed farther after Lift. Check the prop by sight." }
        switch phase {
        case "ready": return "Place the block in Snappy’s right claw. Support the ends and keep fingers clear."
        case "closing": return "Keep the block supported while the claw closes."
        case "gripped": return "Check the grip by sight. Let go and clear the arm before lifting."
        case "lifting": return "Lifting the block. Wait for the controls."
        case "carry": return "Release to hold the arm in place. Extend moves away from Snappy."
        case "dropping": return "Opening here. Keep the landing area clear."
        case "dropped": return "Check the prop is free and the arm path is clear before retracting."
        case "presenting": return "Bringing the block forward. Wait for the arm to stop."
        case "presented": return "Support the block by its ends before opening."
        case "held": return "Carry paused. Support the prop by its ends before opening the claw in place."
        case "opening": return "Wait for the claw to open."
        case "open": return "Remove the block. Clear both arms before returning to stand."
        default: return "Opening Snappy’s right claw. Wait before placing the block."
        }
    }
}

struct ArmInput: Equatable {
    var right = 0.0, up = 0.0, reach = 0.0, rotate = 0.0
    static let still = ArmInput()
    static func pad(x:Double,y:Double) -> ArmInput {
        let d = hypot(x,y)
        guard d.isFinite, d > 0.1 else { return .still }
        // A slightly off-axis thumb drag should still lift straight up.
        // Blend continuously out of the dead band for diagonal motion.
        func axis(_ a:Double) -> Double {
            let weight = min(1,max(0,(abs(a)/d-0.15)/0.15))
            return weight*a/max(1,d)
        }
        return ArmInput(right:axis(x),up:axis(-y))
    }
    var axes: [Double] { [right,up,reach,rotate] }
    // The Pi always uses Snappy's axes. Viewing the arm from the front
    // reverses left/right and apparent spin, leaving height and reach alone.
    func fromView(facing:Bool) -> ArmInput {
        facing ? ArmInput(right:-right,up:up,reach:reach,rotate:-rotate) : self
    }
}

struct Packet: Decodable {
    let state: Snapshot?
    let reply: String?
}
struct Health: Decodable {
    var volt: Double?
    var temp, status, current_mA: Int?
    var error: String?
}

struct LimbVoltage: Codable, Sendable {
    let median_v, min_v, age_s: Double
    let complete: Bool
}

struct SupplyStatus: Decodable {
    let pi_undervolt_now, lowering: Bool?
    let low_s, rail_v, rail_age_s: Double?
    let torque_cap: Int?
    let left_on: [Int]?
    let boot_id: String?
    let limb_voltage: [String:LimbVoltage]?

    private enum CodingKeys: String, CodingKey {
        case pi_undervolt_now, lowering, low_s, rail_v, rail_age_s, torque_cap, left_on, boot_id, limb_voltage
    }

    init(from decoder: Decoder) throws {
        let fields = try decoder.container(keyedBy: CodingKeys.self)
        pi_undervolt_now = try fields.decodeIfPresent(Bool.self, forKey: .pi_undervolt_now)
        lowering = try fields.decodeIfPresent(Bool.self, forKey: .lowering)
        low_s = try fields.decodeIfPresent(Double.self, forKey: .low_s)
        rail_v = try fields.decodeIfPresent(Double.self, forKey: .rail_v)
        rail_age_s = try fields.decodeIfPresent(Double.self, forKey: .rail_age_s)
        torque_cap = try fields.decodeIfPresent(Int.self, forKey: .torque_cap)
        left_on = try fields.decodeIfPresent([Int].self, forKey: .left_on)
        // Diagnostic fields must not invalidate control telemetry.
        boot_id = try? fields.decodeIfPresent(String.self, forKey: .boot_id)
        limb_voltage = try? fields.decodeIfPresent([String:LimbVoltage].self, forKey: .limb_voltage)
    }
}

struct MeasuredServoHealth: Decodable {
    let servo_count: Int
    let max_temp_c, voltage_flag_count: Int?
    let min_servo_v: Double?
}

struct DriveLimits: Decodable {
    let policy_percent: Double?
}

struct Snapshot: Decodable {
    let rave_clock_s: Double?
    let limits: DriveLimits?
    let gait_trial_percent: Int?
    let roll_percent: Int?
    let backflip_percent, rave_percent: Int?
    let handover: HandState?
    let shutdown_key, shutdown_challenge: String?
    let shutdown_pending: Bool?
    let timed_return: Bool?
    let back_ready: Bool?
    let neutral_pose: String?
    let stair_probe: Bool?
    let stair_film: Bool?
    let race_throw: Bool?
    let race_sprint: String?
    var hasRaceSprint: Bool { race_sprint == Routine.raceID && policies.contains(Routine.raceID) }
    let stair_stage: String?
    let stair_token: String?
    let power: SupplyStatus?
    let gravity: [Double]?
    let film_gyro: [[Double]]?
    let frames: Int
    let mode, note, fault: String
    let ids, torque_unknown: [Int]
    let joints, missing, policies, moves: [String]
    let policy: String?
    let move: Int?
    let imu_age_s, imu_hz, frame_ms, min_volt, max_temp: Double
    let imu_verified: Bool
    let imu_paused, position_retry: Bool?
    let imu_error: String?
    let health: [String:Health]
    let measured: MeasuredServoHealth?
    let torque_limit, overruns: Int
    let retries_by_id, misses_by_id: [String:Int]?
    let imu_bad_reads: Int?
    let q: [Double]?
    let command_si: [Double]?
    var minimumServoVoltage: Double? {
        if let measured { return measured.min_servo_v }
        return health.values.compactMap(\.volt).min()
    }
    var maximumServoTemperature: Int? {
        if let measured { return measured.max_temp_c }
        return health.values.compactMap(\.temp).max()
    }
    var recognized: Bool {
        let limbs = ["LF":10,"LM":20,"LR":30,"RF":40,"RM":50,"RR":60]
        let expected = limbs.flatMap { limb, base in
            (0..<(limb.hasSuffix("F") ? 5 : 3)).map { ("\(limb)_J\($0)_joint",base+$0) }
        }
        let map = Dictionary(uniqueKeysWithValues: expected)
        return ids.count == 22 && joints.count == 22 && Set(ids).count == 22 &&
            zip(joints,ids).allSatisfy { map[$0.0] == $0.1 }
    }
    var routines: [Routine] { Routine.available(in: policies) }
    var walking: Bool {
        mode == "policy" && (policy == Routine.walk.rawValue || policy == Routine.raisedWalk.rawValue ||
            (policy == Routine.raceID && hasRaceSprint) ||
            (policy.flatMap(Routine.init(rawValue:))?.handover == true &&
                handover?.owner == true && handover?.carrying == true))
    }
    var leftOn: [Int] { power?.left_on ?? [] }
    var lowering: Bool { power?.lowering == true }
    var released: Bool { mode == "off" && torque_unknown.isEmpty && leftOn.isEmpty && !lowering }
    // The limit is a controller command. The servo's actual effort can be lower.
    var liveLimit: String {
        if !torque_unknown.isEmpty || !leftOn.isEmpty { return "Unconfirmed" }
        if lowering || mode == "lowering" { return "Lowering" }
        if released { return "Off" }
        if !controllable { return "—" }
        let value = min(torque_limit, power?.torque_cap ?? torque_limit)
        return String(format:"%g%%",Double(value)/10)
    }
    var driveCaption: String {
        if released { return "Drive off" }
        let context = switch mode {
        case "hold": "Hold"
        case "blend", "plan": "Transition"
        case "policy" where walking: "Walk"
        case "policy": "Policy"
        default: "Live"
        }
        return "\(context) drive cap \(liveLimit)"
    }

    var walkTarget: String? {
        guard walking, let c = command_si, c.count == 3, c.allSatisfy({ $0.isFinite }) else { return nil }
        return String(format:"Target · forward %.1f  side %.1f cm/s  turn %.2f rad/s",100*c[0],100*c[1],c[2])
    }
    var controllable: Bool { ["hold","blend","plan","policy"].contains(mode) }
    // Voltage notifications are informational in every mode, including Film.
    var voltageNotice: String? {
        if power?.pi_undervolt_now == true { return "Pi input voltage low" }
        if let cap = power?.torque_cap, cap < torque_limit { return "Supply · torque capped at \(cap / 10)%" }
        let servoLow: Bool
        if let measured {
            servoLow = (measured.min_servo_v ?? min_volt) < min_volt || (measured.voltage_flag_count ?? 0) > 0
        } else {
            servoLow = health.values.contains(where:{
                ($0.volt ?? min_volt) < min_volt || (($0.status ?? 0) & 1) != 0
            })
        }
        if (power?.low_s ?? 0) > 0 || servoLow { return "Low voltage · Pi monitoring" }
        return nil
    }
    var retryingPosition: Bool {
        position_retry == true && ["policy", "plan", "blend"].contains(mode) && fault.isEmpty
    }
    var imuWaiting: Bool {
        imu_paused == true && ["policy", "plan", "blend"].contains(mode) && fault.isEmpty
    }
    var warning: String? {
        if !torque_unknown.isEmpty { return "Torque unconfirmed on IDs " + torque_unknown.map(String.init).joined(separator:", ") }
        if lowering { return "Lowering · wait for torque off" }
        if !leftOn.isEmpty { return "Torque left on after restart · use Lower" }
        if !fault.isEmpty { return fault }
        if !imuWaiting, let e = imu_error, !e.isEmpty { return e }
        if !missing.isEmpty && !retryingPosition { return "Missing " + missing.joined(separator:", ") }
        if !imu_verified { return "Verify IMU mounting on the Pi" }
        if !imuWaiting && imu_age_s > 0.1 { return "IMU stale · \(Int(imu_age_s*1000)) ms" }
        if frames == 0 || q?.count != 22 { return "Waiting for all joint positions" }
        for joint in joints {
            guard let h = health[joint] else { continue }
            if ((h.status ?? 0) & ~1) != 0 || h.error != nil { return "Check \(joint) feedback" }
            if let t = h.temp, Double(t) >= max_temp { return "High temperature at \(joint)" }
        }
        return nil
    }
}

extension Snapshot {
    // Hold cancels the handover and removes its actions. Recognize only the
    // stationary, open, right-hand offer observed on the race controller.
    // The operator must still check that the claw is empty.
    var parkedRaceOffer: Bool {
        guard recognized, mode == "hold", policy == nil, handover == nil, neutral_pose == nil,
              race_throw == true, (stair_stage == nil || stair_stage == "ready"), warning == nil, !imuWaiting,
              let gravity, gravity.count == 3, gravity[2] < -0.98,
              let q, q.count == 22 else { return false }
        let expected = ["LM":[-0.448,0.535,-1.707], "LR":[0.247,0.696,-2.485],
                        "LF":[-1.008,-0.874,0.147,-1.296,-0.173],
                        "RM":[0.440,-0.529,1.704], "RR":[-0.247,-0.700,2.493],
                        "RF":[1.506,-3.140,1.215,-1.193,0.597]]
        let angles = Dictionary(uniqueKeysWithValues: zip(joints,q))
        return expected.allSatisfy { limb, goal in
            goal.enumerated().allSatisfy { i, angle in
                guard let actual = angles["\(limb)_J\(i)_joint"] else { return false }
                return abs(actual-angle) < (i == 4 ? 0.07 : 0.13)
            }
        }
    }

    var filmFault: Bool {
        warning != nil
    }

    // Reject a flat start. This is a posture check, not a way to detect a support stand.
    var filmStance: Bool {
        guard let gravity, gravity.count == 3, gravity[2] < -0.9,
              let q, q.count == joints.count else { return false }
        let angles = Dictionary(uniqueKeysWithValues: zip(joints, q))
        return ["LR", "RR"].allSatisfy {
            abs(angles[$0 + "_J2_joint"] ?? 0) > 1.8
        }
    }
}
