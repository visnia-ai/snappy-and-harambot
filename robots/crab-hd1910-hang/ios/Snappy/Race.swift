// One phone, two independent links. Time estimates travel on a marked course.
struct Race {
    enum Phase: String {
        case start = "Starting together", slow = "Opening leg", offer = "Offering claw"
        case ready = "Place prop · clear hands", grip = "Recording closed claw", lift = "Lifting"
        case frame = "Frame throw", carry = "Carrying", settle = "Settling", toss = "Throwing", down = "Returning down"
        case sprint = "Sprint", finish = "Finishing", done = "Finished", abort = "Stopped"
    }
    enum Action: Equatable {
        case withdraw, film, wait, walk(Double), sprint(Double), steer(Drive), offer, lift, release, toss, stop, finish
    }
    struct Feedback {
        var healthy = true, standing = true, walking = false, returned = false
        var snappyWalking = false, settled = false, gripWarning = false
        var snappySprinting = false
        var hand: String?
        var filming = true
    }
    // One-based camera-board numbers. Each replay ends locally. A detail
    // must never advance into a throw, another take or a full-course run.
    enum Cut: String {
        case master, still, portrait, glance, launch, lead, approach, offer, reveal, toss, retreat, pass, reaction, chase, finish
        init(shot: Int) {
            switch shot {
            case 1,3: self = .glance
            case 2,22: self = .portrait
            case 4: self = .launch
            case 5...7: self = .lead
            case 8...9: self = .approach
            case 10...11: self = .offer
            case 12: self = .reveal
            case 13...14: self = .toss
            case 15,16: self = .retreat
            case 17: self = .pass
            case 18: self = .reaction
            case 19...20: self = .chase
            case 21: self = .finish
            default: self = .still
            }
        }
        var loaded: Bool { self == .reveal || self == .toss }
        var fast: Bool { self == .pass || self == .chase || self == .finish }
        var needsSprint: Bool { self == .master || fast }
        var setup: String {
            switch self {
            case .master: return ""
            case .still: return "Camera only · no movement"
            case .portrait: return "Claws down · Snappy walks for 1.6 s, Harambot stays"
            case .glance: return "Both standing · Harambot nods"
            case .launch: return "Line up at start · both walk 3 s"
            case .lead: return "Harambot slightly ahead · both walk 4 s"
            case .approach: return "Empty claw · approach 2.5 s, offer and retract"
            case .offer: return "Empty claw · offer and retract · keep hands clear"
            case .reveal: return "12A empty → load off camera → 12B Carry · no throw"
            case .toss: return "Loaded Carry · clear landing area · throw then Hold"
            case .retreat: return "Snappy still · clear 30 cm behind Harambot"
            case .pass: return "Traction pass · Harambot stays in Stand"
            case .reaction: return "Both standing · Harambot looks down then up"
            case .chase: return "Traction chase · both run · allow space past tape"
            case .finish: return "Traction finish · leave space past the line"
            }
        }
        var seconds: Double {
            switch self {
            case .portrait: return 1.6
            case .launch: return 3
            case .lead: return 4
            case .pass: return 2.10
            case .chase: return 2.72
            case .finish: return 1.76
            case .approach: return 2.5
            default: return 0
            }
        }
    }
    let cut: Cut
    private var readyAt: Double?
    private let preload: Bool
    private var detailWalk = false
    private mutating func detail(_ t: Double, _ f: Feedback) -> Action {
        let age = t - since
        guard f.filming, age < 10, cut != .still,
              !f.walking || [.launch,.lead,.chase,.finish,.retreat].contains(cut)
        else { return enter(.abort,t,.stop) }
        switch phase {
        case .start:
            guard f.standing else { break }
            switch cut {
            case .glance,.reaction:
                look = cut == .glance ? (age < 0.8 ? 0.30 : 0) : (age < 1.4 ? 0.5 : age < 2.1 ? -0.25 : 0)
                return age > 3 ? enter(.done,t,.finish) : .wait
            case .retreat:
                look = 0.42
                partnerSpeed = -0.102
                partnerStart = t
                return enter(.slow,t)
            case .offer: return enter(.ready,t,.offer)
            case .reveal,.toss:
                if cut == .reveal && !preload { return enter(.ready,t,.offer) }
                guard f.settled && f.hand == "carry" else { break }
                return enter(.carry,t)
            default: return enter(.slow,t,cut.fast ? .sprint(cut.seconds) : .walk(cut.seconds))
            }
        case .slow:
            if cut == .retreat {
                if age < 2.12 { return .wait }
                guard partnerSeen else { break }
                partnerStart = nil
                partnerSpeed = 0
                return enter(.finish,t)
            }
            if f.snappyWalking {
                if openingAt == nil {
                    guard f.standing else { break }
                    openingAt = t
                    if [.launch,.lead,.chase,.finish].contains(cut) {
                        partnerStart = t
                        partnerSpeed = cut.fast ? 0.12 : openingSpeed
                    }
                }
                let walkAge = t - (openingAt ?? t)
                if cut == .pass { look = walkAge < 1.6 ? 0.42 : 0 }
                if cut == .launch && walkAge < 0.2 { return .wait }
                if cut.fast { return walkAge >= Self.centre ? .steer(.raceSprint) : .wait }
                return .steer(Drive(fwd: cut == .portrait ? 0.3 : speed))
            }
            if let began = openingAt {
                guard t-began >= cut.seconds-0.4,
                      partnerStart == nil || partnerSeen else { break }
                detailWalk = true
                if cut != .finish { partnerSpeed = 0; partnerStart = nil }
                return enter(.finish,t,.release)
            }
            if age < 3 { return .wait }
        case .finish:
            if partnerStart != nil {
                if t - (partnerStart ?? t) < 3.6 { return .wait }
                partnerStart = nil
                partnerSpeed = 0
                brakedAt = t
            }
            if f.standing && (detailWalk ? f.returned : true) && t-(brakedAt ?? since) >= 1 {
                if cut == .approach { return enter(.ready,t,.offer) }
                return enter(.done,t,.finish)
            }
            if age < 7 { return .wait }
        case .ready:
            if f.hand == "ready" {
                if readyAt == nil { readyAt = t }
                if let at = readyAt, t-at > 2.4 { return enter(.down,t,.withdraw) }
            } else if readyAt != nil { break }
            if age < 8 { return .wait }
        case .carry:
            guard f.hand == "carry" else { break }
            if age >= (cut == .reveal ? 1.2 : 2.2) { return enter(.settle,t,.release) }
            return age >= 0.2 ? .steer(Drive(fwd: 0.55)) : .wait
        case .settle:
            guard f.hand == "carry" else { break }
            if f.settled && age > 0.6 {
                return cut == .reveal ? enter(.done,t,.finish) : enter(.toss,t,.toss)
            }
            if age < 4 { return .wait }
        case .toss:
            if f.hand == "throwing" { return enter(.down,t) }
            if age < 1 { return .wait }
        case .down:
            if cut == .toss && age > 0.85 && age < 2.6 { look = 0.42 } else { look = 0 }
            if f.returned && f.standing { return enter(.done,t,.finish) }
            if age < 6 { return .wait }
        default: break
        }
        return enter(.abort,t,.stop)
    }
    let speed: Double
    private(set) var phase = Phase.start
    private var since = 0.0, last = 0.0
    // The Monkey & the Crab, frame 309. At release the lead is about
    // 52 cm. Here both lanes use elapsed time, not measured distance.
    let metres: Int
    private var speedIndex: Int { min(4,max(0,Int((speed*20).rounded())-6)) }
    // At the extremes the opening walk can yaw across the lane before the
    // sprint establishes its heading. Keep the requested launch, then use
    // the straighter 40% approach to the prop mark in the continuous run.
    var opening: Double { [13.2,12.8,12.5,12.5,12.08][speedIndex] }
    private func openingDrive(_ elapsed: Double) -> Drive {
        let approachAt = speedIndex == 3 ? 1.12 : 2.78
        return Drive(fwd: elapsed < approachAt ? speed : 0.4)
    }
    private var openingSpeed: Double {
        if cut == .master { return 1.55 / opening }
        return [1.415/16.4,1.48/14.2,1.55/12.5,1.57/11.6,1.61/10.8][speedIndex]
    }
    private(set) var look = 0.0
    // Both recorded master runs include the approach and throw. About
    // 1.13 m is already covered by the time the claws return to Hold.
    static let centre = 0.42
    static func sprintSeconds(_ metres: Int) -> Double { metres == 2 ? 4.00 : 7.24 }
    static let passPause = 3.04
    var pursuit: Double { metres == 2 ? 5.2 : 8.6 }
    private var sprintStart: Double?
    private var openingAt: Double?
    private var brakedAt: Double?
    private var secondAt: Double?
    private var retreatFinished = false
    private var partnerStart: Double?
    private var partnerSeen = false
    private(set) var partnerSpeed = 0.0
    var duration: Double { Self.sprintSeconds(metres) }
    var sprintExpected: Bool { phase == .sprint || (phase == .slow && cut.fast) }
    init(speed: Double, metres: Int = 2, loaded: Bool = false, cut: Cut = .master) {
        self.cut = cut
        preload = loaded
        self.speed = speed
        self.metres = metres
        if loaded && cut == .master { phase = .frame }
    }

    private mutating func enter(_ next: Phase, _ now: Double, _ action: Action = .wait) -> Action {
        phase = next
        since = now
        if next == .abort || next == .done { partnerSpeed = 0; look = 0 }
        return action
    }

    mutating func tick(_ t: Double, _ f: Feedback, confirm: Bool = false) -> Action {
        if phase == .abort || phase == .done { return .wait }
        guard f.healthy, t >= last, t-last < 0.32, (0.3...0.5).contains(speed),
              f.standing || f.walking, !f.gripWarning else { return enter(.abort,t,.stop) }
        last = t
        if f.snappyWalking && f.snappySprinting != sprintExpected {
            return enter(.abort,t,.stop)
        }
        let age = t - since
        if !f.standing && ![.slow,.sprint,.offer,.finish].contains(phase) {
            return enter(.abort,t,.stop)
        }
        if let began = partnerStart {
            if f.walking { partnerSeen = true }
            if (partnerSeen && !f.walking) || (!partnerSeen && t-began > 2) {
                return enter(.abort,t,.stop)
            }
        }
        // Both the course and 12A/B wait for explicit handoff between recordings.
        let loadingReveal = cut == .reveal && [.ready,.grip,.lift,.frame].contains(phase)
        if cut != .master && !loadingReveal { return detail(t,f) }
        switch phase {
        case .start:
            guard f.standing else { break }
            return enter(.slow,t,.walk(opening))
        case .slow:
            if age > opening + 5 { break }
            if f.snappyWalking {
                if openingAt == nil {
                    guard f.standing else { break }
                    openingAt = t
                    partnerStart = t
                    partnerSpeed = openingSpeed
                }
                if t - (openingAt ?? t) >= opening {
                    guard partnerSeen else { break }
                    partnerStart = nil
                    partnerSpeed = 0
                }
                let elapsed = t - (openingAt ?? t)
                return elapsed >= 0.20 ? .steer(openingDrive(elapsed)) : .wait
            }
            if let began = openingAt {
                guard t-began >= opening-0.6 && partnerSeen else { break }
                partnerSpeed = 0
                partnerStart = nil
                return enter(.offer,t,.release)
            }
            if age < 3 { return .wait }
        case .offer:
            if f.returned && f.standing { return enter(.ready,t,.offer) }
            if age < 5 { return .wait }
        case .sprint:
            if sprintStart == nil {
                if !f.snappyWalking { if age < 3 && f.standing { return .wait }; break }
                guard f.standing else { break }
                sprintStart = t
                partnerStart = t
                partnerSeen = false
                partnerSpeed = -0.102
            }
            let elapsed = t - (sprintStart ?? t)
            look = elapsed < Self.passPause - 0.55 ? 0.42 : 0
            if elapsed > duration + 2 { break }
            if elapsed >= 2.12 && !retreatFinished {
                guard partnerSeen else { break }
                partnerStart = nil
                partnerSpeed = 0
                retreatFinished = true
            }
            if elapsed >= Self.passPause && partnerStart == nil {
                guard f.standing else { break }
                partnerStart = t
                partnerSeen = false
                // Harambot finishes on its own clock after Snappy has braked.
                partnerSpeed = metres == 2 ? 0.10 : 0.20
            }
            if f.snappyWalking { return elapsed >= Self.centre ? .steer(.raceSprint) : .wait }
            guard elapsed >= duration - 0.6 && partnerSeen else { break }
            return enter(.finish,t,.release)
        case .finish:
            if let started = partnerStart, t-started >= pursuit {
                partnerSpeed = 0
                partnerStart = nil
                brakedAt = t
            }
            if let stop = brakedAt, t-stop > 0.8, f.standing && f.returned {
                return enter(.done,t,.finish)
            }
            if age < 9 { return .wait }
        case .ready:
            if age > 45 || !f.standing { break }
            if f.hand == "gripped" && confirm && !f.filming {
                if cut == .reveal { return enter(.grip,t,.film) }
                return enter(.lift,t,.lift)
            }
            return .wait
        case .grip:
            guard f.hand == "gripped" else { break }
            if f.filming {
                if secondAt == nil { secondAt = t }
                if let began = secondAt, t-began >= 1.2 { return enter(.lift,t,.lift) }
            } else if secondAt != nil { break }
            if age < 4 { return .wait }
        case .lift:
            if cut == .reveal && !f.filming { break }
            if f.hand == "carry" && f.settled {
                return cut == .reveal ? enter(.carry,t) : enter(.frame,t,.film)
            }
            if age < 5 { return .wait }
        case .frame:
            guard f.hand == "carry", f.settled, age < 8 else { break }
            if f.filming {
                if secondAt == nil { secondAt = t }
                if let began = secondAt, t-began >= 2.4 { return enter(.carry,t) }
            }
            return .wait
        case .carry:
            guard f.hand == "carry" else { break }
            if age >= 2.2 { return enter(.settle,t,.release) }
            return age >= 0.2 ? .steer(Drive(fwd: 0.55)) : .wait
        case .settle:
            if f.settled { return enter(.toss,t,.toss) }
            if age < 4 { return .wait }
        case .toss:
            if f.hand == "throwing" { return enter(.down,t) }
            if age < 1 { return .wait }
        case .down:
            if age > 0.85 { look = 0.42 }
            if f.returned && f.standing { return enter(.sprint,t,.sprint(duration)) }
            if age < 6 { return .wait }
        case .done, .abort: break
        }
        return enter(.abort,t,.stop)
    }
}
