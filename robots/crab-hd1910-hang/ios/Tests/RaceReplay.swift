@main
struct RaceReplay {
    static func testShots() {
        for number in 1...22 {
            let cut = Race.Cut(shot:number)
            precondition(cut != .still && cut != .master)
            for speed in [0.3,0.4,0.5] {
                var race = Race(speed:speed,loaded:cut.loaded,cut:cut)
                var f = Race.Feedback(settled:cut.loaded,hand:cut.loaded ? "carry" : nil)
                var throwsSeen = 0, walks = 0, offers = 0, withdrawals = 0
                var walkEnd = -1.0, returnAt = -1.0, readyAt = -1.0
                var moved = false
                for tick in 0...550 {
                    let t = Double(tick)*0.04
                    if t >= readyAt && readyAt >= 0 { f.hand = "ready"; readyAt = -1 }
                    if t >= walkEnd && walkEnd >= 0 {
                        f.snappyWalking = false; walkEnd = -1; returnAt = t+1.6
                    }
                    if t >= returnAt && returnAt >= 0 {
                        f.returned = true; f.hand = nil; returnAt = -1
                    }
                    f.walking = race.partnerSpeed != 0
                    f.standing = !f.walking
                    var interrupted = race
                    var bad = f
                    bad.filming = false
                    precondition(interrupted.tick(t,bad) == .stop)
                    precondition(interrupted.partnerSpeed == 0 && interrupted.tick(t+0.04,f) == .wait)
                    let action = race.tick(t,f)
                    moved = moved || race.partnerSpeed != 0 || race.look != 0
                    switch action {
                    case .walk(let seconds):
                        walks += 1
                        f.snappyWalking = true
                        walkEnd = t+seconds
                    case .steer: moved = true
                    case .offer:
                        moved = true; offers += 1; readyAt = t+3.4; f.returned = false
                    case .withdraw:
                        precondition(f.hand == "ready")
                        withdrawals += 1; returnAt = t+1.8; f.hand = nil
                    case .toss:
                        precondition(f.hand == "carry" && f.settled)
                        throwsSeen += 1; f.hand = "throwing"; returnAt = t+2.9
                    case .release,.wait,.finish: break
                    default: fatalError("Unexpected action for take \(number) at \(t): \(action)")
                    }
                    if race.phase == .done { break }
                }
                precondition(race.phase == .done && race.partnerSpeed == 0 && race.look == 0 && moved,"take \(number) \(race.phase)")
                precondition(throwsSeen == ((13...14).contains(number) ? 1 : 0))
                precondition(offers == ((8...11).contains(number) ? 1 : 0) && offers == withdrawals)
                precondition(walks == (cut.seconds > 0 ? 1 : 0))
                if number == 12 { precondition(f.hand == "carry") }
            }
        }
        print("PASS 22 separate takes × 3 settings, interrupted at every tick, no unintended continuations")
    }
    static func main() {
        testShots()
        for accept in [false,true] {
            var r = Race(speed:0.4,cut:.reveal)
            var f = Race.Feedback()
            var grips = 0, cameras = 0
            for tick in 0...1200 {
                let t = Double(tick)*0.04
                if tick == 70 { f.filming = false }
                if tick == 120 { f.hand = "gripped" }
                if tick == 145 { f.hand = "ready" }
                if tick == 190 { f.hand = "gripped" }
                var interrupted = r
                var lost = f
                lost.healthy = false
                precondition(interrupted.tick(t,lost,confirm:true) == .stop)
                switch r.tick(t,f,confirm:accept && tick == 200) {
                case .offer: f.hand = "ready"
                case .lift: precondition(f.filming && tick >= 230); grips += 1; f.hand = "carry"; f.settled = true
                case .film: precondition(tick == 200 && !f.filming); cameras += 1; f.filming = true
                case .steer: precondition(f.filming && cameras == 1)
                case .wait,.release,.finish: break
                case .stop: precondition(!accept && t > 45)
                default: fatalError("unwanted reveal movement")
                }
                if r.phase == .done || r.phase == .abort { break }
            }
            precondition(grips == (accept ? 1 : 0) && cameras == grips)
            precondition(r.phase == (accept ? .done : .abort))
        }
        print("PASS 12A/B explicit handoff, interruption and timeout, no throw")
        for speed in [0.3,0.35,0.4,0.45,0.5] {
            for length in [2,3] {
                for loaded in [false,true] {
                    var r = Race(speed:speed,metres:length,loaded:loaded)
                    var f = Race.Feedback()
                    var t = 0.0
                    @discardableResult func step(_ confirm: Bool = false) -> Race.Action {
                        t += 0.04
                        var failed = r
                        var bad = f
                        bad.healthy = false
                        precondition(failed.tick(t,bad) == .stop)
                        precondition(failed.tick(t+0.04,f) == .wait)
                        let result = r.tick(t,f,confirm:confirm)
                        precondition(result != .stop)
                        return result
                    }
                    if !loaded {
                        precondition(step() == .walk(r.opening))
                        f.snappyWalking = true
                        precondition(step() == .wait && r.partnerSpeed > 0)
                        f.standing = false
                        f.walking = true
                        for i in 0..<Int(r.opening/0.04) {
                            let a = step()
                            if i > 5 { precondition(a == .steer(speed)) }
                        }
                        f.snappyWalking = false
                        precondition(step() == .release && r.partnerSpeed == 0)
                        f = Race.Feedback(returned:true)
                        precondition(step() == .offer)
                        f.returned = false
                        f.hand = "offering"
                        precondition(step(true) == .wait)
                        f.hand = "ready"
                        f.filming = false
                        for _ in 0..<300 { precondition(step() == .wait && r.partnerSpeed == 0) }
                        precondition(step(true) == .wait)
                        f.hand = "gripped"
                        precondition(step() == .wait)
                        precondition(step(true) == .lift)
                        f.hand = "carry"
                        f.settled = true
                        precondition(step() == .film)
                    }
                    f = Race.Feedback(settled:true,hand:"carry",filming:false)
                    for _ in 0..<20 { precondition(step() == .wait) }
                    f.filming = true
                    for _ in 0..<62 { step() }
                    var ticks = 0
                    while r.phase == .carry { if step() == .steer(0.55) { ticks += 1 } }
                    precondition((49...51).contains(ticks))
                    f.settled = false
                    precondition(step() == .wait)
                    f.settled = true
                    precondition(step() == .toss)
                    f.hand = "throwing"
                    step()
                    f = Race.Feedback(returned:true)
                    precondition(step() == .walk(r.duration))
                    f = Race.Feedback(snappyWalking:true)
                    var forward = 0.0, reverse = 0.0
                    for i in 0..<Int(r.duration/0.04) {
                        precondition(step() == .steer(1))
                        if i < 50 { precondition(r.partnerSpeed < 0) }
                        if (57...105).contains(i) { precondition(r.partnerSpeed == 0) }
                        f.walking = r.partnerSpeed != 0
                        f.standing = !f.walking
                        forward += max(0,r.partnerSpeed)*0.04
                        reverse += min(0,r.partnerSpeed)*0.04
                    }
                    // Command integrals only. The fitted walk covers 16 cm with a 0.216 m reverse request.
                    precondition(abs(reverse+0.102*2.12)<0.006)
                    precondition(abs(forward+1.64-0.16-Double(length)+0.4)<0.02)
                    f.snappyWalking = false
                    precondition(step() == .release)
                    f.returned = true
                    while r.phase == .finish {
                        f.walking = r.partnerSpeed != 0
                        f.standing = !f.walking
                        step()
                    }
                    precondition(r.phase == .done && r.partnerSpeed == 0)
                }
            }
        }
        print("PASS 20 runs including loaded starts, both course lengths, save gap, delayed camera, retreat and interruption at every tick")
    }
}
