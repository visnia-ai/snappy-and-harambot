import Foundation

extension FilmReplay {
    @MainActor static func testPerformances(_ hold: URL) throws {
        var heading = FilmHeading()
        precondition(heading.update([[0,0,0,0]]))
        let spin: [[Double]] = (0...10).map { [Double($0)*0.02,0,0,Double.pi/0.4] }
        precondition(heading.update(spin) && heading.update(spin))
        precondition(abs(heading.degrees-90) < 0.01)
        precondition(!heading.update([[0.5,0,0,0]]))
        let robot = Remote()
        try robot.replayHold(hold)
        var plan = FilmPlan()
        plan.choose(.stunts)
        precondition(StuntApproval(robot) == nil && FilmMotion(robot,plan:plan) == nil)
        precondition(PartyShot.prop.input(0.5) == Drive(fwd:0.55) && PartyShot.prop.input(5.7) == .neutral)
        precondition(PartyShot.solo.seconds == 6)
        print("PASS heading overlaps, gaps, unapproved motion, knife timing and solo duration")
        guard let path = ProcessInfo.processInfo.environment["FILM_PACKETS"] else { return }
        let folder = URL(fileURLWithPath:path)
        let urls = try FileManager.default.contentsOfDirectory(at:folder,includingPropertiesForKeys:nil)
            .filter { $0.pathExtension == "json" }.sorted { $0.path < $1.path }
        precondition(!urls.isEmpty)
        for file in urls {
            let shot: PartyShot = file.lastPathComponent.hasPrefix("show") ? .stunts : .solo
            let rows = try JSONSerialization.jsonObject(with: Data(contentsOf:file)) as! [[Any]]
            let faults = file.lastPathComponent == "show-spread-7.6-5-0.json" ?
                ["","lost","gyroInRoll","land","override","cancel","turn","camera"] : [""]
            for fault in faults {
                let r = Remote()
                try r.replayHold(hold)
                try r.replayFrame(rows[0][2] as! [String:Any],accept:nil)
                r.selected = shot.policy
                plan.choose(shot)
                plan.lead = 0
                if shot == .stunts { precondition(FilmMotion(r,plan:plan) == nil) }
                guard let run = FilmMotion(r,plan:plan,approval:StuntApproval(r)) else {
                    fatalError("Performance refused: " + (r.shotHint(plan) ?? "no reason"))
                }
                var actions: [Routine] = []
                var forward = false, turn = false
                for row in rows.dropFirst() {
                    let i = row[0] as! Int
                    let part = row[1] as! String
                    var frame = row[2] as! [String:Any]
                    if fault == "lost" && i > 50 { frame["film_gyro"] = [] }
                    if fault == "gyroInRoll" && part == "roll" && i > 420 { frame["film_gyro"] = [] }
                    if fault == "turn" && part == "turn" { frame["command_si"] = [0,0,-0.5] }
                    if fault == "land" && part == "roll" && frame["mode"] as? String == "hold" {
                        frame["note"] = "landing failed"
                    }
                    if fault == "override" && i > 70 { frame["roll_percent"] = 44 }
                    try r.replayFrame(frame,accept:r.pending == "policy" ? run.routine : nil)
                    if fault == "cancel" && i > 45 { run.cancel(r) }
                    run.advance(r,at:Double(i+10)*0.02,recording:fault != "camera" || i < 50)
                    if r.pending == "policy" { actions.append(run.routine) }
                    if r.drive.fwd > 0 { forward = true }
                    if r.drive.turn > 0 { turn = true }
                    if run.stage == .interrupted || run.stage == .done { break }
                }
                if fault.isEmpty {
                    precondition(run.stage == .done && actions == shot.routines,
                                 "\(file.lastPathComponent) \(actions) \(run.stage) \(run.issue ?? "") \(r.state?.note ?? "")")
                    precondition(shot != .stunts || (forward && turn && r.selected == .walk))
                } else {
                    precondition(run.stage == .interrupted && !actions.contains(.backflip))
                    if fault == "gyroInRoll" {
                        precondition(actions == [.walk,.roll] && r.pending.isEmpty && r.state?.mode == "hold")
                    }
                    if fault == "land" { precondition(actions == [.walk,.roll]) }
                    run.advance(r,at:40,recording:true)
                    precondition(run.stage == .interrupted)
                }
                precondition(r.drive == .neutral)
                print("PASS",file.lastPathComponent,fault.isEmpty ? "through Hold" : "interrupted "+fault)
            }
        }
    }
}
