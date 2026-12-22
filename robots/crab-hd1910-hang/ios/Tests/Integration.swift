import Foundation

@main struct Check {
    @MainActor static func main() async throws {
        let traceURL = URL(fileURLWithPath:CommandLine.arguments[3]).deletingLastPathComponent().appending(path:"trace.json")
        let remote = Remote(powerTraceURL:traceURL)
        try remote.shutdownKey!.pem.write(toFile:CommandLine.arguments[3],atomically:true,encoding:.utf8)
        print("key ready")
        fflush(stdout)
        _ = readLine()
        let port = Int(CommandLine.arguments[1])!
        precondition((1024...65535).contains(port))
        precondition(Remote.url("user@example.com") == nil)
        precondition(Remote.url("snappy.local")?.absoluteString == "ws://snappy.local:8080/ws")
        precondition(Drive.pad(x:0.03,y:0,speed:1) == .neutral)
        precondition(Drive.pad(x:1,y:0,speed:0.5).turn == -0.5)
        precondition(Drive.pad(x:0,y:-1,speed:0.5).fwd == 0.5)
        precondition(Drive.pad(x:0,y:-1,speed:1).fwd == 1)
        let diagonal = ArmInput.pad(x:3,y:-4)
        precondition(ArmInput.pad(x:0.14,y:-0.98).axes == [0,0.98,0,0])
        precondition(ArmInput.pad(x:0,y:1).axes == [0,-1,0,0])
        precondition(diagonal.fromView(facing:true).axes == [-0.6,0.8,0,0])
        precondition(diagonal.fromView(facing:false).axes == [0.6,0.8,0,0])
        precondition(ArmInput(reach:1,rotate:-1).fromView(facing:true).axes == [0,0,1,1])
        let legacyHand = Data(#"{"phase":"carry","actions":["present"],"owner":true,"offset":[0,0,0,0]}"#.utf8)
        let warnedHand = Data(#"{"phase":"carry","actions":["present"],"owner":true,"offset":[0,0,0,0],"grip_nearly_closed":true}"#.utf8)
        let legacy = try JSONDecoder().decode(HandState.self,from:legacyHand)
        let warned = try JSONDecoder().decode(HandState.self,from:warnedHand)
        precondition(legacy.grip_nearly_closed == nil && legacy.guide.contains("Extend"))
        precondition(warned.carrying && warned.actions.contains("present") &&
                     warned.guide == "The claw closed farther after Lift. Check the prop by sight.")
        let malformedDiagnostics = Data(#"{"rail_v":5.5,"lowering":true,"boot_id":12,"limb_voltage":{"LF":{}}}"#.utf8)
        let supply = try JSONDecoder().decode(SupplyStatus.self,from:malformedDiagnostics)
        precondition(supply.lowering == true && supply.rail_v == 5.5 && supply.boot_id == nil && supply.limb_voltage == nil)
        remote.configure("127.0.0.1:\(port)",connect:true)
        remote.activate(true)
        func wait(_ label:String,_ predicate:() -> Bool) async throws {
            for _ in 0..<120 {
                remote.tick()
                if predicate() { print("PASS",label); return }
                try await Task.sleep(nanoseconds:50_000_000)
            }
            print("FAIL",label,remote.status,remote.message,remote.state?.warning ?? "")
            exit(1)
        }
        try await wait("passive connection") { remote.canArm && !remote.owns }
        precondition(remote.state?.ids.count == 22)
        let sampleState = remote.state!
        var buffer = PowerTrace.Buffer()
        for i in 0..<400 { buffer.record(.init(sampleState, uptime:Double(i)/10)) }
        let wrapped = buffer.finish(.receiveError, now:40, lastFrame:39.9)!
        precondition(wrapped.samples.count == 301 && wrapped.samples.first?.uptimeS == 9.9 && wrapped.samples.last?.uptimeS == 39.9)
        buffer.record(.init(sampleState, uptime:42))
        precondition(buffer.finish(.receiveError, now:42.5, lastFrame:42) == nil)
        buffer.record(.init(sampleState, uptime:45))
        buffer.record(.init(sampleState, uptime:50))
        precondition(buffer.finish(.receiveError, now:50.1, lastFrame:50)?.samples.count == 2)

        let legacyURL = traceURL.deletingLastPathComponent().appending(path:"legacy.json")
        try Data(#"{"version":1,"reason":"telemetryTimeout"}"#.utf8).write(to:legacyURL)
        let archive = PowerTrace.Archive(legacyURL:legacyURL)
        precondition(archive.entries().map(\.url) == [legacyURL])
        var afterRestart = PowerTrace.Buffer(archived: !archive.entries().isEmpty)
        afterRestart.record(.init(sampleState, uptime:51))
        precondition(afterRestart.finish(.receiveError, now:51.6, lastFrame:51) == nil)
        let originalFile = try archive.save(wrapped).first!.url
        let originalReport = try Data(contentsOf:originalFile)
        try await Task.sleep(nanoseconds:5_000_000)
        let nextReport = try archive.save(wrapped)
        precondition(nextReport.count == 3 && nextReport.first?.url != originalFile)
        precondition(try! Data(contentsOf:originalFile) == originalReport)
        for _ in 0..<8 { _ = try archive.save(wrapped) }
        let kept = archive.entries()
        precondition(kept.count == 8 && Set(kept.map(\.url)).count == 8)
        precondition(!FileManager.default.fileExists(atPath:legacyURL.path))
        precondition(kept.allSatisfy {
            ((try? JSONSerialization.jsonObject(with: Data(contentsOf:$0.url))) as? [String:Any])?["version"] as? Int == 1
        })
        remote.arm()
        try await wait("fake torque verified") { remote.canRun }
        remote.shutdown(connection:remote.connectionID)
        precondition(remote.shutdownHint != nil && remote.pending.isEmpty)
        remote.steer(Drive(fwd:1))
        precondition(remote.drive == .neutral)
        remote.stop()
        try await wait("stop confirmed") { remote.canArm && !remote.uncertain }
        remote.arm()
        try await wait("second enable") { remote.canRun }
        remote.activate(false)
        precondition(!remote.owns && remote.uncertain)
        try await Task.sleep(nanoseconds:600_000_000)
        remote.activate(true)
        try await wait("background sent Hold and reconnected passively") {
            remote.state?.mode == "hold" && remote.state?.note == "hold button" && !remote.owns
        }
        precondition(remote.powerTraceFile == nil)
        precondition(remote.canHold && remote.canLower && !remote.canRun && !remote.canArm)
        precondition(remote.canReclaim)
        remote.reclaimHold()
        precondition(!remote.owns && remote.pending == "hold")
        try await wait("reclaim after acknowledged Hold and fresh telemetry") { remote.canRun && remote.owns }
        remote.lower()
        try await wait("Pi confirms lowering") { remote.state?.lowering == true }
        precondition(!remote.canArm && !remote.canLower && !remote.canHold && remote.canStop)
        remote.activate(false)
        try await Task.sleep(nanoseconds:500_000_000)
        remote.activate(true)
        try await wait("reconnect leaves the ramp intact") { remote.state?.lowering == true && !remote.owns }
        try await wait("only confirmed release permits arming") { remote.canArm && !remote.uncertain }
        remote.activate(false)
        let script = Int(CommandLine.arguments[2])!
        precondition((1024...65535).contains(script))
        remote.configure("127.0.0.1:\(script)",connect:true)
        remote.activate(true)
        try await wait("stale IMU blocks arming") { remote.online && !remote.canArm }
        remote.arm()
        precondition(!remote.owns)
        try await wait("low supply is visible without blocking arming") {
            remote.state?.note == "low at rest" && remote.canArm && remote.state?.voltageNotice != nil
        }
        try await wait("fresh servo voltage takes precedence over the old minimum") {
            remote.state?.note == "fresh supply" && remote.state?.minimumServoVoltage == 7.1 &&
                remote.state?.voltageNotice == nil
        }
        try await wait("an empty fresh sample does not display the old voltage") {
            remote.state?.note == "no fresh supply" && remote.state?.minimumServoVoltage == nil
        }
        let current: [Routine] = [.walk,.raisedWalk,.carryStride,.smoothSwing,.wideDance,.salute,
                                  .recover,.roll,.backflip,.gentle,.bob,.scuttle,.bow,.combined,.rave]
        try await wait("only current routines from a Pi with archived trials") {
            remote.state?.note == "" && remote.canArm && remote.state?.routines == current
        }
        let oldPi = [Routine.grasp.id, Routine.walk.id, Routine.smoothSwing.id, Routine.wideDance.id,
                     Routine.grasp.id, "crab-dance-late2-rock-trial","arms-up-swing-late2-stance-trial",
                     "crab-dance-late2-stance-trial", "crab-hang3-crab-dance-late2-7v4-s0",
                     "crab-hang3-arms-up-swing-late2-7v4-s0"]
        precondition(Routine.available(in: oldPi) == [.walk,.grasp,.smoothSwing,.wideDance])
        precondition(Routine.available(in: oldPi + [Routine.carryStride.id]) == [.walk,.carryStride,.smoothSwing,.wideDance])
        precondition(Routine.available(in: ["crab-dance-late2-rock-trial","unknown"]).isEmpty)
        remote.arm()
        try await wait("sustained low supply preserves control from Hold") {
            remote.state?.mode == "hold" && remote.canRun && remote.canLower && remote.state?.power?.low_s == 5
        }
        try await wait("hold ready") { remote.canRun && remote.state?.power?.low_s == 0 }
        var plan = FilmPlan(mode:.plate)
        precondition(plan.duration(for:.rave) == 5 && FilmMotion(remote, plan:plan) == nil)
        plan = FilmPlan(mode:.timed, lead:1, action:2, tail:1)
        precondition(plan.duration(for:nil) == 4 && plan.cue(at:1,for:.wideDance).contains("Action"))
        precondition(FilmPlan().duration(for:.rave) == nil)
        precondition(plan.duration(for:.rave) == 63.44)
        precondition(plan.cue(at:62.43,for:.rave) == "Action · 1 s")
        precondition(plan.cue(at:62.44,for:.rave) == "Hold the shot")
        remote.selected = .wideDance
        guard let aborted = FilmMotion(remote, plan:plan),
              let late = FilmMotion(remote, plan:plan),
              let cue = FilmMotion(remote, plan:plan) else { fatalError(remote.filmHint ?? "No cue") }
        aborted.advance(remote, at:0, recording:false)
        late.advance(remote, at:1.2, recording:true)
        precondition(aborted.stage == .interrupted && late.stage == .interrupted && remote.pending.isEmpty)
        for i in 0..<10 { cue.advance(remote, at:Double(i)/10, recording:true) }
        precondition(cue.stage == .lead && remote.pending.isEmpty)
        cue.advance(remote, at:1, recording:true)
        try await wait("recording lead sends one closed-loop policy") { remote.state?.mode == "blend" }
        cue.advance(remote, at:1.2, recording:true)
        precondition(cue.stage == .starting)
        try await wait("Pi confirms the requested policy") { remote.state?.policy == Routine.wideDance.id && remote.state?.mode == "policy" }
        for i in 13..<33 { cue.advance(remote, at:Double(i)/10, recording:true) }
        precondition(cue.stage == .running)
        cue.advance(remote, at:3.4, recording:true)
        try await wait("timed cue returns to Hold") { remote.canRun }
        cue.advance(remote, at:3.5, recording:true)
        precondition(cue.stage == .done)
        let manual = FilmMotion(remote, plan:FilmPlan())!
        manual.advance(remote, at:0, recording:true)
        try await wait("manual cue during recording") { remote.state?.mode == "blend" }
        manual.advance(remote, at:0.1, recording:false)
        try await wait("camera interruption holds during transition") { remote.canRun }
        precondition(manual.stage == .interrupted)
        try await wait("Pi offers a timed return") { remote.state?.timed_return == true }
        let returning = FilmMotion(remote, plan:plan)!
        for i in 0...10 { returning.advance(remote, at:Double(i)/10, recording:true) }
        try await wait("timed policy starts") { remote.state?.mode == "policy" && remote.ready }
        returning.advance(remote, at:1.1, recording:true)
        try await wait("Pi returns to the starting stand") { remote.state?.note == "returning down" }
        returning.advance(remote, at:1.2, recording:true)
        precondition(returning.stage == .holding && remote.pending.isEmpty)
        try await wait("neutral reached before tail") { remote.canRun }
        returning.advance(remote, at:1.3, recording:true)
        precondition(returning.stage == .done)
        remote.selected = .raisedWalk
        remote.run()
        try await wait("steering locked while claws rise") { remote.state?.note == "raising" && !remote.steering }
        precondition(remote.state?.liveLimit == "60%" && remote.runPercent(.raisedWalk) == 100)
        precondition(remote.runPercent(.walk) == 60 && remote.runPercent(.grasp) == 60)
        precondition(remote.runPercent(.carryStride) == 100 && remote.runPercent(.rave) == 51)
        try await wait("claws-up walk enables steering") { remote.steering && remote.state?.policy == Routine.raisedWalk.id }
        precondition(remote.state?.liveLimit == "100%")
        precondition(remote.state?.driveCaption == "Walk drive cap 100%")
        remote.steer(Drive(side:0.25))
        try await wait("claws-up sidestep received") { remote.state?.note == "raised sidestep" }
        remote.hold()
        try await wait("raised Hold cancels steering") { remote.canRun && !remote.steering && remote.drive == .neutral }
        precondition(remote.state?.liveLimit == "30%")
        precondition(remote.state?.driveCaption == "Hold drive cap 30%" && remote.state?.walkTarget == nil)
        for r in Routine.allCases where !r.script { precondition(remote.runPercent(r) == 100) }
        remote.selected = .roll
        precondition(remote.canConfirmRun && remote.filmHint == nil)
        remote.run()
        remote.run(.roll,duration:1,confirmed:.roll)
        precondition(remote.pending.isEmpty)
        remote.runSelected()
        try await wait("one confirmed roll without timer") { remote.canRun && remote.state?.note == "single roll finished" }
        remote.selected = .backflip
        remote.run()
        remote.run(.backflip,confirmed:.roll)
        remote.run(.backflip,duration:1,confirmed:.backflip)
        precondition(remote.pending.isEmpty && remote.filmHint == nil)
        remote.runSelected()
        try await wait("backflip needs its own confirmation") { remote.canRun && remote.state?.note == "single backflip finished" }
        // The camera-only timer must never truncate a flip or send a timed policy.
        var short = FilmPlan(mode:.timed, lead:1, action:1, tail:1)
        precondition(short.duration(for:.roll) == 14 && short.duration(for:.backflip) == 14)
        short.flipVideoSeconds = 1
        let changed = FilmMotion(remote,plan:short)!
        remote.selected = .roll
        changed.advance(remote,at:0.1,recording:true)
        precondition(changed.stage == .interrupted && remote.pending.isEmpty)
        for (r, success) in [(Routine.roll,true), (.backflip,true), (.roll,false)] {
            remote.selected = r
            let take = FilmMotion(remote,plan:short)!
            for i in 0...10 { take.advance(remote,at:Double(i)/10,recording:true) }
            try await wait("film confirms one \(r.title)") { remote.state?.mode == "policy" && remote.ready }
            for i in 11...75 { take.advance(remote,at:Double(i)/10,recording:true) }
            precondition(take.stage == .running && remote.pending.isEmpty && take.cue(at:7.5).contains("one attempt"))
            try await wait("film observes landing") { remote.state?.note == "recovering landing" }
            take.advance(remote,at:7.6,recording:true)
            precondition(take.stage == .holding && remote.pending.isEmpty)
            try await wait("film waits through landing") { remote.canRun }
            take.advance(remote,at:7.7,recording:true)
            precondition(remote.state?.note == (success ? "done, returned down" : "landing feedback lost"))
            precondition(take.stage == (success ? .done : .interrupted) && remote.pending.isEmpty)
        }
        remote.selected = .recover
        precondition(!remote.canConfirmRun && remote.filmHint != nil)
        remote.runSelected()
        precondition(remote.pending.isEmpty)
        try await wait("recovery requires still shell Hold") { remote.canConfirmRun && remote.state?.note == "on shell" }
        remote.run()
        remote.run(.recover,confirmed:.backflip)
        remote.run(.recover,duration:1,confirmed:.recover)
        precondition(remote.pending.isEmpty && remote.filmHint != nil)
        remote.runSelected()
        try await wait("one confirmed recovery without a timer") { remote.canRun && remote.state?.note == "recovery finished" }
        remote.selected = .rave
        remote.run()
        precondition(remote.pending.isEmpty && remote.canConfirmRun)
        let show = FilmMotion(remote,plan:plan)!
        for i in 0...10 { show.advance(remote,at:Double(i)/10,recording:true) }
        try await wait("film starts full script without a timer") { remote.state?.note == "music" && remote.ready }
        show.advance(remote,at:1.1,recording:true)
        for i in 12...625 { show.advance(remote,at:Double(i)/10,recording:true) }
        precondition(show.stage == .running)
        try await wait("full take includes return") { remote.state?.note == "returning down" }
        show.advance(remote,at:62.6,recording:true)
        try await wait("full take ends in Hold") { remote.canRun }
        show.advance(remote,at:62.7,recording:true)
        precondition(show.stage == .done)
        remote.selected = .grasp
        precondition(remote.filmHint != nil)
        remote.run(.grasp,duration:5)
        remote.selected = .carryStride
        remote.run(.carryStride,duration:5)
        precondition(remote.pending.isEmpty)
        remote.run()
        try await wait("claw waits for explicit grip") { remote.state?.handover?.phase == "ready" && remote.ready }
        remote.handover("lift")
        remote.aim(ArmInput(reach:1))
        precondition(!remote.steering && remote.armInput == .still && remote.pending.isEmpty)
        remote.handover("grip")
        try await wait("lift is separate") { remote.state?.handover?.phase == "gripped" && remote.ready }
        remote.handover("lift")
        try await wait("walk and aim enabled") { remote.carrying }
        remote.aim(.pad(x:0,y:-1))
        try await wait("vertical sends up without reach") { remote.state?.note == "up" }
        remote.aim(.pad(x:0,y:1))
        try await wait("straight down reverses without reach") { remote.state?.note == "down" }
        remote.aim(.still)
        remote.steer(Drive(fwd:0.4))
        remote.aim(.pad(x:3,y:-4))
        try await wait("both sticks on wire") { remote.state?.note == "dual" }
        remote.aim(.still)
        try await wait("arm release preserves walking") { remote.state?.note == "arm stopped" }
        remote.release()
        precondition(PartyShot.allCases.count == 14)
        precondition(PartyShot.allCases.filter(\.loaded) == [.prop,.entrance,.cake])
        precondition(PartyShot.route.input(2) == Drive(side:-0.5))
        precondition(PartyShot.route.input(3.5) == .neutral)
        precondition(PartyShot.route.input(4) == Drive(fwd:0.5))
        precondition(PartyShot.route.input(6.25) == .neutral)
        for scenario in ["cancel","paused","owner","stale","propCancel","prop","done"] {
            try await wait("stationary Carry before \(scenario)") {
                remote.carryStill && remote.state?.note == "cake "+scenario
            }
            var shot = FilmPlan()
            shot.choose(scenario.hasPrefix("prop") ? .prop : scenario == "done" ? .cake : .entrance)
            shot.lead = 1
            guard let motion = FilmMotion(remote,plan:shot) else { fatalError("loaded cue unavailable") }
            for i in 0...85 {
                remote.tick()
                let t = Double(i)/10
                motion.advance(remote,at:t,recording:true)
                if (scenario == "cancel" || scenario == "propCancel") && i == 19 { motion.cancel(remote) }
                if motion.stage == .interrupted || motion.stage == .done { break }
                try await Task.sleep(nanoseconds:50_000_000)
            }
            precondition(motion.stage == (["done","prop"].contains(scenario) ? .done : .interrupted), scenario)
            precondition(remote.drive == .neutral && remote.pending.isEmpty && remote.owns)
            motion.advance(remote,at:7,recording:true)
            precondition(remote.drive == .neutral && remote.armInput == .still)
        }
        try await wait("confirmed zero after automated carry") {
            remote.carryStill && remote.state?.note == "zero done"
        }
        remote.handover("present")
        try await wait("support before opening") { remote.state?.handover?.phase == "presented" && remote.ready }
        remote.handover("open")
        try await wait("remove before returning") { remote.state?.handover?.phase == "open" && remote.ready }
        remote.handover("finish")
        try await wait("handover returns to hold") { remote.canRun && remote.state?.handover == nil }
        remote.run(.carryStride)
        try await wait("stationary owner can request floor delivery") {
            remote.carrying && remote.state?.handover?.actions.contains("drop") == true && remote.ready
        }
        remote.handover("drop")
        try await wait("released item waits for explicit retraction") {
            remote.state?.handover?.phase == "dropped" && remote.ready
        }
        remote.handover("clear")
        try await wait("empty claw clear of delivery") { remote.state?.handover?.phase == "open" && remote.ready }
        remote.handover("finish")
        try await wait("delivery returns to hold") { remote.canRun && remote.state?.handover == nil }
        remote.run(.carryStride)
        try await wait("new controller offers automatic return") {
            remote.carrying && remote.state?.handover?.actions.contains("drop_return") == true && remote.ready
        }
        remote.handover("drop_return")
        try await wait("one confirmed drop returns to stand") {
            remote.canRun && remote.state?.handover == nil && remote.state?.note == "auto complete"
        }
        remote.selected = .walk
        remote.run()
        try await wait("walk active") { remote.steering }
        remote.steer(.pad(x:0,y:-1,speed:remote.speed))
        try await wait("servo voltage dip and bit zero preserve steering and film") {
            remote.state?.voltageNotice != nil && remote.drive.fwd == 0.5 &&
                remote.steering && remote.state?.filmFault == false
        }
        try await wait("IMU recovery keeps the controller, steering and film") {
            remote.state?.imuWaiting == true && remote.owns && remote.steering &&
                remote.drive.fwd == 0.5 && remote.state?.filmFault == false
        }
        try await wait("malformed IMU and a simultaneous position retry preserve steering") {
            remote.state?.note == "IMU and position retry" && remote.state?.imuWaiting == true &&
                remote.state?.retryingPosition == true && remote.owns && remote.steering &&
                remote.drive.fwd == 0.5 && remote.state?.filmFault == false
        }
        remote.release()
        try await wait("releasing during IMU pause stays neutral after recovery") {
            remote.state?.note == "neutral after IMU recovery" && remote.owns && remote.steering &&
                remote.drive == .neutral && remote.state?.imuWaiting == false
        }
        remote.steer(.pad(x:0,y:-1,speed:remote.speed))
        try await wait("Pi retry window preserves drive and ownership") {
            remote.state?.retryingPosition == true && remote.owns && remote.steering &&
                remote.drive.fwd == 0.5 && remote.state?.filmFault == false
        }
        try await wait("drive remains nonzero until release") {
            remote.state?.note == "still steering" && remote.drive.fwd == 0.5 && remote.owns
        }
        remote.release()
        try await wait("neutral sent and fault blocks run") { remote.state?.fault == "feedback lost" && !remote.canRun }
        try await wait("non-voltage status bit still blocks steering") {
            remote.state?.note == "fault bit" && !remote.steering && remote.state?.warning != nil
        }
        try await wait("walking before brief telemetry stall") { remote.steering && remote.state?.note == "brief telemetry stall" }
        let heldConnection = remote.connectionID
        let initialFilmInterruptions = remote.filmInterruptions
        remote.steer(.pad(x:0,y:-1,speed:remote.speed))
        try await wait("brief telemetry stall requests Hold and clears stick") {
            remote.pending == "hold" && remote.owns && remote.drive == .neutral && !remote.canRun
        }
        try await wait("fresh Hold on the same connection preserves ownership") {
            remote.canRun && remote.connectionID == heldConnection && remote.drive == .neutral &&
                remote.armInput == .still && remote.message == "Hold confirmed after telemetry stalled."
        }
        precondition(remote.filmInterruptions > initialFilmInterruptions)
        remote.run()
        try await wait("explicit Run starts a new walk") { remote.steering }
        remote.steer(.pad(x:0,y:-1,speed:remote.speed))
        try await wait("watchdog scheduling gap fixture is ready") { remote.state?.note == "watchdog scheduling gap" }
        try await Task.sleep(nanoseconds:850_000_000)
        precondition(remote.canRun && remote.connectionID == heldConnection && remote.drive == .neutral,
                     "A late advancing packet must clear the old stick before restoring Hold")
        print("PASS late advancing frame clears steering without a timer tick")
        remote.run()
        try await wait("walking before telemetry freezes") { remote.steering }
        try await wait("frozen frames drop ownership") { !remote.owns && remote.uncertain && remote.state == nil }
        try await wait("telemetry freeze saved on the phone") { remote.powerTraceFile != nil }
        let savedTrace = remote.powerTraceFile!
        let traceData = try Data(contentsOf:savedTrace)
        let trace = try JSONSerialization.jsonObject(with:traceData) as! [String:Any]
        let traceSamples = trace["samples"] as! [[String:Any]]
        precondition(trace["reason"] as? String == "telemetryTimeout" && trace["lastAdvancingFrameAgeS"] as! Double >= 1.4,
                     "Unexpected freeze report \(String(describing: trace["reason"])) at \(String(describing: trace["lastAdvancingFrameAgeS"])) s")
        precondition(Set(traceSamples.compactMap { $0["frame"] as? Int }).count == traceSamples.count)
        precondition(traceSamples.contains { $0["railMedianV"] as? Double == 5.5 && $0["piUndervoltage"] as? Bool == true })
        let last = traceSamples.last!
        let limb = (last["limbs"] as? [String:[String:Any]])?["LF"]
        precondition(last["bootID"] as? String == "fixture-boot" && limb?["min_v"] as? Double == 5.2)
        precondition(limb?["age_s"] as? Double == 0.17 && limb?["complete"] as? Bool == false)
        precondition(!String(decoding:traceData,as:UTF8.self).contains("fixture-secret"))
        try await wait("restart with torque left on permits Lower only, plus emergency Stop") {
            remote.state?.leftOn == [10,11] && remote.canLower && remote.canStop &&
                !remote.canArm && !remote.canRun && !remote.canHold
        }
        remote.lower()
        try await wait("restart recovery waits for torque off") { remote.canArm && !remote.uncertain }
        precondition(remote.shutdownHint != nil)
        let oldConnection = remote.connectionID
        remote.configure("127.0.0.1:\(port)",connect:true)
        try await wait("paired runtime with confirmed torque off") { remote.shutdownHint == nil }
        remote.shutdown(connection:oldConnection)
        precondition(remote.pending.isEmpty)
        remote.shutdown(connection:remote.connectionID)
        try await wait("signed shutdown accepted once and disconnected") {
            !remote.searching && !remote.canArm && remote.shutdownNotice.hasPrefix("Pi accepted")
        }
        remote.activate(false)
        precondition(try! Data(contentsOf:savedTrace) == traceData)
        precondition(Remote(powerTraceURL:traceURL).powerTraceFile == savedTrace)

        let clawPort = Int(CommandLine.arguments[4])!
        remote.configure("127.0.0.1:\(clawPort)",connect:true)
        remote.activate(true)
        try await wait("passive Carry reconnect exposes Hold") {
            remote.ready && !remote.owns && remote.state?.handover?.phase == "held" &&
                remote.state?.handover?.actions.isEmpty == true
        }
        remote.handover("release_held")
        precondition(remote.pending.isEmpty && !remote.canRun && !remote.canArm)
        try await wait("held claw handback is available through a voltage dip") {
            remote.ready && remote.state?.voltageNotice != nil &&
                remote.state?.handover?.actions.contains("release_held") == true
        }
        remote.handover("release_held")
        try await wait("held claw opens without resuming or claiming Carry") {
            remote.pending.isEmpty && remote.state?.note == "held right claw open" &&
                remote.state?.mode == "hold" && remote.state?.handover == nil &&
                !remote.owns && !remote.steering && remote.drive == .neutral
        }
        remote.activate(false)
    }
}
