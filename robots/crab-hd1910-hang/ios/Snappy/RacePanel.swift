import SwiftUI

struct RacePanel: View {
    @ObservedObject var robot: Remote
    let take: FilmTake
    let guide: RaceFraming
    let library: () -> Void
    let setup: () -> Void
    let back: () -> Void
    @State private var speed = 40.0
    @State private var status = ""
    @State private var running = false
    @State private var confirming = false
    @State private var confirmed = false
    @State private var jawRequest: String?
    @State private var job: Task<Void,Never>?
    @Environment(\.scenePhase) private var scene

    private var now: Double { ProcessInfo.processInfo.systemUptime }
    private var splitReveal: Bool { guide.cut == .reveal && !robot.carryStill }
    private var refusal: String? {
        if let message = take.cameraRefusal { return message }
        if RaceFraming.all[String(guide.shot)]?.isEmpty != false { return "Camera guide unavailable" }
        guard robot.state?.race_throw == true else { return "Connect Snappy with the race runtime" }
        guard robot.state?.timed_return == true, robot.state?.routines.contains(.walk) == true,
              robot.state?.routines.contains(.carryStride) == true else { return "Install Walk and Carry" }
        if guide.second || (guide.cut.loaded && !splitReveal) {
            guard robot.carryStill, robot.state?.handover?.actions.contains("drop_return") == true,
                  robot.state?.handover?.grip_nearly_closed != true else { return "Use the existing loaded Carry · centred, sticks released" }
        } else if !robot.canRun || robot.state?.neutral_pose != "down" { return "Start in claws-down Hold" }
        guard take.dj.raceStand else { return "Set up Harambot in Stand" }
        return nil
    }
    private var selection: some View {
        Menu {
            ForEach(20...23,id:\.self) { i in
                Button((i < 22 ? "1 · Start + offer" : "2 · Throw + finish") + (i.isMultiple(of:2) ? " · Track" : " · High")) {
                    guide.select(i); status = ""
                }
            }
            Menu("22 individual takes") {
                ForEach(RaceReference.labels.indices,id:\.self) { i in
                    Button(String(format:"%02d  ",i+1) + RaceReference.labels[i]) {
                        guide.select(100+i); status = ""
                    }
                }
            }
        } label: { Label(guide.label,systemImage:"chevron.down").font(.headline) }
    }
    var body: some View {
        VStack(spacing:8) {
            HStack {
                if !running && !take.busy {
                    Button("Back",action:back)
                    Spacer()
                    selection
                    Spacer()
                    Button("Takes",action:library)
                } else { Text(guide.label).bold(); Spacer(); Text(take.live ? "● REC" : "Camera idle").foregroundStyle(Color.coral) }
            }
            HStack {
                Text(guide.tip).font(.footnote).frame(maxWidth:.infinity,alignment:.leading)
                if !running && !take.busy {
                    Button(guide.started == nil ? "Preview" : "Reset") {
                        guide.hidden = false
                        if guide.started != nil { guide.reset() } else { guide.begin(); guide.live = false }
                    }
                }
                Button { guide.hidden.toggle() } label: { Image(systemName:guide.hidden ? "eye.slash" : "eye") }
            }
            if !running && !take.busy && !guide.insert {
                HStack {
                    Button("Harambot",action:setup).foregroundStyle(Color.cyan)
                    Spacer()
                    Button(guide.metres == 2 ? "2 m · Kit" : "3 m") { guide.metres = 5-guide.metres }
                    if !guide.second {
                        Stepper("\(Int(speed))%",value:$speed,in:30...50,step:5).fixedSize()
                            .onChange(of:speed) { guide.opening = Race(speed:speed/100).opening }
                    }
                }
            }
            Text("Snappy · " + (robot.online ? (robot.owns ? "control" : "monitor") : "offline") +
                 "    Harambot · " + (take.dj.raceStand ? "Stand" : take.dj.raceWalk ? "Walk" : take.dj.status))
                .font(.caption).lineLimit(2)
            if !running && (take.busy || guide.insert) {
                HStack {
                    Button("Harambot connection",action:setup).foregroundStyle(Color.cyan)
                    if !take.busy && [.launch,.lead,.approach].contains(guide.cut) {
                        Stepper("\(Int(speed))%",value:$speed,in:30...50,step:5).fixedSize()
                    }
                }
            }
            if !running {
                if guide.insert { Text(guide.cut.setup).font(.footnote.bold()) }
                if !status.isEmpty { Text(status).font(.footnote) }
                if take.busy {
                    Button("End take") { take.stop(); guide.reset() }.buttonStyle(.bordered)
                } else {
                    if !guide.insert && refusal == nil {
                        Text("60 cm apart · soft prop · keep landing clear").font(.caption)
                    }
                    if let refusal { Text(refusal).font(.footnote).foregroundStyle(.orange) }
                    HStack {
                        if guide.insert {
                            Button("Video only") { guide.reset(); take.record() }
                                .buttonStyle(.bordered).disabled(!take.canRecord)
                        }
                        if guide.cut != .still {
                            Button(splitReveal ? "Record 12A + 12B" : guide.insert ? (guide.cut == .toss ? "Record + throw" : "Record + run shot") :
                                    guide.second ? "Record + run loaded pair" : "Record + start both") {
                                start()
                            }.buttonStyle(.borderedProminent).disabled(refusal != nil)
                        }
                    }
                }
            } else {
                Text(status).font(.subheadline.bold())
                if confirming {
                    let hand = robot.state?.handover
                    HStack {
                        Button("Open claw") { jawRequest = "open" }
                            .disabled(hand?.actions.contains("open") != true || jawRequest != nil)
                        Button("Close claw") { jawRequest = "grip" }
                            .disabled(hand?.actions.contains("grip") != true || jawRequest != nil)
                    }.buttonStyle(.bordered)
                    Button(guide.cut == .reveal ? "Record 12B" : "Record take 2 + throw") {
                        confirmed = true; confirming = false
                    }.buttonStyle(.borderedProminent)
                        .disabled(hand?.phase != "gripped" || hand?.actions.contains("lift") != true || jawRequest != nil)
                }
                Button("End race · Hold both") { end() }.buttonStyle(.bordered)
            }
            HStack {
                Button("Snappy off") { end(); robot.stop() }.disabled(!robot.canStop)
                Spacer()
                Button("Harambot off") { end(); take.stopHarambot() }.disabled(!take.dj.canStop)
            }.foregroundStyle(Color.coral).frame(minHeight:38)
        }
        .onChange(of:take.live) {
            if take.live { guide.begin() } else { guide.reset() }
        }
        .onDisappear { end(); guide.reset() }
        .onChange(of:scene) { if scene != .active { end() } }
    }

    private func end(_ reason: String = "Stopped · check both robots", success: Bool = false) {
        guard running else { return }
        guide.revealA = false
        jawRequest = nil
        guide.loading = false
        guide.locked = false
        running = false
        confirming = false
        job?.cancel()
        take.dj.raceDrive(0)
        robot.release()
        if !success && robot.owns { robot.hold() }
        take.stop()
        guide.reset()
        status = reason
        FilmDiagnostics.record("race " + reason)
    }

    private func start() {
        guard !running, refusal == nil, !take.busy else { return }
        let connection = robot.connectionID
        let start = now
        let cut = guide.cut
        let loaded = guide.second || (cut.loaded && !splitReveal)
        let count = take.savedCount
        let session = take.dj.session
        guide.revealA = cut == .reveal && !loaded
        guide.locked = true
        running = true
        confirmed = false
        status = "Starting camera"
        guide.reset()
        guide.enlarged = false
        take.record()
        job = Task { @MainActor in
            var race = Race(speed:speed/100, metres:guide.metres, loaded:loaded, cut:cut)
            var origin: Double?
            var split = false
            var secondStarted = loaded
            var sawSecond = false
            var previous = race.phase
            var stableStand = session
            var offerStart = 0.0
            var openSince: Double?
            while !Task.isCancelled {
                guard scene == .active, robot.active, robot.owns, !robot.uncertain,
                      connection == robot.connectionID, robot.djFrameAge < 0.32,
                      let s = robot.state, s.controllable, !s.filmFault, !s.imuWaiting, s.missing.isEmpty,
                      s.handover?.owner != false else { end("Snappy feedback interrupted · check Hold"); return }
                guard take.dj.connected && (take.dj.raceStand || take.dj.raceWalk ||
                    (take.dj.current && take.dj.stage == "checking" && [.offer,.finish,.sprint].contains(race.phase)))
                else { end("Harambot interrupted · check Stand before retrying"); return }
                if take.dj.raceWalk { stableStand = nil }
                if take.dj.raceStand {
                    if let id = stableStand, id != take.dj.session { end("Harambot Stand changed"); return }
                    stableStand = take.dj.session
                }
                guard take.issue == nil else { end("Camera interrupted · check Takes"); return }
                if origin == nil {
                    if take.live { origin = now }
                    else if !take.busy || now-start > 5 { end("Camera failed to start"); return }
                }
                if let origin {
                    let elapsed = now-origin
                    if secondStarted && take.live { sawSecond = true }
                    if (!split && !secondStarted || sawSecond) && !take.live {
                        end("Recording stopped · check Takes"); return
                    }
                    if (!loaded || cut != .master) && elapsed < 2.4 {
                        guard take.dj.raceStand && (loaded ? robot.carryStill : robot.canRun) else { end(); return }
                        status = "Starting in " + String(Int(ceil(2.4-elapsed)))
                        try? await Task.sleep(for:.milliseconds(40))
                        continue
                    }
                    let h = s.handover
                    let down = robot.canRun && s.neutral_pose == "down"
                    let f = Race.Feedback(
                        healthy: (race.phase != .start || (loaded ? robot.carryStill : down)) && (s.mode != "hold" ||
                            [.start,.slow,.offer,.ready,.down,.sprint,.finish].contains(race.phase)),
                        standing: take.dj.raceStand, walking: take.dj.raceWalk ||
                            ([.offer,.finish,.sprint].contains(race.phase) && take.dj.current && take.dj.stage == "checking"),
                        returned: down && s.note == "done, returned down",
                        snappyWalking: robot.steering && s.policy == Routine.walk.id,
                        settled: robot.carryStill && h?.actions.contains("drop_return") == true,
                        gripWarning: h?.grip_nearly_closed == true, hand:h?.phase, filming:take.live)
                    if h?.phase != "ready" { openSince = nil }
                    if (cut == .master || cut == .reveal) && race.phase == .ready && h?.phase == "ready" && !split {
                        if openSince == nil { openSince = elapsed }
                        if cut == .master || elapsed - (openSince ?? elapsed) >= 1.2 {
                        split = true
                        guide.loading = cut == .reveal
                        take.stop()
                        if cut == .master { guide.select(guide.shot+2) }
                        }
                    }
                    if split && !secondStarted && !take.busy && take.savedCount <= count {
                        end("Take 1 not confirmed · check Takes"); return
                    }
                    let clear = split && !secondStarted && !take.busy && robot.ready && f.standing && h?.owner == true
                    if let command = jawRequest {
                        jawRequest = nil
                        if clear && race.phase == .ready && h?.actions.contains(command) == true {
                            robot.handover(command)
                        }
                    }
                    let action = race.tick(elapsed - (loaded && cut == .master ? 0 : 2.4),f,confirm:confirmed && clear && h?.actions.contains("lift") == true)
                    confirmed = false
                    take.dj.raceDrive(race.partnerSpeed,look:race.look)
                    confirming = race.phase == .ready && clear
                    if previous != race.phase {
                        if race.phase == .ready { offerStart = elapsed }
                        FilmDiagnostics.record("race " + race.phase.rawValue)
                        previous = race.phase
                    }
                    status = race.phase == .ready && !confirming ? (split ? "Saving take 1" : "Offering claw") : race.phase.rawValue
                    if cut != .master {
                        if race.phase == .ready { status = split ? "Saving 12A · keep camera fixed" : "Empty claw · keep hands clear" }
                        if race.phase == .slow && cut == .retreat { status = "Harambot stepping back" }
                        if race.phase == .start { status = "Harambot reaction" }
                    }
                    if confirming {
                        let cue = h?.phase == "gripped" ? "Check grip" : h?.phase == "ready" ? "Place prop · clear hands" : "Wait · keep clear"
                        status = "Camera off · " + cue + " · " + String(max(0,Int(ceil(45 - (elapsed-offerStart))))) + " s"
                    }
                    switch action {
                    case .withdraw: robot.handover("finish")
                    case .film:
                        guard take.canRecord else { end("Second take unavailable"); return }
                        guide.revealA = false
                        guide.loading = false
                        secondStarted = true
                        take.record()
                    case .walk(let seconds): robot.selected = .walk; robot.run(.walk,duration:seconds)
                    case .steer(let v): robot.steer(Drive(fwd:v,side:v == 1 ? race.sprintSide : 0,turn:v == 1 ? -0.035 : 0))
                    case .offer: robot.selected = .carryStride; robot.run(.carryStride)
                    case .lift: robot.handover("lift")
                    case .release: robot.release()
                    case .toss: robot.raceThrow()
                    case .stop: end("Sequence interrupted · verify both robots"); return
                    case .finish: end("Finished · check Takes",success:true); return
                    case .wait: break
                    }
                }
                try? await Task.sleep(for:.milliseconds(40))
            }
        }
    }
}
