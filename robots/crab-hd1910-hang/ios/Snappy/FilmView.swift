import SwiftUI
import AVFoundation

struct FilmView: View {
    @ObservedObject var robot: Remote
    @State private var take = FilmTake()
    @State private var framingRace = RaceFraming()
    @State private var raceMode = false
    @State private var djSheet = false
    @State private var timing = false
    @AppStorage("SnappyFilmFraming") private var framing = V7Framing()
    @State private var showTakes = false
    @State private var choosingShot = false
    var stairs = false
    let dismiss: () -> Void
    @Environment(\.scenePhase) private var phase

    var body: some View {
        activeFilm
            .onChange(of: take.policyRefusal, initial: true) {
                if let reason = take.policyRefusal {
                    let report = reason == robot.state?.warning ? "Snappy reported a fault" : reason
                    FilmDiagnostics.record("film cue unavailable · " + report)
                } else {
                    FilmDiagnostics.record("film cue available")
                }
            }
            .onChange(of: take.phase) { choosingShot = false }
            .onReceive(NotificationCenter.default.publisher(for: AVCaptureSession.wasInterruptedNotification, object: take.camera.session)) { _ in
                take.cameraInterrupted(runtimeError: false)
            }
            .onReceive(NotificationCenter.default.publisher(for: AVCaptureSession.runtimeErrorNotification, object: take.camera.session)) { _ in
                take.cameraInterrupted(runtimeError: true)
            }
    }

    private var activeFilm: some View {
        layout
            .task {
                UIApplication.shared.isIdleTimerDisabled = true
                take.stairs = stairs
                if stairs { take.plan.mode = .timed }
                await take.open(robot)
            }
            .onChange(of: robot.selected) {
                if !take.busy, let s = take.plan.shot, robot.selected != s.policy { take.plan.shot = nil }
            }
            .onChange(of: robot.online, initial: true) {
                UIApplication.shared.isIdleTimerDisabled = true
                FilmDiagnostics.record(robot.online ? "snappy link online" : "snappy link offline")
            }
            .onChange(of: robot.state?.mode, initial: true) {
                FilmDiagnostics.record("snappy mode " + (robot.state?.mode ?? "offline"))
                FilmDiagnostics.record("snappy Hold " + (robot.state?.mode == "hold" ? "present" : "absent"))
            }
            .onChange(of: robot.owns, initial: true) {
                FilmDiagnostics.record(robot.owns ? "snappy control owned" : "snappy control unowned")
            }
            .onChange(of: robot.state?.neutral_pose) {
                FilmDiagnostics.record("snappy neutral " + (robot.state?.neutral_pose == "down" ? "claws down" :
                    robot.state?.neutral_pose == nil ? "unconfirmed" : "other"))
            }
            .onDisappear {
                take.close()
                UIApplication.shared.isIdleTimerDisabled = robot.online
            }
            .onChange(of: phase) {
                if phase != .active {
                    take.stop()
                    if take.dj.enabled { take.dj.suspend() }
                } else {
                    take.photos.resume(take.movies)
                    if raceMode { take.dj.resumeNeutral() }
                    if take.issue != nil && !take.busy { Task { await take.prepareCamera() } }
                }
            }
    }

    private var layout: some View {
        VStack(spacing: 0) {
            GeometryReader { proxy in
                let w = min(proxy.size.width, proxy.size.height * 9/16)
                ZStack {
                    Color.black
                    preview.frame(width:w, height:w * 16/9).clipped()
                    if raceMode {
                        ZStack {
                            RaceGuide(guide:framingRace)
                            RaceReference(guide:framingRace,interactive:!take.busy && !framingRace.locked)
                        }.frame(width:w,height:w*16/9).clipped()
                    }
                    if !raceMode && !stairs && !take.busy && !timing && !choosingShot && take.issue == nil &&
                        !take.format.isEmpty && take.plan.mode != .plate {
                        if let shot = take.plan.shot, shot.performance {
                            PerformanceGuide(shot:shot)
                        } else if take.plan.shot != .straight {
                            V7Guide(framing: $framing)
                        }
                    }
                    VStack {
                        if !raceMode { header }
                        Spacer()
                        if raceMode { EmptyView() }
                        else if choosingShot { shotList }
                        else if timing { timingPanel }
                        else { readout }
                    }.padding(12)
                }
            }
            if raceMode {
                RacePanel(robot:robot, take:take, guide:framingRace, library:{ showTakes = true }, setup:{ djSheet = true },
                          straight: {
                              robot.selected = .walk
                              take.plan.choose(.straight)
                              take.notice = nil
                              raceMode = false
                          }, back:{ raceMode = false })
                    .padding()
            } else {
                controls.padding(.horizontal,16).padding(.vertical,8)
            }
        }
        .background(Color.base.ignoresSafeArea())
        .fontDesign(.rounded).preferredColorScheme(.dark)
        .buttonStyle(.plain).tint(.coral)
        .interactiveDismissDisabled()
        .sheet(isPresented:$djSheet) {
            DJSetup(dj: take.dj, hasClock: robot.online && robot.state?.rave_clock_s?.isFinite == true,
                    mayPrepare: !take.busy, race: raceMode, stop: stopHarambot)
        }
        .sheet(isPresented: $showTakes) { takeLibrary }
    }

    @ViewBuilder private var preview: some View {
        #if targetEnvironment(simulator)
        LinearGradient(colors:[.surface,.black,Color(red:0.03,green:0.18,blue:0.25)],startPoint:.top,endPoint:.bottom)
        #else
        if !take.format.isEmpty { PhonePreview(session:take.camera.session) }
        #endif
        if let issue = take.issue {
            VStack(spacing:16) {
                Text(issue).multilineTextAlignment(.center)
                Button("Retry camera") { Task { await take.prepareCamera() } }
                    .disabled(take.busy || take.preparingCamera)
                if !robot.owns && !take.dj.powered {
                    Link("Open Settings",destination:URL(string:UIApplication.openSettingsURLString)!)
                }
            }.padding()
        } else if take.format.isEmpty { ProgressView() }
    }

    private var header: some View {
        HStack {
            Button { dismiss() } label: {
                Image(systemName:"xmark").frame(width:44,height:44)
            }.accessibilityLabel("Close Film").disabled(take.busy || take.dj.torque == .on)
            Spacer()
            if take.busy {
                HStack(spacing:7) {
                    if take.live { Circle().fill(.red).frame(width:9,height:9) }
                    Text(status).monospacedDigit().accessibilityIdentifier("filmState")
                }
            } else if stairs {
                Text("Stairs · one step")
            } else {
                HStack(spacing:2) {
                    ForEach(TakeMode.allCases, id:\.self) { mode in
                        Button {
                            timing = false
                            choosingShot = false
                            take.notice = nil
                            take.plan.shot = nil
                            take.plan.mode = mode
                        } label: {
                            Text(mode == .plate ? "Plate" : mode == .timed ? "Timed" : "Free")
                                .lineLimit(1).minimumScaleFactor(0.75)
                                .frame(maxWidth:.infinity,minHeight:34)
                                .background(take.plan.mode == mode ? Color.surface : .clear,in:Capsule())
                                .foregroundStyle(take.plan.mode == mode ? Color.coral : .white)
                                .frame(height:44).contentShape(Rectangle())
                        }
                        .accessibilityLabel(mode.rawValue)
                        .accessibilityAddTraits(take.plan.mode == mode ? .isSelected : [])
                    }
                }
            }
            Spacer()
            if stairs && !take.busy {
                Button("Takes") { showTakes = true }
                    .frame(minWidth:54,minHeight:44).foregroundStyle(Color.live)
                    .accessibilityIdentifier("filmTakes")
            } else if !take.busy && take.plan.mode != .plate {
                Button { timing.toggle(); choosingShot = false } label: {
                    Image(systemName:"timer").frame(width:44,height:44)
                }.foregroundStyle(timing ? Color.coral : .white).accessibilityLabel("Edit timing")
            } else { Color.clear.frame(width:44,height:44) }
        }
        .font(.subheadline.bold()).padding(.horizontal,4)
        .background(.black.opacity(0.7),in:Capsule())
    }

    private var status: String {
        switch take.phase {
        case .idle: return ""
        case .starting: return "Starting…"
        case .finishing: return "Saving…"
        case .rehearsal, .recording:
            let label = take.live ? "REC" : "Rehearsal"
            return label + "  " + String(format:"%02d:%04.1f",Int(take.elapsed/60),take.elapsed.truncatingRemainder(dividingBy:60))
        }
    }

    private func showShot(_ s: PartyShot) -> Bool {
        if s.performance && !robot.online { return true }
        return s.loaded == (robot.state?.handover != nil)
    }

    private func available(_ s: PartyShot) -> Bool {
        if s.performance && !robot.online { return true } // guides and video only
        return s.routines.allSatisfy { robot.state?.routines.contains($0) == true }
    }

    private var shotList: some View {
        VStack(spacing:4) {
            HStack {
                Text("Performances").font(.headline)
                Spacer()
                Button("Close") { choosingShot = false }.foregroundStyle(Color.live).frame(height:44)
            }
            ScrollView {
                VStack(spacing:2) {
                    ForEach(PartyShot.allCases.filter(showShot), id: \.self) { s in
                        if s == .entrance || s == .hello {
                            if !s.loaded {
                                Text("For Knife entrance, hand over the soft prop in Carry · long step first.")
                                    .font(.footnote).foregroundStyle(Color.muted).padding(.vertical,5)
                            }
                            Divider()
                            Text("Cake Duty").font(.caption.bold()).foregroundStyle(Color.muted)
                                .frame(maxWidth:.infinity,alignment:.leading)
                        }
                        Button {
                            guard !take.busy, take.plan.mode == .timed,
                                  showShot(s), available(s) else { return }
                            robot.selected = s.policy
                            take.plan.choose(s)
                            take.notice = nil
                            choosingShot = false
                            timing = false
                        } label: {
                            Text(s.rawValue + " · " + (s.performance ? s.summary : s.policy.title))
                                .frame(maxWidth:.infinity,minHeight:44,alignment:.leading)
                                .contentShape(Rectangle())
                        }.disabled(!available(s))
                    }
                    Button("No preset") { take.plan.shot = nil; choosingShot = false }
                        .foregroundStyle(Color.live).frame(height:44)
                }
            }.frame(maxHeight:robot.state?.handover != nil ? 268 : 420)
        }.font(.subheadline.bold()).padding(.horizontal,16).padding(.bottom,8)
            .background(Color.surface.opacity(0.97),in:RoundedRectangle(cornerRadius:20))
    }

    private var shots: some View {
        Button { choosingShot = true } label: {
            Label(take.plan.shot?.rawValue ?? "Performances · choose shot",systemImage:"chevron.down.circle")
                .font(.subheadline.bold()).foregroundStyle(Color.live).frame(minHeight:44)
        }.accessibilityIdentifier("cakeShots")
    }

    private var timingPanel: some View {
        VStack(spacing:10) {
            if take.plan.mode == .timed {
                shots
                Stepper("Lead-in · \(take.plan.lead) s",value:$take.plan.lead,in:1...10)
            }
            if robot.selected?.flip == true {
                Text("Record + run follows one full flip through landing.")
                    .font(.footnote).multilineTextAlignment(.center)
                if take.plan.mode == .timed {
                    Stepper("Video only · \(take.plan.flipVideoSeconds) s",value:$take.plan.flipVideoSeconds,in:1...60)
                }
            } else if take.plan.shot == .straight {
                Text(String(format:"Walk · %.2f s", PartyShot.straight.seconds))
            } else if let seconds = robot.selected?.scriptSeconds {
                Text(String(format:"Choreography · %.2f s",seconds))
            } else {
                Stepper("Action · \(take.plan.action) s",value:$take.plan.action,in:1...30).disabled(take.plan.shot != nil)
            }
            if take.plan.mode == .timed {
                Stepper("Tail · \(take.plan.tail) s",value:$take.plan.tail,in:1...10)
            } else {
                Text(robot.selected?.confirmedRun == true ? "Video continues until you stop." :
                     "Action limits a policy cued during a free take. Video continues until you stop.")
                    .font(.footnote).foregroundStyle(Color.muted)
            }
            Button("Done") { timing = false }.foregroundStyle(Color.live).frame(height:40)
        }
        .font(.subheadline.bold()).monospacedDigit().padding()
        .background(Color.surface.opacity(0.97),in:RoundedRectangle(cornerRadius:20))
    }

    private func stairChoice(_ title: String, _ selected: Bool, change: @escaping () -> Void) -> some View {
        Button(action:change) {
            Text(title).font(.subheadline.bold()).frame(maxWidth:.infinity,minHeight:44)
                .foregroundStyle(selected ? Color.black : Color.white)
                .background(selected ? Color.live : Color.surface,in:Capsule())
                .contentShape(Rectangle())
        }.accessibilityAddTraits(selected ? .isSelected : [])
    }

    private var readout: some View {
        VStack(spacing:6) {
            if (take.live || take.phase == .rehearsal) && take.motion == nil && !take.usedCue, let duration = take.timerDuration {
                ProgressView(value:min(1,take.elapsed/duration)).tint(.live)
            }
            if take.live || take.phase == .rehearsal {
                Text(take.cue).font(.headline.monospacedDigit()).accessibilityIdentifier("filmCue")
            } else if !take.busy {
                if stairs {
                    HStack {
                        stairChoice("No walk-in", !take.walkIn) { take.walkIn = false }
                        stairChoice("Walk in", take.walkIn) { take.walkIn = true }
                    }
                    if take.walkIn {
                        Text("Face to tread edge · start square").font(.subheadline.bold())
                        Picker("Starting distance",selection:$take.distance) {
                            ForEach([10,15,20,25,30],id: \.self) { cm in Text("\(cm) cm").tag(cm) }
                        }.pickerStyle(.segmented)
                    } else {
                        Text("Start square · face 3 cm from edge").font(.subheadline.bold())
                    }
                    Text("\(take.plan.lead) s lead · automatic climb after both pads load. Fall risk.")
                        .font(.footnote.bold()).foregroundStyle(.orange)
                } else if let shot = take.plan.shot, shot.performance {
                    HStack {
                        shots
                        Spacer()
                        Button("Takes") { showTakes = true }
                            .foregroundStyle(Color.live).accessibilityIdentifier("filmTakes")
                    }.font(.subheadline.bold())
                    Text(shot.summary).font(.footnote.bold())
                } else {
                    if take.plan.mode == .timed { shots }
                    Button("Takes" + (take.movies.isEmpty ? "" : " · \(take.movies.count)")) { showTakes = true }
                        .font(.subheadline.bold()).foregroundStyle(Color.live)
                        .frame(minHeight: 34).accessibilityIdentifier("filmTakes")
                    if let s = take.plan.shot { Text(s.summary).font(.footnote.bold()) }
                    Text("1× · " + take.format).font(.caption.bold())
                    if take.plan.mode == .timed {
                        let seconds = take.plan.actionSeconds(for:robot.selected)
                        let length = seconds == seconds.rounded() ? String(Int(seconds)) : String(format:"%.2f",seconds)
                        let action = robot.selected?.flip == true ? "Flip + landing" : "\(length) s action"
                        Text("\(take.plan.lead) s lead  ·  \(action)  ·  \(take.plan.tail) s tail")
                            .font(.subheadline.monospacedDigit())
                    } else if take.plan.mode == .plate { Text("Empty background · 5 s") }
                }
            }
            if let notice = take.notice {
                Text(notice).font(.footnote.bold()).foregroundStyle(Color.live)
            }
            if robot.owns || robot.uncertain || robot.state?.released == false {
                Text(robot.lowering ? robot.status : robot.state?.warning ?? robot.state?.voltageNotice ?? robot.status).font(.caption.bold()).foregroundStyle(Color.orange)
            }
        }
        .multilineTextAlignment(.center)
        .padding(.horizontal,16).padding(.vertical,10)
        .background(.black.opacity(0.7),in:RoundedRectangle(cornerRadius:16))
    }

    @ViewBuilder private var action: some View {
        if choosingShot {
            Text("Select a shot to review before recording")
        } else if take.motion != nil || take.stairRunning {
            Button {
                take.cancelMotion()
            } label: {
                Label("Cancel motion · keep filming",systemImage:"pause.fill")
                    .frame(maxWidth:.infinity,minHeight:44).foregroundStyle(Color.orange)
                    .background(.orange.opacity(0.15),in:Capsule())
            }.accessibilityIdentifier("cancelFilmMotion")
        } else if stairs {
            if !take.busy {
                Button(take.walkIn ? "Record + run · Walk + climb one" : "Record + run · Find edge + climb one") { take.record(withPolicy:true) }
                    .frame(maxWidth:.infinity,minHeight:48).foregroundStyle(Color.black)
                    .background(take.policyRefusal == nil ? Color.coral : Color.muted,in:Capsule())
                    .disabled(take.policyRefusal != nil).accessibilityIdentifier("filmPolicy")
                if let reason = take.policyRefusal { Text(reason).font(.footnote) }
            }
        } else if take.plan.mode == .timed || (take.live && take.plan.mode == .free && !take.usedCue) {
            let reason = take.policyRefusal
            VStack(spacing: 4) {
                if !take.busy && robot.canHold && robot.state?.mode != "hold" && take.plan.shot?.loaded != true {
                    Button("Hold · keep torque on") { robot.hold() }.foregroundStyle(Color.orange)
                }
                let stunt = take.plan.shot == .stunts ? StuntApproval(robot) : nil
                let selected = robot.selected
                let drive = selected.flatMap(robot.runPercent)
                if let stunt {
                    Text("Roll \(stunt.roll)% + backflip \(stunt.backflip)% · clear the path")
                        .font(.footnote).foregroundStyle(.orange)
                } else if selected?.flip == true {
                    Text("One attempt at \(drive ?? 0)% · clear the floor").font(.footnote)
                }
                Button {
                        guard let selected, robot.selected == selected, take.policyRefusal == nil,
                              robot.runPercent(selected) == drive,
                              take.plan.shot != .stunts || (stunt != nil && stunt == StuntApproval(robot)) else { return }
                        timing = false
                        if take.live { take.cueNow() }
                        else { take.record(withPolicy:true, approval:stunt) }
                    } label: {
                        let title = take.plan.shot?.rawValue ?? robot.selected?.title
                        Label(take.dj.enabled ? "Record + run both" :
                              (take.live ? "Cue" : "Record + run") + (title.map { " " + $0 } ?? ""),
                              systemImage: robot.selected?.symbol ?? "play.circle")
                            .frame(maxWidth: .infinity, minHeight: 44)
                            .foregroundStyle(reason == nil ? Color.black : Color.muted)
                            .background(reason == nil ? Color.coral : Color.surface, in: Capsule())
                    }
                    .disabled(reason != nil || selected == nil || (take.plan.shot == .stunts && stunt == nil))
                    .accessibilityIdentifier("filmPolicy")
                if let reason {
                    Text(reason).font(.footnote).foregroundStyle(Color.muted)
                        .accessibilityIdentifier("filmPolicyReason")
                }
            }
        } else if take.phase == .rehearsal {
            Text("Timing only · no video or motion").foregroundStyle(Color.live)
        } else {
            Text(take.live ? "Camera only" : robot.status).foregroundStyle(Color.muted)
        }
    }

    private func stopHarambot() {
        take.stopHarambot()
    }

    private var takeLibrary: some View {
        NavigationStack {
            List {
                Section("Photos") {
                    if take.photos.allowed {
                        Label("New takes save automatically", systemImage: "checkmark.circle")
                    } else if take.photos.canAsk {
                        Button("Allow automatic saving to Photos") {
                            Task {
                                await take.photos.request()
                                take.photos.resume(take.movies)
                            }
                        }.disabled(take.busy)
                    } else {
                        Text("Photos access is off. Your originals are in Takes and can still be shared.")
                        Link("Allow adding photos in Settings", destination: URL(string:UIApplication.openSettingsURLString)!)
                    }
                    let today = take.unsavedToday
                    if !today.isEmpty && (take.photos.allowed || take.photos.canAsk) {
                        Button("Save today’s takes to Photos (\(today.count))") {
                            Task { await take.save(today) }
                        }.disabled(take.busy).accessibilityIdentifier("saveToday")
                    }
                    if take.busy { Text("Finish the current take to share or save.") }
                }
                if take.movies.isEmpty {
                    Text("No takes in this app yet.")
                }
                ForEach(take.movies, id: \.self) { url in
                    VStack(alignment: .leading, spacing: 10) {
                        let name = url.lastPathComponent
                        let title = url.deletingPathExtension().lastPathComponent.dropFirst(7).dropLast(37)
                        if !title.isEmpty { Text(title.replacingOccurrences(of: "-", with: " ")).font(.headline) }
                        if let created = try? url.resourceValues(forKeys: [.creationDateKey]).creationDate {
                            Text(created.formatted(date: .abbreviated, time: .standard))
                        } else {
                            Text(url.lastPathComponent).font(.caption)
                        }
                        HStack {
                            ShareLink(item: url) { Label("Share take", systemImage: "square.and.arrow.up") }
                                .accessibilityIdentifier("shareTake")
                            Spacer()
                            if take.photos.exporting.contains(name) {
                                ProgressView().accessibilityLabel("Saving to Photos")
                            } else if take.importedMovie(url) {
                                Text("Saved to Photos").foregroundStyle(.secondary)
                            } else if !take.photos.allowed && !take.photos.canAsk {
                                Link("Photos settings", destination: URL(string:UIApplication.openSettingsURLString)!)
                            } else {
                                Button(take.photos.failed.contains(name) ? "Retry Photos save" : "Save to Photos") {
                                    Task { await take.save([url]) }
                                }.accessibilityIdentifier("saveTake")
                            }
                        }.buttonStyle(.borderless)
                            .disabled(take.busy)
                        if take.photos.failed.contains(name) {
                            Text("Photos could not save this take. The original is here.").font(.footnote)
                        }
                    }
                }
                if FileManager.default.fileExists(atPath: FilmDiagnostics.url.path) {
                    ShareLink(item: FilmDiagnostics.url) {
                        Label("Share Film diagnostics", systemImage: "doc.text")
                    }.disabled(take.busy || robot.owns || take.dj.connected && take.dj.powered)
                }
            }
            .navigationTitle("Takes")
            .onAppear { take.photos.refresh() }
            .toolbar { Button("Done") { showTakes = false } }
        }
    }

    private var djControls: some View {
        VStack(spacing: 3) {
            if take.dj.enabled, !take.dj.connected, let pairing = take.dj.savedPairing {
                Text(take.dj.status).font(.footnote).foregroundStyle(Color.orange).lineLimit(2)
                Button("Reconnect Harambot") { take.dj.connect(pairing) }
                    .font(.subheadline.bold()).frame(minHeight: 34)
                    .accessibilityIdentifier("filmDJReconnect")
            }
            HStack {
                Button { djSheet = true } label: {
                    Label(take.dj.connected ? take.dj.status : (take.dj.enabled ? "Harambot settings" : "Add Harambot DJ"),
                          systemImage: "headphones")
                        .font(.subheadline.bold()).fixedSize(horizontal: false, vertical: true)
                        .frame(minHeight: 34)
                }.accessibilityIdentifier("filmDJ")
                if take.dj.canStop {
                    Spacer()
                    Button("Release Harambot torque", role: .destructive) { stopHarambot() }
                        .font(.subheadline.bold()).foregroundStyle(Color.coral).frame(minHeight: 44)
                        .accessibilityIdentifier("filmDJStop")
                }
            }
            DJFramingTimer(dj: take.dj, canExtend: !take.busy)
                .font(.footnote.bold()).foregroundStyle(Color.live)
        }
    }

    private var controls: some View {
        VStack(spacing:6) {
            if !stairs && !take.busy && !choosingShot && !timing {
                Button("Race · Snappy + Harambot") { take.plan = FilmPlan(); raceMode = true }
                    .font(.subheadline.bold()).foregroundStyle(Color.coral).frame(minHeight:38)
            }
            if robot.steering && !robot.carrying && take.live && take.motion?.shot?.drives != true {
                Controls(robot:robot,size:108).frame(height:124)
            }
            if !stairs && (take.dj.enabled || take.dj.canStop || (take.plan.mode == .timed && take.plan.shot?.performance != true)) {
                djControls
            }
            action.font(.subheadline.bold()).multilineTextAlignment(.center).frame(minHeight:44)
            HStack(spacing:8) {
                if !stairs { Button {
                    timing = false
                    take.rehearse()
                } label: {
                    VStack(spacing:4) { Image(systemName:"play.circle"); Text("Rehearse").font(.caption) }
                        .frame(maxWidth:.infinity,minHeight:58)
                }.disabled(take.busy || take.plan.mode != .timed)
                    .accessibilityIdentifier("rehearse") }
                if !stairs || take.busy {
                Button {
                    timing = false
                    if take.busy { take.stop() } else { take.record() }
                } label: {
                    VStack(spacing:4) {
                        ZStack {
                            Circle().stroke(.white,lineWidth:3)
                            if take.busy { RoundedRectangle(cornerRadius:5).fill(.red).frame(width:23,height:23) }
                            else { Circle().fill(.red).padding(5) }
                        }.frame(width:50,height:50)
                        Text(take.busy ? (take.needsEnd ? "End take" : "Stop take") : "Video only").font(.caption.bold())
                    }.frame(minWidth:68)
                }.accessibilityLabel(take.busy ? (take.needsEnd ? "End take" : "Stop take") : "Record video only")
                    .accessibilityIdentifier("recordTake")
                    .disabled(take.phase == .finishing || (!take.busy && (!take.canRecord))) }
                Button {
                    robot.lower()
                    take.cancelMotion()
                } label: {
                    VStack(spacing:4) {
                        Image(systemName:"arrow.down.to.line")
                        Text("Lower").font(.caption.bold())
                    }.frame(maxWidth:.infinity,minHeight:58)
                }.foregroundStyle(Color.orange).disabled(!robot.canLower)
                    .accessibilityIdentifier("filmLower")
                    .accessibilityHint("Reduce torque over three seconds and keep filming.")
                Button {
                    robot.stop()
                    take.stop()
                } label: {
                    VStack(spacing:4) { Image(systemName:"stop.circle.fill"); Text(take.dj.powered ? "Snappy off" : "Torque off").font(.caption.bold()) }
                        .frame(maxWidth:.infinity,minHeight:58)
                }.foregroundStyle(Color.coral)
                    .disabled(!robot.canStop)
                    .accessibilityIdentifier("filmTorqueOff")
            }.font(.title2)
        }
    }
}
