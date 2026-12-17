import SwiftUI
import AVFoundation

struct FilmView: View {
    let robot: Remote
    @State private var take = FilmTake()
    @Environment(\.dismiss) private var dismiss
    @Environment(\.scenePhase) private var phase

    var body: some View {
        VStack(spacing: 0) {
            GeometryReader { proxy in
                let w = min(proxy.size.width, proxy.size.height*9/16)
                viewfinder.frame(width:w, height:w*16/9)
                    .frame(maxWidth:.infinity, maxHeight:.infinity)
            }
            controls.padding(.horizontal,16).padding(.vertical,8)
        }
        .background(Color.base.ignoresSafeArea())
        .fontDesign(.rounded)
        .preferredColorScheme(.dark)
        .interactiveDismissDisabled()
        .task {
            UIApplication.shared.isIdleTimerDisabled = true
            await take.open(robot)
        }
        .onDisappear {
            take.close()
            UIApplication.shared.isIdleTimerDisabled = robot.connected
        }
        .onChange(of: phase) { if phase != .active { take.stop() } }
        .onChange(of: robot.canFilmWalk(take.shot)) { if !robot.canFilmWalk(take.shot) { take.walk = false } }
        .onReceive(NotificationCenter.default.publisher(for: AVCaptureSession.wasInterruptedNotification, object: take.camera.session)) { _ in take.stop() }
        .onReceive(NotificationCenter.default.publisher(for: AVCaptureSession.runtimeErrorNotification, object: take.camera.session)) { _ in
            take.stop()
            take.issue = "Camera interrupted. Reopen Film."
        }
    }

    private var viewfinder: some View {
        ZStack {
            #if targetEnvironment(simulator)
            LinearGradient(colors:[.surface,.black,Color(red:0.03,green:0.18,blue:0.39)],startPoint:.top,endPoint:.bottom)
            #else
            Color.black
            if !take.format.isEmpty { PhonePreview(session: take.camera.session) }
            #endif
            if take.showGuide && take.shot.guided && take.issue == nil {
                if take.shot == .chair {
                    ChairGuide(elapsed: take.guideTime, verticalFOV: take.verticalFOV)
                } else {
                    FilmGuide(shot: take.shot, elapsed: take.guideTime, verticalFOV: take.verticalFOV)
                }
            }
            if let issue = take.issue {
                VStack(spacing: 14) {
                    Text(issue).multilineTextAlignment(.center)
                    Link("Open Settings",destination:URL(string:UIApplication.openSettingsURLString)!)
                }.padding()
            } else if take.format.isEmpty { ProgressView() }
            VStack {
                HStack {
                    Button { dismiss() } label: {
                        Image(systemName:"xmark").frame(width:44,height:44)
                    }.accessibilityLabel("Close Film").disabled(take.busy)
                    Spacer()
                    if take.busy {
                        Text(take.phase == .rehearsal ? "Rehearsal" : take.phase == .finishing ? "Saving…" :
                                take.phase == .starting ? "Starting…" : "REC  \(take.elapsed.formatted(.number.precision(.fractionLength(1)))) s")
                            .monospacedDigit().foregroundStyle(take.live ? Color.danger : .white)
                            .accessibilityIdentifier("filmState")
                    } else {
                        Menu {
                            ForEach(FilmShot.allCases, id:\.self) { shot in
                                Button(shot.rawValue) { take.select(shot) }
                            }
                        } label: { Label(take.shot.rawValue,systemImage:"chevron.down") }
                        .accessibilityIdentifier("filmShot")
                        .disabled(take.format.isEmpty)
                    }
                    Spacer()
                    Button { take.showGuide.toggle() } label: {
                        Image(systemName:take.showGuide ? "viewfinder" : "eye.slash").frame(width:44,height:44)
                    }.foregroundStyle(take.showGuide ? Color.live : .white)
                        .accessibilityLabel("Toggle guide").disabled(!take.shot.guided)
                }
                .font(.subheadline.bold()).background(.black.opacity(0.65),in:Capsule())
                Spacer()
                VStack(spacing:7) {
                    if let duration = take.shot.duration, take.busy {
                        ProgressView(value:min(1,take.elapsed/duration)).tint(.gold)
                    }
                    Text(take.shot.cue(at:take.guideTime,timed:take.motionRequested || take.sequencing))
                        .font(.subheadline.bold()).accessibilityIdentifier("filmCue")
                    if take.shot == .monkey && !take.busy && take.notice == nil {
                        Text("1× · 75 cm away · lens 20 cm high").font(.caption.monospacedDigit())
                    } else if take.shot == .combo && !take.busy && take.notice == nil {
                        Text("1× · 1 m away · lens 19 cm high").font(.caption.monospacedDigit())
                    } else if let notice = take.notice {
                        Text(notice).font(.footnote.bold()).foregroundStyle(Color.gold)
                    } else if !take.busy {
                        Text("1× · \(take.format)  ·  " + (take.shot.duration.map { "\(Int($0)) s" } ?? "Manual"))
                            .font(.caption.monospacedDigit())
                    }
                }
                .padding(.horizontal,14).padding(.vertical,9)
                .background(.black.opacity(0.68),in:RoundedRectangle(cornerRadius:16))
            }
            .padding(10)
        }.clipped().foregroundStyle(.white)
    }

    private var walkHint: String {
        if !robot.connected { return "Connect to Harambot to walk on cue" }
        if robot.benchSupply { return "Walk unavailable on bench supply" }
        if take.shot == .monkey {
            if !robot.onAllFours { return "Run All fours before opening Film" }
            return robot.canFilmWalk(.monkey) ? "2 s lead · 4.8 s on all fours · clear the path" : "Waiting for all-fours steering"
        }
        if !robot.standing { return "Enable motion and wait for Stand" }
        if !robot.canFilmWalk(take.shot) { return "Select Walk and center both arms" }
        if take.shot == .chair { return "2 s lead · 17.4 s walk · clear the path" }
        return "2 s lead-in · 19 cm/s for 3.4 s · clear the path"
    }

    private var controls: some View {
        VStack(spacing:8) {
            if let url = take.unsaved {
                HStack {
                    ShareLink(item:url) { Label("Share take",systemImage:"square.and.arrow.up") }
                    Spacer()
                    Button("Keep in app") { take.unsaved = nil; take.notice = nil }
                }.frame(minHeight:44)
            } else if take.motionRequested {
                Button { take.cancelWalk() } label: {
                    Label("Cancel walk · keep filming",systemImage:"pause.fill")
                        .frame(maxWidth:.infinity,minHeight:44).background(.orange.opacity(0.22),in:Capsule())
                }.foregroundStyle(Color.gold).accessibilityIdentifier("cancelFilmWalk")
            } else if take.shot == .combo && take.phase == .idle {
                if take.trickReady {
                    Button { take.recordTrick() } label: {
                        Label("Record + run trick", systemImage: "video.fill")
                            .font(.subheadline.bold()).frame(maxWidth: .infinity, minHeight: 44)
                            .foregroundStyle(.black).background(Color.gold, in: Capsule())
                    }.accessibilityIdentifier("recordTrick")
                } else {
                    Text(!robot.standing ? "Connect in Stand for Record + run trick" :
                         !robot.policies.contains("salute") ? "Update Pi for the salute" :
                         "Use battery · center arms · turn avoidance off")
                        .font(.footnote).foregroundStyle(Color.muted).frame(minHeight: 44)
                }
            } else if take.shot == .backward && take.phase == .idle {
                Text("1 m away · lens 19 cm high · keep level")
                    .font(.subheadline.weight(.medium)).foregroundStyle(Color.muted)
                    .frame(minHeight: 44)
            } else if take.shot == .backward && take.phase == .recording && !take.rollRequested {
                if take.canStartRoll {
                    Button { take.startRoll() } label: {
                        Label("Run backward somersault", systemImage: "arrow.uturn.backward.circle")
                            .font(.subheadline.bold()).frame(maxWidth: .infinity, minHeight: 44)
                            .background(Color.gold.opacity(0.18), in: Capsule())
                    }.foregroundStyle(Color.gold).accessibilityIdentifier("runFilmRoll")
                } else {
                    Text("Camera only · roll requires Stand on battery")
                        .font(.footnote).foregroundStyle(Color.muted).frame(minHeight: 44)
                }
            } else if take.shot.walkDuration != nil && !take.busy {
                Toggle(isOn:$take.walk) {
                    VStack(alignment:.leading,spacing:2) {
                        Text("Walk on record").font(.subheadline.bold())
                        if take.shot == .chair {
                            Text("Fixed route · no obstacle detection").font(.caption.bold()).foregroundStyle(Color.gold)
                        }
                        Text(walkHint)
                            .font(.caption).foregroundStyle(Color.muted).minimumScaleFactor(0.8)
                    }
                }.tint(.gold).disabled(!robot.canFilmWalk(take.shot) || take.issue != nil || take.format.isEmpty)
                    .accessibilityIdentifier("filmWalk").frame(minHeight:44)
            } else {
                Text(take.phase == .rehearsal ? "Guide only · no recording or motion" : robot.status)
                    .foregroundStyle(Color.muted).frame(minHeight:44)
            }
            HStack(spacing:8) {
                Button { take.rehearse() } label: {
                    VStack(spacing:4) { Image(systemName:"play.circle"); Text("Rehearse").font(.caption) }
                        .frame(maxWidth:.infinity,minHeight:58)
                }.disabled(take.busy || !take.shot.guided || take.issue != nil)
                    .accessibilityIdentifier("rehearse")
                Button {
                    if take.busy { take.stop() } else { take.record() }
                } label: {
                    ZStack {
                        Circle().stroke(.white,lineWidth:3)
                        if take.busy { RoundedRectangle(cornerRadius:5).fill(.red).frame(width:27,height:27) }
                        else { Circle().fill(.red).padding(6) }
                    }.frame(width:68,height:68)
                }.accessibilityLabel(take.busy ? "Stop take" : take.walk ? "Record and walk" : "Record")
                    .accessibilityIdentifier("recordTake")
                    .disabled(take.phase == .finishing || take.format.isEmpty || take.issue != nil || take.unsaved != nil)
                Button { take.stop(); robot.stop() } label: {
                    VStack(spacing:4) { Image(systemName:"stop.circle.fill"); Text("Torque off").font(.caption.bold()) }
                        .frame(maxWidth:.infinity,minHeight:58)
                }.foregroundStyle(robot.motion ? Color.danger : .muted)
                    .disabled(!robot.motion || robot.phase == .stopping)
                    .accessibilityIdentifier("filmTorqueOff")
            }.font(.title2)
        }.buttonStyle(.plain)
    }
}
