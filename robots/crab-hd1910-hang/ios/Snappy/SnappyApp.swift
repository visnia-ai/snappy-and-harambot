import SwiftUI

extension Color {
    static let base = Color(red:0.055,green:0.067,blue:0.1)
    static let surface = Color(red:0.117,green:0.137,blue:0.19)
    static let coral = Color(red:1,green:0.39,blue:0.30)
    static let muted = Color(red:0.66,green:0.71,blue:0.79)
    static let live = Color(red:0.32,green:0.95,blue:0.76)
}

@main
struct SnappyApp: App {
    @StateObject private var robot = Remote()
    @Environment(\.scenePhase) private var phase
    var body: some Scene {
        WindowGroup {
            Dashboard(robot:robot)
                .preferredColorScheme(.dark)
                .tint(.coral)
                .task {
                    robot.activate(phase == .active)
                    while !Task.isCancelled {
                        robot.tick()
                        try? await Task.sleep(nanoseconds:robot.carrying ? 20_000_000 : 50_000_000)
                    }
                }
                .onChange(of:phase) { _, state in robot.activate(state == .active) }
                #if os(iOS)
                .onChange(of:robot.online) { _, online in UIApplication.shared.isIdleTimerDisabled = online }
                #endif
        }
    }
}

private struct Dashboard: View {
    @ObservedObject var robot: Remote
    @State private var settings = false
    @State private var stairFilm = false
    @State private var filming = false
    @State private var mapVisible = false
    @State private var choosing = false
    @State private var showScripts = false
    @State private var stairs = false
    var s: Snapshot? { robot.state }
    var body: some View {
        GeometryReader { geo in
            let compact = geo.size.height < 705
            let pad = min(210,geo.size.width-156,max(126,geo.size.height*0.254))
            VStack(spacing:compact ? 7 : 12) {
                header
                if robot.online, let s {
                    HStack(spacing:6) {
                        Label("Live limit \(s.liveLimit)", systemImage:"gauge.with.dots.needle.67percent")
                            .foregroundStyle(Color.live).accessibilityIdentifier("liveLimit")
                        Spacer(minLength:0)
                        if let selected = robot.selected, let pct = robot.runPercent(selected) {
                            Text("Selected limit \(pct)%").accessibilityIdentifier("selectedLimit")
                        }
                    }.font(.caption.bold()).monospacedDigit().lineLimit(1).minimumScaleFactor(0.75)
                }
                if choosing && canChoose {
                    if robot.owns { actionRow }
                    policyList
                } else if let hand = s?.handover {
                    actionRow
                    HandoverPanel(robot:robot,hand:hand,compact:compact)
                } else {
                monitor.frame(maxHeight:210).layoutPriority(-1)
                actionRow
                selector
                if let s, s.mode == "policy", !s.moves.isEmpty {
                    Menu {
                        ForEach(s.moves.indices,id:\.self) { i in Button(s.moves[i]) { robot.move(i) } }
                    } label: {
                        Label(s.moves.indices.contains(s.move ?? -1) ? s.moves[s.move ?? 0] : "Choose move", systemImage:"music.note.list")
                    }.frame(height:44).disabled(!robot.owns || !robot.ready)
                } else {
                    HStack {
                        Text("Walk speed").foregroundStyle(Color.muted)
                        Slider(value:$robot.speed,in:0.1...1,step:0.1)
                            .disabled(robot.drive != .neutral)
                        Text("\(Int((robot.speed*100).rounded()))%").monospacedDigit().frame(width:44)
                    }.font(.subheadline.bold()).frame(height:compact ? 32 : 40)
                }
                Controls(robot:robot,size:pad).frame(height:pad+16)
                }
                Text(instruction).font(.footnote.weight(.medium)).multilineTextAlignment(.center)
                    .foregroundStyle(s?.warning != nil || s?.voltageNotice != nil || robot.uncertain ? Color.orange : Color.muted)
                    .lineLimit(2).minimumScaleFactor(0.8).frame(height:36)
                footer.frame(height:compact ? 52 : 62)
            }
            .padding(.horizontal,16).padding(.vertical,6)
            .frame(width:geo.size.width,height:geo.size.height)
        }
        .background(Color.base.ignoresSafeArea())
        .fontDesign(.rounded)
        .buttonStyle(.plain)
        .allowsHitTesting(!filming)
        .accessibilityHidden(filming)
        // Keep the dashboard's heartbeat task alive while filming.
        .overlay {
            if filming { FilmView(robot:robot, stairs:stairFilm) { filming = false; stairFilm = false } }
        }
        .onChange(of:canChoose) { if !canChoose { choosing = false } }
        .sheet(isPresented:$settings) { Details(robot:robot) }
    }

    private var header: some View {
        HStack(spacing:10) {
            VStack(alignment:.leading,spacing:2) {
                Text("Snappy").font(.title.bold())
                HStack(spacing:6) {
                    Circle().fill(robot.online ? Color.live : Color.muted).frame(width:7,height:7)
                    Text(robot.status).font(.caption.bold()).accessibilityIdentifier("status")
                }
            }
            Spacer()
            if let v = s?.minimumServoVoltage {
                VStack(alignment:.trailing,spacing:1) {
                    Label(String(format:"%.1f V",v),systemImage:"bolt.fill")
                        .font(.subheadline.bold()).foregroundStyle(v < (s?.min_volt ?? 6.6) ? Color.orange : Color.live)
                    Text("Servo minimum").font(.caption2).foregroundStyle(Color.muted)
                }
                .accessibilityElement(children:.combine)
            }
            Button { filming = true } label: {
                Label("Film",systemImage:"video.fill")
                    .font(.subheadline.bold()).foregroundStyle(Color.coral)
                    .padding(.horizontal,13).frame(height:44).background(Color.surface,in:Capsule())
            }.accessibilityIdentifier("film").disabled(s?.handover != nil && !robot.carryStill)
            Button { settings = true } label: {
                Image(systemName:robot.online ? "wifi" : "wifi.slash")
                    .frame(width:44,height:44).background(Color.surface,in:Circle())
            }.accessibilityLabel("Connection and telemetry").disabled(robot.owns || robot.uncertain)
        }.lineLimit(1).minimumScaleFactor(0.75)
    }

    private var monitor: some View {
        VStack(spacing:2) {
            Button { mapVisible.toggle() } label: {
                ZStack(alignment:.topTrailing) {
                    if mapVisible {
                        jointMap
                    } else {
                        PixelFace(panel:true, direction:Int((-(robot.drive.turn+robot.drive.side)*2).rounded()),
                                  dance:s?.mode == "policy" && s?.policy == Routine.wideDance.rawValue,
                                  warning:s?.warning != nil || robot.uncertain)
                    }
                    Image(systemName:mapVisible ? "face.smiling" : "point.3.connected.trianglepath.dotted")
                        .foregroundStyle(Color.muted).padding(10)
                }.contentShape(Rectangle())
            }.accessibilityLabel(mapVisible ? "Show face" : "Show joint map")
            HStack {
                metric("circle.grid.3x3.fill",s.map { "\(22-$0.missing.count)/22" } ?? "—")
                Spacer()
                metric("gyroscope",s.map { String(format:"%.0f Hz",$0.imu_hz) } ?? "—")
                Spacer()
                metric("timer",s.map { String(format:"%.1f ms",$0.frame_ms) } ?? "—")
            }.padding(.horizontal,14).padding(.bottom,9)
        }
        .background(LinearGradient(colors:[.surface,.surface.opacity(0.45)],startPoint:.top,endPoint:.bottom),in:RoundedRectangle(cornerRadius:24))
        .clipped()
    }
    private var jointMap: some View {
            Canvas { ctx,size in
                let healthy = Set(s?.ids ?? [])
                let bad = Set((s?.ids ?? []).enumerated().compactMap { i,id -> Int? in
                    guard let s else { return nil }
                    let joint = s.joints[i]
                    return s.missing.contains(joint) || s.torque_unknown.contains(id) ||
                        (s.health[joint]?.status ?? 0) != 0 || s.health[joint]?.error != nil ? id : nil
                })
                ctx.withCGContext { drawCrab($0,size,good:healthy,bad:bad) }
            }
    }
    private func metric(_ symbol:String,_ value:String) -> some View {
        Label(value,systemImage:symbol).font(.caption.bold()).monospacedDigit().foregroundStyle(Color.muted)
    }
    private func title(_ key:String) -> String {
        ["getup":"Get up","sitdown":"Sit down","home":"Stand on support","zero":"Zero on support"][key] ?? "Pose"
    }
    private var actionRow: some View {
        HStack {
            Menu {
                ForEach(["getup","sitdown","home","zero"],id:\.self) { key in
                    Button(title(key)) { robot.posture(key) }
                }
            } label: { tile("Posture","chevron.up.chevron.down",.white) }.disabled(!robot.canRun)
            Button { robot.hold() } label: { tile("Hold","pause.fill",.live) }
                .disabled(!robot.canHold).accessibilityIdentifier("hold")
            Button { robot.lower() } label: {
                tile(robot.lowering ? "Lowering…" : "Lower","arrow.down.to.line",.orange)
            }.disabled(!robot.canLower).accessibilityIdentifier("lower")
                .accessibilityHint("Hold and reduce torque over three seconds, then release.")
        }
    }
    private var canChoose: Bool {
        (stairs && (robot.stairActive || robot.pending == "stairs")) || (s?.routines.isEmpty == false && s?.handover == nil && (!robot.owns || robot.canRun))
    }

    // Keep Stop and the live connection visible while choosing. Selecting a row never sends a move.
    private var policyList: some View {
        let options = s?.routines ?? []
        let scripts = options.filter(\.script)
        let group = showScripts ? scripts : options.filter { !$0.script }
        return VStack(spacing:10) {
            HStack {
                Button { stairs = false; showScripts = false } label: {
                    tile("Policies", "list.bullet", (showScripts || stairs) ? .muted : .live)
                }.disabled(robot.stairActive).accessibilityLabel("Policies")
                Button { stairs = true } label: {
                    tile("Stairs", "stairs", stairs ? .live : .muted)
                }.accessibilityIdentifier("stairs")
                if !scripts.isEmpty {
                    Button { stairs = false; showScripts = true } label: {
                        tile("Crab Rave", "music.note", (showScripts && !stairs) ? .live : .muted)
                    }.disabled(robot.stairActive).accessibilityLabel("Crab Rave")
                }
                Button { choosing = false } label: {
                    Image(systemName:"xmark").frame(width:44,height:44)
                }.disabled(robot.stairActive).accessibilityLabel("Close policy list")
            }
            ScrollView {
                VStack(spacing:5) {
                    if stairs {
                        StairPanel(robot:robot) { stairFilm = true; filming = true }
                    } else {
                    ForEach(group) { item in
                        Button {
                            robot.selected = item
                            choosing = false
                        } label: {
                            HStack(spacing:10) {
                                Image(systemName:item.symbol).frame(width:28).foregroundStyle(Color.coral)
                                Text(item.title).font(.headline)
                                Spacer()
                                if let seconds = item.scriptSeconds {
                                    Text(String(format:"%.2f s",seconds)).monospacedDigit().foregroundStyle(Color.muted)
                                }
                                if let pct = robot.runPercent(item) {
                                    Text("\(pct)%").font(.caption.bold()).monospacedDigit().foregroundStyle(Color.live)
                                }
                                if robot.selected == item {
                                    Image(systemName:"checkmark").foregroundStyle(Color.live)
                                }
                            }.padding(.horizontal,12).frame(minHeight:47)
                             .background(Color.surface,in:RoundedRectangle(cornerRadius:13))
                        }.accessibilityLabel(item.title).accessibilityIdentifier(item.title)
                            .accessibilityValue(robot.runPercent(item).map { "Drive limit \($0)%" } ?? "")
                    }
                }
                }
            }.id(stairs ? 2 : (showScripts ? 1 : 0))
        }
    }

    private var selector: some View {
        HStack {
            Button {
                showScripts = s?.routines.allSatisfy(\.script) == true
                choosing = true
            } label: {
                tile(robot.selected?.title ?? "Choose policy","chevron.up.chevron.down",.white)
            }.disabled(!canChoose)
                .accessibilityLabel("Choose policy")
                .accessibilityValue(robot.selected?.title ?? "None")
                .accessibilityIdentifier("choosePolicy")
            Button {
                robot.runSelected()
            } label: {
                tile(robot.selected?.handover == true ? "Offer claw" : robot.timedTrial ? "Run 8 s" : robot.selected?.confirmedRun == true ? "Run once" : "Run",
                     robot.selected?.handover == true ? "hand.raised" : "play.fill",.coral).frame(width:118)
            }.disabled(!robot.canRun || robot.selected == nil || (robot.selected?.handover == true && !robot.canOffer)
                       || (robot.selected?.confirmedRun == true && !robot.canConfirmRun))
                .accessibilityIdentifier(robot.selected?.handover == true ? "graspOffer" : "runPolicy")
        }
    }
    private func tile(_ title:String,_ symbol:String,_ color:Color) -> some View {
        Label(title,systemImage:symbol).font(.headline).lineLimit(1).minimumScaleFactor(0.7)
            .frame(maxWidth:.infinity,minHeight:46).foregroundStyle(color)
            .background(Color.surface,in:RoundedRectangle(cornerRadius:15))
    }
    private var instruction: String {
        if robot.pending == "stop" { return "Checking torque release…" }
        if robot.lowering { return "Reducing torque · wait for Torque off." }
        if let s, !s.leftOn.isEmpty { return "Torque still on after restart. Support Snappy and use Lower." }
        if robot.uncertain { return "Torque unconfirmed. Support Snappy and check power." }
        guard let s else { return robot.searching ? "Looking for \(robot.endpoint)" : "Connect on Snappy’s local network." }
        if let warning = s.warning { return warning }
        if choosing && canChoose && stairs { return "Previews never command the robot." }
        if choosing && canChoose { return "Choose a policy, then use Run or Offer claw." }
        if s.imuWaiting { return "Motion paused while the IMU recovers. Hold ends the move." }
        if s.retryingPosition { return "Retrying joint feedback…" }
        if !robot.pending.isEmpty { return "Waiting for the Pi to confirm…" }
        if robot.message.contains("failed") || robot.message.contains("busy") { return robot.message }
        if !robot.message.isEmpty && s.mode == "hold" && !robot.message.hasSuffix("servos on") && !robot.message.hasSuffix("holding") { return robot.message }
        if s.released && robot.message.hasPrefix("torque_on:") { return robot.message }
        if s.released { return s.note.isEmpty ? "Support Snappy before enabling torque." : s.note }
        if s.handover?.in_hold == true { return "Hold is active. The arm and legs stay in place during handback." }
        if !robot.owns { return "Monitoring only. Hold keeps torque on. Lower eases it off over 3 s." }
        if let notice = s.voltageNotice { return notice }
        if let h = s.handover {
            if !h.owner { return "The other controller is handling the block." }
            if robot.message.hasPrefix("grasp: wait") { return "Release both controls and wait for Snappy to settle." }
            return h.carrying ? "Walk and aim together. Stop moving to hand back." : "Right claw · 25 g demo block · check the grip by sight."
        }
        if robot.selected?.handover == true && robot.canRun {
            return robot.canOffer ? "Offer the right claw. Carry starts at 50% walking speed." : "Get up to a neutral stand before offering the claw."
        }
        if let r = robot.selected, r.confirmedRun && robot.canRun {
            if r == .recover {
                return robot.canConfirmRun ? "On back and still. Run once to recover to claws-down Hold." :
                    "Requires a still Hold on the shell with limbs near the standing pose."
            }
            guard robot.canConfirmRun else { return "Start from a claws-down stand in Hold." }
            if let duration = r.scriptSeconds { return String(format:"%.2f s at 51%% plus entry and return.",duration) }
            return "One \(r.title.lowercased()) at \(robot.runPercent(r) ?? 0)% drive. Clear the floor on all sides."
        }
        if robot.timedTrial && robot.canRun { return "Runs for eight seconds and returns to this stance." }
        if s.walking, let c = s.command_si, c.count == 3, robot.drive != .neutral {
            return String(format:"Forward %.2f   Side %.2f m/s   Turn %.2f rad/s",c[0],c[1],c[2])
        }
        if s.walking { return "Drag to walk and turn. Hold a chevron to sidestep." }
        return s.note.isEmpty ? "Choose a posture or run a policy. Support before stopping." : s.note
    }
    @ViewBuilder private var footer: some View {
        if robot.state == nil {
            Button { robot.configure(robot.endpoint,connect:!robot.searching) } label: {
                tile(robot.searching ? "Stop searching" : "Connect to Snappy","wifi",.coral)
            }
        } else if s?.released == true && !robot.owns && !robot.uncertain {
            ArmSlider(title:"Slide to enable motion",action:robot.arm,height:52)
                .disabled(!robot.canArm).opacity(robot.canArm ? 1 : 0.45)
                .id(robot.canArm).accessibilityIdentifier("armSlider")
        } else {
            Button { robot.stop() } label: {
                Label("Stop · release torque now",systemImage:"stop.fill")
                    .font(.headline).foregroundStyle(.white).frame(maxWidth:.infinity,maxHeight:.infinity)
                    .background(Color.red,in:Capsule())
            }.accessibilityIdentifier("stop").disabled(!robot.canStop)
        }
    }
}
