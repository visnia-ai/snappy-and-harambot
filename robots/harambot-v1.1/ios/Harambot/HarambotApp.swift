import SwiftUI

@main
struct HarambotApp: App {
    @State private var robot = Remote()
    @Environment(\.scenePhase) private var scene

    var body: some Scene {
        WindowGroup {
            Dashboard(robot: robot)
                .preferredColorScheme(.dark)
                .tint(.gold)
                .task {
                    while !Task.isCancelled {
                        try? await Task.sleep(for: .milliseconds(250))
                        robot.checkTimeouts()
                    }
                }
                .onChange(of: robot.connected) {
                    UIApplication.shared.isIdleTimerDisabled = robot.connected
                }
                .onChange(of: scene) {
                    robot.foreground = scene == .active
                    // Leaving or quitting the app never stops the robot: it stops walking and stays powered.
                    if scene != .active {
                        if robot.ai?.askingPermission != true || scene == .background { robot.endAI() }
                        robot.release()
                    }
                    if scene == .background && robot.phase != .offline { robot.disconnect(retry: true) }
                }
        }
    }
}

extension Color {
    static let base = Color(red: 0.051, green: 0.059, blue: 0.078)
    static let surface = Color(red: 0.122, green: 0.137, blue: 0.165)
    static let gold = Color(red: 1, green: 0.81, blue: 0.24)
    static let muted = Color(red: 0.65, green: 0.69, blue: 0.75)
    static let danger = Color(red: 1, green: 0.32, blue: 0.31)
    static let live = Color(red: 0.31, green: 0.89, blue: 0.67)
}

private struct Dashboard: View {
    @Bindable var robot: Remote
    @State private var settings = false
    @State private var newPairing: Pairing?
    @State private var confirmShutdown = false
    @State private var macSettings = false
    @State private var filming = false

    var body: some View {
        GeometryReader { proxy in
            let h = proxy.size.height
            let tight = h < 670
            let spacing: CGFloat = tight ? 9 : 16
            let inset: CGFloat = tight ? 16 : 20
            let width = proxy.size.width - 2 * inset
            // Reserve at least 44 pt per sidestep and keep the panel height stable between modes.
            let padSize = min(width - 2 * (44 + 6), 198, max(144, (h - 280) * 0.42))
            VStack(spacing: spacing) {
                header
                CameraPanel(robot: robot)
                    .overlay(alignment: .topLeading) {
                        Button { filming = true } label: {
                            Label("Film", systemImage: "video.viewfinder")
                                .font(.subheadline.bold()).padding(.horizontal, 12).frame(height: 44)
                                .background(.black.opacity(0.72), in: Capsule())
                        }
                        .accessibilityIdentifier("film")
                        .disabled(robot.ai != nil || robot.controlling || robot.pending ||
                                  (robot.motion && !robot.standing && !robot.onAllFours) || robot.phase == .shutdown)
                        .padding(8)
                    }
                    .frame(maxHeight: min(proxy.size.width * 0.75, 314))
                    .layoutPriority(-1)
                if let ai = robot.ai {
                    AIPanel(ai: ai, robot: robot)
                        .frame(height: padSize + 100 + spacing)
                } else {
                    VStack(spacing: 0) {
                        policy
                        avoidance
                    }
                    .padding(.bottom, -min(10, spacing))
                    JoystickPanel(robot: robot, width: width, side: padSize)
                        .environment(\.layoutDirection, .leftToRight)
                }
                VStack(spacing: tight ? 6 : 11) {
                    if !instruction.isEmpty {
                        Text(instruction)
                            .font(.footnote.weight(.medium))
                            .multilineTextAlignment(.center)
                            .foregroundStyle(robot.warning ? Color.gold : Color.muted)
                            .lineLimit(3)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                    motionButton
                }
            }
            .padding(.horizontal, inset)
            .padding(.top, 6)
            .padding(.bottom, tight ? 6 : 12)
            .frame(width: proxy.size.width, height: h)
        }
        .background(Color.base.ignoresSafeArea())
        .fontDesign(.rounded)
        .onChange(of: settings) { robot.settingsOpen = settings }
        .fullScreenCover(isPresented: $filming) { FilmView(robot: robot) }
        .sheet(isPresented: $macSettings) { MacPairingSheet(robot: robot) }
        .sheet(isPresented: $settings, onDismiss: {
            if let newPairing { robot.connect(newPairing) }
            newPairing = nil
        }) { ConnectionSheet(robot: robot, newPairing: $newPairing) }
        .alert("Shut down Raspberry Pi?", isPresented: $confirmShutdown) {
            Button("Cancel", role: .cancel) {}
            Button("Shut down", role: .destructive) { robot.shutdown() }.accessibilityIdentifier("confirmShutdown")
        } message: {
            Text("Keep Harambot supported. The camera will disconnect. You’ll need to power the Pi back on manually.")
        }
    }

    private var header: some View {
        HStack(spacing: 12) {
            EyesMark().frame(width: 40, height: 40).accessibilityHidden(true)
            VStack(alignment: .leading, spacing: 2) {
                Text("Harambot").font(.system(size: 24, weight: .bold, design: .rounded))
                    .lineLimit(1).minimumScaleFactor(0.8)
                HStack(spacing: 6) {
                    Circle().fill(robot.connected ? Color.live : Color.muted).frame(width: 7, height: 7)
                    Text(robot.status).font(.footnote.weight(.medium)).foregroundStyle(Color.muted)
                        .lineLimit(1).minimumScaleFactor(0.8)
                        .accessibilityIdentifier("status")
                }
            }
            Spacer(minLength: 0)
            let level = robot.battery?.percent
            let voltage = robot.motion ? robot.motionVoltage : level == nil ? robot.battery?.voltageLabel : nil
            if level != nil || voltage != nil {
                BatteryIndicator(percent: level, voltage: voltage)
            }
            Button { settings = true } label: {
                Image(systemName: "wifi").frame(width: 44, height: 44).background(Color.surface, in: Circle())
            }
            .accessibilityLabel("Connection settings")
            .disabled(robot.ai != nil || (robot.phase != .offline && robot.phase != .idle && robot.phase != .connecting))
            Button { confirmShutdown = true } label: {
                Image(systemName: "power").foregroundStyle(robot.phase == .idle ? Color.danger : Color.muted)
                    .frame(width: 44, height: 44).background(Color.surface, in: Circle())
            }
            .disabled(robot.phase != .idle || robot.ai != nil)
            .accessibilityLabel("Shut down Raspberry Pi")
            .accessibilityIdentifier("shutdown")
        }
        .buttonStyle(.plain)
        .font(.system(size: 18, weight: .semibold))
    }

    private var policy: some View {
        HStack(spacing: 12) {
            Menu {
                Picker("Policy", selection: $robot.selected) {
                    ForEach(robot.policies, id: \.self) { id in
                        Text(policyName(id)).tag(id)
                    }
                }
            } label: {
                HStack(spacing: 12) {
                    Image(systemName: "figure.stand").font(.title2).foregroundStyle(Color.gold)
                    Text(robot.selected.isEmpty ? "Select policy" : policyName(robot.selected))
                        .font(.headline).foregroundStyle(.white).lineLimit(1).minimumScaleFactor(0.7)
                    Spacer(minLength: 0)
                    Image(systemName: "chevron.up.chevron.down").font(.subheadline.bold()).foregroundStyle(Color.muted)
                }
                .padding(.horizontal, 15)
                .frame(height: 60)
                .background(Color.surface, in: RoundedRectangle(cornerRadius: 16))
            }
            .disabled(robot.policies.isEmpty || robot.pending || robot.controlling || robot.phase == .stopping)
            .accessibilityIdentifier("policy")
            Button { robot.run() } label: {
                Label(robot.pending ? "Sent" : "Run", systemImage: "play.fill")
                    .font(.headline).frame(width: 82, height: 60)
                    .foregroundStyle(robot.canRun ? Color.gold : Color.muted)
                    .background(robot.canRun ? Color.gold.opacity(0.15) : Color.surface,
                                in: RoundedRectangle(cornerRadius: 16))
            }
            .buttonStyle(.plain)
            .disabled(!robot.canRun)
            .accessibilityIdentifier("run")
            Button {
                if robot.mac == nil { macSettings = true } else { robot.startAI() }
            } label: {
                VStack(spacing: 2) {
                    Image(systemName: "waveform")
                    Text("AI").font(.caption.bold())
                }
                .frame(width: 54, height: 60)
                .foregroundStyle(robot.canStartAI ? Color.gold : Color.muted)
                .background(Color.surface, in: RoundedRectangle(cornerRadius: 16))
            }
            .buttonStyle(.plain)
            .accessibilityLabel("AI mode")
            .accessibilityIdentifier("startAI")
            .disabled(!robot.canStartAI)
        }
    }

    private var avoidance: some View {
        let guardrail = robot.camera.avoidance
        return Button {
            robot.setAvoidance(!guardrail.enabled)
        } label: {
            HStack(spacing: 9) {
                Image(systemName: guardrail.enabled ? "checkmark.square.fill" : "square")
                    .font(.system(size: 19, weight: .medium))
                    .foregroundStyle(guardrail.enabled ? Color.gold : Color.muted)
                Text("Obstacle avoidance").font(.subheadline.weight(.medium))
                Spacer(minLength: 0)
                if let status = guardrail.status {
                    Text(status).font(.footnote.weight(.medium))
                        .foregroundStyle(guardrail.alert ? Color.gold : Color.muted)
                        .accessibilityIdentifier("pathStatus")
                }
            }
            .padding(.horizontal, 4)
            .frame(minHeight: 44)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .disabled(!robot.connected || robot.controlling || robot.pending || robot.phase == .shutdown || robot.phase == .stopping)
        .accessibilityLabel("Obstacle avoidance")
        .accessibilityValue((guardrail.enabled ? "On" : "Off") + (guardrail.status.map { ", " + $0 } ?? ""))
        .accessibilityHint("Outlines the objects the robot camera sees, people included. It does not steer or stop the robot.")
        .accessibilityIdentifier("avoidance")
    }

    private var instruction: String {
        if robot.ai != nil {
            return robot.phase == .idle ? "View only. Enabling motion ends this call." :
                "End AI returns control to you. Stop releases torque."
        }
        if let feedback = robot.feedback { return feedback }
        switch robot.phase {
        case .offline, .connecting: return ""
        case .idle: return "Support the torso. Harambot stands up when enabled and can fall when you stop. Leaving the app keeps torque on."
        case .starting, .ramping: return "Support the torso as Harambot stands up."
        case .ready:
            if robot.selected == "wave" { return "Lower both arms and support Harambot upright." }
            if robot.selected == "sit" { return "Support the torso for sitting and rising." }
            if robot.mode == .arms {
                return robot.armReach ? "" : "Update the Pi phone service for forward and back."
            }
            return "Support Harambot before stopping."
        case .stopping: return "Checking torque release…"
        case .shutdown: return "Waiting for the Pi to confirm shutdown…"
        }
    }

    @ViewBuilder private var motionButton: some View {
        if robot.phase == .idle {
            ArmSlider(title: "Slide to enable motion") { robot.arm() }
                .accessibilityIdentifier("armSlider")
        } else {
            actionButton
        }
    }

    private var actionButton: some View {
        let stopping = robot.motion
        let text = stopping ? "Stop and release torque" : robot.phase == .offline
            ? (robot.paired == nil ? "Pair Harambot" : robot.searching ? "Stop searching" : "Connect to Harambot")
            : robot.phase == .connecting ? (robot.searching ? "Stop searching" : "Cancel") : "Shutting down…"
        return Button {
            switch robot.phase {
            case .offline:
                if robot.searching { robot.stopSearching() }
                else if let pairing = robot.paired { robot.connect(pairing) } else { settings = true }
            case .connecting: robot.stopSearching()
            case .idle: break
            default: robot.stop()
            }
        } label: {
            Label(text, systemImage: stopping ? "stop.fill" : robot.connected ? "bolt.fill" : "antenna.radiowaves.left.and.right")
                .font(.headline)
                .frame(maxWidth: .infinity, minHeight: 66)
                .foregroundStyle(stopping ? Color.white : Color.base)
                .background(stopping ? Color.danger : Color.gold, in: RoundedRectangle(cornerRadius: 17))
        }
        .buttonStyle(.plain)
        .disabled(robot.phase == .stopping || robot.phase == .shutdown)
        .accessibilityIdentifier("motion")
    }
}

/// Harambot v1.1's eyes on its yellow fur, as in the app icon (ios/make_app_icon.py). Sizes in mm from the CAD's
/// EYE_* constants (mico_robot.py), seen flat from the front.
struct EyesMark: View {
    private static let fur = Color(red: 0.98, green: 0.80, blue: 0.06)      // C_FUR
    private static let black = Color(red: 0.05, green: 0.05, blue: 0.07)    // C_EYE
    private static let eyeX = 18.0, white = (17.8, 21.8), line = 1.4        // EYE_X, EYE_OVAL, EYE_OVAL_LINE
    private static let pupil = (-3.0, -1.2, 6.5, 8.5)                       // EYE_PUPIL
    private static let light = (-2.2, 3.4, 2.0, 2.4)                        // EYE_LIGHT

    var body: some View {
        Canvas { context, size in
            let side = min(size.width, size.height)
            let outer = (Self.white.0 + Self.line, Self.white.1 + Self.line)
            let s = 0.80 * side / (2 * (Self.eyeX + outer.0))  // points per mm: the eyes span 80 % of the tile
            let c = CGPoint(x: size.width / 2, y: size.height / 2)
            func oval(_ x: Double, _ z: Double, _ ax: Double, _ az: Double) -> Path {
                Path(ellipseIn: CGRect(x: c.x + (x - ax) * s, y: c.y - (z + az) * s, width: 2 * ax * s, height: 2 * az * s))
            }
            context.fill(Path(roundedRect: CGRect(origin: .zero, size: size), cornerRadius: side * 0.225),
                         with: .color(Self.fur))
            for dir in [-1.0, 1.0] {  // each eye cut at the centre line, where the two prints meet
                var eye = context
                eye.clip(to: Path(CGRect(x: dir < 0 ? 0 : c.x, y: 0, width: size.width / 2, height: size.height)))
                let ex = dir * Self.eyeX
                eye.fill(oval(ex, 0, outer.0, outer.1), with: .color(Self.black))
                eye.fill(oval(ex, 0, Self.white.0, Self.white.1), with: .color(.white))
                let px = ex + dir * Self.pupil.0, pz = Self.pupil.1
                eye.fill(oval(px, pz, Self.pupil.2, Self.pupil.3), with: .color(Self.black))
                eye.fill(oval(px + Self.light.0, pz + Self.light.1, Self.light.2, Self.light.3), with: .color(.white))
            }
        }
    }
}

struct BotMark: Shape {
    func path(in rect: CGRect) -> Path {
        var path = Path()
        for x in [0.0, 76.0] {
            path.addEllipse(in: CGRect(x: x, y: 38, width: 24, height: 30))
        }
        path.addRoundedRect(in: CGRect(x: 12, y: 15, width: 76, height: 72),
                            cornerSize: CGSize(width: 30, height: 30))
        var visor = Path()
        visor.addRoundedRect(in: CGRect(x: 23, y: 32, width: 54, height: 34),
                             cornerSize: CGSize(width: 15, height: 15))
        path = path.subtracting(visor)
        for x in [34.0, 58.0] {
            path.addRoundedRect(in: CGRect(x: x, y: 41, width: 8, height: 16),
                                cornerSize: CGSize(width: 4, height: 4))
        }
        return path.applying(CGAffineTransform(scaleX: rect.width / 100, y: rect.height / 100))
    }
}
