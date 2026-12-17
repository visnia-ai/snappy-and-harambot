import SwiftUI

struct WalkLimits: Decodable {
    let left, right, maximum: Double
    /// Forward speed at full stick and at the edge of its dead zone, m/s, and the turn at full stick, rad/s. A Pi
    /// service from before obstacle steering sends no turn.
    var forward, minimum, turn: Double?
}

enum StickControl: String {
    case joystick, stepLeft, stepRight, leftArm, rightArm

    var isArm: Bool { self == .leftArm || self == .rightArm }
    var isStep: Bool { self == .stepLeft || self == .stepRight }
}

struct StickPosition: Equatable {
    let control: StickControl
    let x, y: Double
    var distance: Double { hypot(x, y) }
    static let center = StickPosition(.joystick)

    // Independent dead zones keep a slightly off-axis turn in place and straight travel straight.
    private static let deadZone = 0.12
    static func forwardTravel(_ drive: Double) -> Double {
        -(deadZone + (1 - deadZone) * drive)
    }

    private func axis(_ value: Double) -> Double {
        let amount = max(0, abs(value) - Self.deadZone) / (1 - Self.deadZone)
        return value < 0 ? amount : -amount
    }

    var drive: Double { axis(y) } // up is forward
    var turn: Double { axis(x) }  // left is positive yaw

    init(_ control: StickControl, x: Double = 0, y: Double = 0) {
        self.control = control
        // From the resting pose, each arm can only lift away from the torso.
        let x = control == .leftArm ? min(x, 0) : control == .rightArm ? max(x, 0) : x
        let radius = hypot(x, y)
        guard radius.isFinite, max(abs(x), abs(y)) > Self.deadZone else {
            self.x = 0
            self.y = 0
            return
        }
        self.x = x / max(1, radius)
        self.y = y / max(1, radius)
    }
}

struct WalkJoystick: View {
    let robot: Remote
    let side: CGFloat

    var body: some View {
        HStack(spacing: 6) {
            stepButton(.stepLeft)
            JoystickPad(robot: robot, position: robot.stick ?? .center, side: side)
            stepButton(.stepRight)
        }
    }

    private func stepButton(_ control: StickControl) -> some View {
        let held = robot.stick?.control == control
        let enabled = robot.enabled(control)
        return Image(systemName: control == .stepLeft ? "chevron.left" : "chevron.right")
            .font(.system(size: 27, weight: .semibold, design: .rounded))
            .foregroundStyle(held ? Color.white : enabled ? Color.gold : Color.muted)
            .scaleEffect(held ? 0.88 : 1)
            .frame(minWidth: 44, maxWidth: 76, minHeight: 64, maxHeight: 64)
            .contentShape(Rectangle())
            .accessibilityHidden(true)
            .overlay { StickSurface(robot: robot, control: control, travel: 0) }
            .opacity(robot.mode == .walk ? 1 : 0)
    }
}

struct JoystickPad: View {
    let robot: Remote
    let position: StickPosition
    let side: CGFloat

    var body: some View {
        let control: StickControl = position.control.isArm ? position.control : .joystick
        let travel = side * 0.335
        let enabled = robot.enabled(control)
        ZStack {
            Circle()
                .fill(RadialGradient(colors: [.surface, .base], center: .center,
                                     startRadius: 0, endRadius: side / 2))
                .overlay { Circle().stroke(Color.surface, lineWidth: 2) }
            ForEach(0..<48, id: \.self) { i in
                Capsule()
                    .fill(Color.muted.opacity(i.isMultiple(of: 3) ? 0.46 : 0.18))
                    .frame(width: 1.5, height: i.isMultiple(of: 3) ? 7 : 4)
                    .offset(y: -side * 0.45)
                    .rotationEffect(.degrees(Double(i) * 7.5))
            }
            Circle().trim(from: 0, to: position.distance)
                .stroke(Color.gold, style: StrokeStyle(lineWidth: 3, lineCap: .round))
                .rotationEffect(.degrees(-90))
                .opacity(position.distance == 0 ? 0 : 1)
            Group {
                if !control.isArm || robot.armReach {
                    Image(systemName: "chevron.up").offset(y: -travel)
                    Image(systemName: "chevron.down").offset(y: travel)
                }
                Image(systemName: robot.mode == .walk ? "arrow.counterclockwise" : "chevron.left").offset(x: -travel)
                Image(systemName: robot.mode == .walk ? "arrow.clockwise" : "chevron.right").offset(x: travel)
            }
            .font(.system(size: side * 0.083, weight: .bold))
            .foregroundStyle(enabled ? Color.white : Color.muted)
            if control.isArm {
                Circle().fill(Color.muted.opacity(0.55)).frame(width: side * 0.046)
            }
            Circle()
                .fill(enabled ? Color.gold.gradient : Color.surface.gradient)
                .overlay { Circle().stroke(.white.opacity(0.13), lineWidth: 1.5) }
                .overlay {
                    if control.isArm {
                        Text(control == .leftArm ? "L" : "R")
                            .font(.system(size: side * 0.13, weight: .bold, design: .rounded))
                            .foregroundStyle(Color.base)
                    } else if robot.mode == .head {
                        Image(systemName: "eye.fill").font(.system(size: side * 0.13))
                            .foregroundStyle(Color.base)
                    } else {
                        Circle().fill(enabled ? Color.base.opacity(0.65) : Color.muted)
                            .frame(width: side * 0.054)
                    }
                }
                .frame(width: side * 0.325)
                .shadow(color: .black.opacity(0.5), radius: 8, y: 5)
                .offset(x: position.x * travel, y: position.y * travel)
        }
        .animation(position.distance == 0 ? .spring(duration: 0.19, bounce: 0.12) : nil,
                   value: position.distance == 0)
        .frame(width: side, height: side)
        .accessibilityHidden(true)
        .overlay { StickSurface(robot: robot, control: control, travel: travel) }
    }
}

private struct StickSurface: UIViewRepresentable {
    let robot: Remote
    let control: StickControl
    let travel: CGFloat

    func makeUIView(context: Context) -> StickView {
        let view = StickView()
        view.robot = robot
        view.control = control
        view.isAccessibilityElement = true
        view.accessibilityIdentifier = control.rawValue
        if control.isStep {
            view.accessibilityLabel = control == .stepLeft ? "Sidestep left" : "Sidestep right"
            view.accessibilityHint = "Hold to sidestep. Lift to stop."
        }
        return view
    }

    func updateUIView(_ view: StickView, context: Context) {
        view.travel = travel
        if control.isArm {
            view.accessibilityLabel = control == .leftArm ? "Left arm joystick" : "Right arm joystick"
            view.accessibilityHint = robot.armReach
                ? "Drag out to lift, in to lower, up to reach forward or down to swing back. Release to hold."
                : "Drag out to lift or in to lower. Release to hold."
        } else if control == .joystick {
            view.accessibilityLabel = robot.mode == .head ? "Head joystick" : "Walk joystick"
            view.accessibilityHint = robot.mode == .head ? "Drag to look around. Lift to center the head."
                : "Drag up or down to walk, left or right to turn. Lift to stop."
        }
        view.isEnabled = robot.enabled(control)
        view.accessibilityTraits = control.isStep ? [.button, .allowsDirectInteraction] : .allowsDirectInteraction
        if !view.isEnabled { view.accessibilityTraits.insert(.notEnabled) }
    }

    final class StickView: UIControl {
        weak var robot: Remote?
        var control: StickControl = .joystick
        var travel: CGFloat = 1
        private var origin = CGPoint.zero

        override func beginTracking(_ touch: UITouch, with event: UIEvent?) -> Bool {
            let point = touch.location(in: self)
            // Measure from touch-down so even a tap near the rim cannot start motion.
            if !control.isStep && hypot(point.x - bounds.midX, point.y - bounds.midY) > bounds.width / 2 {
                return false
            }
            // A status message can resize the dashboard under a stationary finger.
            origin = touch.location(in: nil)
            return robot?.beginControl(control) == true
        }

        override func continueTracking(_ touch: UITouch, with event: UIEvent?) -> Bool {
            if control.isStep {
                if bounds.contains(touch.location(in: self)) { return true }
                release()
                return false
            }
            let point = touch.location(in: nil)
            robot?.drag(control, x: (point.x - origin.x) / travel, y: (point.y - origin.y) / travel)
            return true
        }

        private func release() {
            robot?.release(control)
        }

        override func endTracking(_ touch: UITouch?, with event: UIEvent?) { release() }
        override func cancelTracking(with event: UIEvent?) { release() }
    }
}
