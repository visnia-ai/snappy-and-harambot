import SwiftUI

enum JoystickMode: String, CaseIterable {
    case walk = "Walk", head = "Head", arms = "Arms"
}

struct JoystickPanel: View {
    let robot: Remote
    let width: CGFloat
    let side: CGFloat

    var body: some View {
        VStack(spacing: 8) {
            Picker("Joystick mode", selection: Binding(get: { robot.mode }, set: robot.setMode)) {
                ForEach(JoystickMode.allCases, id: \.self) { mode in
                    Text(mode.rawValue).tag(mode)
                }
            }
            .pickerStyle(.segmented)
            .frame(maxWidth: .infinity)
            .disabled(!robot.canSwitchMode)
            .accessibilityIdentifier("joystickMode")

            if robot.mode == .arms {
                let armSide = min(side, (width - 16) / 2)
                HStack(spacing: 16) {
                    JoystickPad(robot: robot, position: robot.leftArm, side: armSide)
                    JoystickPad(robot: robot, position: robot.rightArm, side: armSide)
                }
                .accessibilityElement(children: .contain)
                .accessibilityIdentifier("armJoysticks")
                .frame(height: side)
            } else {
                WalkJoystick(robot: robot, side: side)
            }
        }
    }
}
