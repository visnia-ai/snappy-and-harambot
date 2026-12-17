import XCTest

#if targetEnvironment(simulator)
final class HarambotUITests: XCTestCase {
    private func keep(_ screenshot: XCUIScreenshot, name: String) async {
        let attachment = XCTAttachment(screenshot: screenshot)
        attachment.name = name
        attachment.lifetime = .keepAlways
        add(attachment)
    }

    @MainActor
    func testAIMode() async throws {
        continueAfterFailure = false
        let app = XCUIApplication()
        app.launchArguments = ["-simulatedVoice"]
        app.launch()
        func fixture(_ path: String) async throws -> Data {
            try await URLSession.shared.data(from: URL(string: "http://127.0.0.1:18770/\(path)")!).0
        }
        let code = try await fixture("fixture")
        let macCode = try await fixture("mac")
        app.buttons["Connection settings"].tap()
        if app.buttons["Disconnect"].exists {
            app.buttons["Disconnect"].tap()
            app.buttons["Connection settings"].tap()
        }
        func fill(_ id: String, _ value: String, clear: Bool = false) {
            let field = app.textFields[id]
            field.tap()
            if clear, let old = field.value as? String {
                field.typeText(String(repeating: XCUIKeyboardKey.delete.rawValue, count: old.count))
            }
            field.typeText(value)
        }
        fill("host", "127.0.0.1", clear: true)
        fill("code", String(decoding: code, as: UTF8.self))
        app.buttons["pair"].tap()
        XCTAssertTrue(app.staticTexts["Connected"].waitForExistence(timeout: 10))
        app.buttons["Connection settings"].tap()
        app.buttons["macSettings"].tap()
        fill("macHost", "127.0.0.1", clear: true)
        fill("macCode", String(decoding: macCode, as: UTF8.self))
        app.buttons["pairMac"].tap()
        XCTAssertTrue(app.buttons["macSettings"].wait(for: \.isHittable, toEqual: true, timeout: 5))
        app.buttons["Done"].tap()
        app.buttons["startAI"].tap()
        let status = app.staticTexts["aiStatus"]
        XCTAssertTrue(status.wait(for: \.label, toEqual: "Verified front", timeout: 12))
        XCTAssertTrue(app.buttons["armSlider"].exists)
        XCTAssertFalse(app.switches["allowTurns"].exists)
        app.buttons["endAI"].tap()
        let slider = app.buttons["armSlider"]
        slider.coordinate(withNormalizedOffset: CGVector(dx: 0.08, dy: 0.5))
            .press(forDuration: 0.1, thenDragTo: slider.coordinate(withNormalizedOffset: CGVector(dx: 1.0, dy: 0.5)))
        XCTAssertTrue(app.buttons["run"].wait(for: \.isEnabled, toEqual: true, timeout: 5))
        // Obstacle avoidance sits under Run, and AI mode takes over with it off (testObstacleAvoidance drives it).
        let avoidance = app.buttons["avoidance"]
        XCTAssertGreaterThanOrEqual(avoidance.frame.minY, app.buttons["run"].frame.maxY - 1)
        avoidance.tap()
        let on = app.buttons.matching(NSPredicate(format: "identifier == 'avoidance' AND value BEGINSWITH 'On'"))
        XCTAssertTrue(on.firstMatch.waitForExistence(timeout: 10))
        avoidance.tap()
        XCTAssertEqual(avoidance.value as? String, "Off")
        app.buttons["startAI"].tap()
        XCTAssertTrue(status.wait(for: \.label, toEqual: "Verified left", timeout: 12))
        XCTAssertFalse(app.switches["allowTurns"].exists)
        XCTAssertTrue(app.buttons["motion"].isHittable)
        XCTAssertFalse(app.buttons["run"].exists)
        app.buttons["showMap"].tap()
        let view = app.buttons["view-left"]
        XCTAssertTrue(view.waitForExistence(timeout: 2))
        XCTAssertEqual(view.label, "Yellow dot")
        await keep(app.screenshot(), name: "AI room views")
        let height = view.frame.height
        view.tap()
        XCTAssertGreaterThan(view.frame.height, height)
        let poses = try await fixture("poses")
        let samples = try JSONDecoder().decode([[Double]].self, from: poses)
        XCTAssertTrue(samples.contains { $0[2] == 0.85 })
        XCTAssertEqual(samples.last?[2], 0)
        app.buttons["showMap"].tap()
        // Watch the controller while turning. Repeated XCTest hierarchy snapshots can stall
        // the simulator's UI thread longer than the Pi's contact timeout.
        let deadline = ContinuousClock.now + .seconds(26)
        var speeds: [[Double]] = []
        repeat {
            let walks = try await fixture("walks")
            speeds = try JSONDecoder().decode([[Double]].self, from: walks)
            if speeds.filter({ $0.isEmpty }).count >= 11 { break }
            try await Task.sleep(for: .milliseconds(300))
        } while ContinuousClock.now < deadline
        let turns = speeds.split(whereSeparator: { $0.isEmpty })
        XCTAssertEqual(turns.count, 11)
        for (index, turn) in turns.enumerated() {
            XCTAssertTrue(turn.allSatisfy { $0[0] == 0 && $0[1] == 0 })
            XCTAssertEqual(try XCTUnwrap(turn.last)[2], index.isMultiple(of: 2) ? 0.45 : -0.45, accuracy: 0.01)
        }
        XCTAssertEqual(speeds.last, [])
        XCTAssertTrue(app.buttons["confirmAI"].waitForExistence(timeout: 5))
        XCTAssertEqual(app.staticTexts["status"].label, "Stand")
        app.buttons["confirmAI"].tap()
        XCTAssertTrue(status.wait(for: \.label, toEqual: "Verified wave", timeout: 4))
        XCTAssertEqual(app.staticTexts["status"].label, "Wave")
        app.buttons["motion"].tap()
        XCTAssertTrue(app.staticTexts["status"].wait(for: \.label, toEqual: "Connected", timeout: 6))
        XCTAssertFalse(app.staticTexts["Torque off."].exists)
        XCTAssertFalse(app.buttons["endAI"].exists)
        app.buttons["Connection settings"].tap()
        app.buttons["Disconnect"].tap()
        app.buttons["Connection settings"].tap()
        app.buttons["Forget this pairing"].tap()
    }

    /// The obstacle view from the camera to the walk command: the simulated Pi shows pictures rendered from the
    /// robot's own camera and the app reads them with Vision. The simulator runs only Vision's person request (the
    /// object request needs hardware it lacks), so the box is not outlined here: Tests/ObstacleAvoidanceTests.swift
    /// reads the same pictures with both requests on the Mac. The walk command stays the stick's own: since
    /// 2026-12-15 the view only shows.
    @MainActor
    func testObstacleAvoidance() async throws {
        continueAfterFailure = false
        func fixture(_ path: String) async throws -> Data {
            try await URLSession.shared.data(from: URL(string: "http://127.0.0.1:18770/\(path)")!).0
        }
        func walks() async throws -> [[Double]] {
            try JSONDecoder().decode([[Double]].self, from: try await fixture("walks"))
        }
        let code = String(decoding: try await fixture("fixture"), as: UTF8.self)
        _ = try await fixture("scene/box_centre")
        let app = XCUIApplication()
        app.launch()
        app.buttons["Connection settings"].tap()
        if app.buttons["Disconnect"].exists {
            app.buttons["Disconnect"].tap()
            app.buttons["Connection settings"].tap()
        }
        // A run that failed part-way leaves its pairing behind.
        if app.buttons["Forget this pairing"].exists { app.buttons["Forget this pairing"].tap() }
        let host = app.textFields["host"]
        if !host.waitForExistence(timeout: 2) { app.buttons["Connection settings"].tap() }
        host.tap()
        let original = try XCTUnwrap(host.value as? String)
        host.typeText(String(repeating: XCUIKeyboardKey.delete.rawValue, count: original.count) + "127.0.0.1")
        let input = app.textFields["code"]
        input.tap()
        input.typeText(code)
        app.buttons["pair"].tap()
        XCTAssertTrue(app.staticTexts["Connected"].waitForExistence(timeout: 10))
        let slider = app.buttons["armSlider"]
        slider.coordinate(withNormalizedOffset: CGVector(dx: 0.08, dy: 0.5))
            .press(forDuration: 0.1, thenDragTo: slider.coordinate(withNormalizedOffset: CGVector(dx: 1.0, dy: 0.5)))
        XCTAssertTrue(app.buttons["run"].wait(for: \.isEnabled, toEqual: true, timeout: 8))

        // A box 0.6 m ahead: read, and in the simulator not outlined (no person in it).
        let avoidance = app.buttons["avoidance"]
        avoidance.tap()
        let outlines = app.descendants(matching: .any).matching(identifier: "obstacleOutlines")
        func shows(_ value: String) -> Bool {
            outlines.matching(NSPredicate(format: "value == %@", value)).firstMatch.waitForExistence(timeout: 30)
        }
        XCTAssertTrue(shows("0 outlined"))
        let read = app.buttons.matching(NSPredicate(format: "identifier == 'avoidance' AND value == 'On, Nothing outlined'"))
        XCTAssertTrue(read.firstMatch.waitForExistence(timeout: 5), "\(avoidance.value ?? "")")
        await keep(app.screenshot(), name: "Obstacle view")

        // The stick held straight forward walks straight on at the stick's own speed: the box changes nothing.
        let pad = app.descendants(matching: .any)["joystick"].firstMatch
        let center = pad.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.5))
        center.press(forDuration: 0.12, thenDragTo: center.withOffset(CGVector(dx: 0, dy: -60)),
                     withVelocity: .slow, thenHoldForDuration: 2)
        // Released, the Pi eases a walk of 0.06 m/s or more to a stop over up to 0.42 s before the plain stop.
        var walked = try await walks()
        for _ in 0..<20 where walked.last != [] {
            try await Task.sleep(for: .milliseconds(100))
            walked = try await walks()
        }
        let ahead = walked.filter { !$0.isEmpty }
        XCTAssertFalse(ahead.isEmpty)
        // Forward and lateral speeds in m/s, then yaw in rad/s: no turn, and faster than the 0.158 m/s the old obstacle
        // cap allowed (this drag gives 0.225 m/s of the walk's 0.25).
        XCTAssertTrue(ahead.allSatisfy { $0[1] == 0 && $0[2] == 0 }, "\(ahead)")
        XCTAssertGreaterThan(try XCTUnwrap(ahead.map { $0[0] }.max()), 0.2)
        XCTAssertEqual(walked.last, [])

        // Open floor: nothing outlined either.
        _ = try await fixture("scene/open_wood")
        XCTAssertTrue(shows("0 outlined"))
        XCTAssertTrue(read.firstMatch.waitForExistence(timeout: 5))

        avoidance.tap()
        XCTAssertEqual(avoidance.value as? String, "Off")
        XCTAssertFalse(outlines.firstMatch.exists)
        app.buttons["motion"].tap()
        XCTAssertTrue(app.staticTexts["status"].wait(for: \.label, toEqual: "Connected", timeout: 6))
        XCTAssertFalse(app.staticTexts["Torque off."].exists)
        app.buttons["Connection settings"].tap()
        app.buttons["Disconnect"].tap()
        app.buttons["Connection settings"].tap()
        app.buttons["Forget this pairing"].tap()
    }

    @MainActor
    func testRemote() async throws {
        continueAfterFailure = false
        let fixture = URL(string: "http://127.0.0.1:18770/fixture")!
        let (data, _) = try await URLSession.shared.data(from: fixture)
        let code = try XCTUnwrap(String(data: data, encoding: .utf8))
        let app = XCUIApplication()
        app.launch()
        app.buttons["Connection settings"].tap()
        // A previous interrupted run can reconnect to this fixture before the sheet opens.
        if app.buttons["Disconnect"].exists {
            app.buttons["Disconnect"].tap()
            app.buttons["Connection settings"].tap()
        }
        let host = app.textFields["host"]
        host.tap()
        let original = try XCTUnwrap(host.value as? String)
        host.typeText(String(repeating: XCUIKeyboardKey.delete.rawValue, count: original.count) + "127.0.0.1")
        XCTAssertEqual(host.value as? String, "127.0.0.1")
        let input = app.textFields["code"]
        input.tap()
        input.typeText(code)
        app.buttons["pair"].tap()
        XCTAssertTrue(app.staticTexts["Connected"].waitForExistence(timeout: 10))
        let battery = app.descendants(matching: .any).matching(identifier: "robotBattery")
        func showsBattery(_ value: String) -> Bool {
            battery.matching(NSPredicate(format: "value == %@", value)).firstMatch.waitForExistence(timeout: 4)
        }
        XCTAssertTrue(showsBattery("Idle estimate 80%"))
        let drop = URL(string: "http://127.0.0.1:18770/close-control")!
        _ = try await URLSession.shared.data(from: drop)
        let connection = app.staticTexts["status"]
        XCTAssertTrue(connection.wait(for: \.label, toEqual: "Connecting…", timeout: 2))
        XCTAssertFalse(app.staticTexts["Connection closed."].exists)
        XCTAssertTrue(connection.wait(for: \.label, toEqual: "Connected", timeout: 10))
        XCTAssertTrue(showsBattery("Idle estimate 80%"))
        XCTAssertFalse(app.staticTexts.matching(NSPredicate(format: "label CONTAINS %@", "%")).firstMatch.exists)
        await keep(battery.firstMatch.screenshot(), name: "Battery green")
        XCTAssertFalse(app.buttons["run"].isEnabled)
        XCTAssertTrue(app.buttons["cameraStart"].wait(for: \.isHittable, toEqual: true, timeout: 5))
        app.buttons["cameraStart"].tap()
        XCTAssertTrue(app.images["Live camera feed"].waitForExistence(timeout: 12))
        // A tap or a half slide must not enable motion; only a full slide does.
        let slider = app.buttons["armSlider"]
        let left = app.buttons["stepLeft"]
        let right = app.buttons["stepRight"]
        let mode = app.segmentedControls["joystickMode"]
        let leftArm = app.descendants(matching: .any)["leftArm"].firstMatch
        let rightArm = app.descendants(matching: .any)["rightArm"].firstMatch
        XCTAssertFalse(mode.isEnabled)
        XCTAssertFalse(app.sliders["leftArm"].exists)
        XCTAssertFalse(app.sliders["rightArm"].exists)
        XCTAssertFalse(leftArm.exists)
        XCTAssertFalse(rightArm.exists)
        XCTAssertFalse(left.isEnabled)
        XCTAssertFalse(right.isEnabled)
        let knob = slider.coordinate(withNormalizedOffset: CGVector(dx: 0.08, dy: 0.5))
        slider.tap()
        knob.press(forDuration: 0.1, thenDragTo: slider.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.5)))
        XCTAssertTrue(slider.exists)
        await keep(app.screenshot(), name: "Slide to enable")
        XCTAssertFalse(app.buttons["run"].isEnabled)
        knob.press(forDuration: 0.1, thenDragTo: slider.coordinate(withNormalizedOffset: CGVector(dx: 1.0, dy: 0.5)))
        XCTAssertTrue(app.buttons["run"].wait(for: \.isEnabled, toEqual: true, timeout: 5))
        XCTAssertFalse(app.buttons["shutdown"].isEnabled)
        XCTAssertTrue(showsBattery("Idle estimate 80%, 7.2 V"))
        await keep(app.screenshot(), name: "Connected")
        let pad = app.descendants(matching: .any)["joystick"].firstMatch
        XCTAssertTrue(pad.isEnabled)
        XCTAssertTrue(left.isEnabled)
        XCTAssertTrue(right.isEnabled)
        XCTAssertLessThan(left.frame.maxX, pad.frame.minX)
        XCTAssertGreaterThan(right.frame.minX, pad.frame.maxX)
        XCTAssertEqual(left.frame.midY, pad.frame.midY, accuracy: 1)
        XCTAssertEqual(right.frame.midY, pad.frame.midY, accuracy: 1)
        XCTAssertGreaterThanOrEqual(min(left.frame.width, right.frame.width), 44)
        XCTAssertLessThan(mode.frame.maxY, pad.frame.minY)
        func poseSamples() async throws -> [[Double]] {
            let (data, _) = try await URLSession.shared.data(from: URL(string: "http://127.0.0.1:18770/poses")!)
            return try JSONDecoder().decode([[Double]].self, from: data)
        }
        func drag(_ x: CGFloat, _ y: CGFloat, on stick: XCUIElement = pad) {
            let center = stick.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.5))
            let distance = stick.frame.width * 0.335
            let end = center.withOffset(CGVector(dx: x * distance, dy: y * distance))
            center.press(forDuration: 0.1, thenDragTo: end, withVelocity: .slow, thenHoldForDuration: 0.45)
        }
        mode.buttons["Arms"].tap()
        XCTAssertEqual(mode.frame.minX, app.buttons["motion"].frame.minX, accuracy: 2)
        XCTAssertEqual(mode.frame.maxX, app.buttons["motion"].frame.maxX, accuracy: 2)
        XCTAssertFalse(app.staticTexts.matching(NSPredicate(format: "label BEGINSWITH 'Drag out to lift'")).firstMatch.exists)
        XCTAssertTrue(leftArm.isHittable)
        XCTAssertTrue(rightArm.isHittable)
        XCTAssertEqual(leftArm.label, "Left arm joystick")
        XCTAssertEqual(rightArm.label, "Right arm joystick")
        XCTAssertLessThan(leftArm.frame.maxX, rightArm.frame.minX)
        XCTAssertEqual(leftArm.frame.width, rightArm.frame.width, accuracy: 1)
        XCTAssertEqual(leftArm.frame.width, leftArm.frame.height, accuracy: 1)
        XCTAssertFalse(pad.exists)
        XCTAssertFalse(left.exists)
        XCTAssertFalse(right.exists)
        await keep(app.screenshot(), name: "Arms controls")
        // A tap, a tiny drag and an inward drag at rest must not change the pose.
        leftArm.coordinate(withNormalizedOffset: CGVector(dx: 0.2, dy: 0.5)).tap()
        drag(0, -0.05, on: leftArm)
        drag(-0.5, 0, on: rightArm)
        let atRest = try await poseSamples()
        XCTAssertTrue(atRest.isEmpty)
        drag(-1.1, 0, on: leftArm)
        let first = try await poseSamples()
        XCTAssertEqual(first.last, [1, 0, 0, 0, 0, 0])
        XCTAssertTrue(first.allSatisfy { $0.dropFirst().allSatisfy { $0 == 0 } })
        // Releasing one stick holds its pose. The next drag starts from that pose.
        drag(0.55, -0.65, on: leftArm)
        let reach = try await poseSamples()
        let lifted = try XCTUnwrap(reach.last)
        XCTAssertEqual(lifted[0], 0.375, accuracy: 0.05)
        XCTAssertEqual(lifted[4], 0.60, accuracy: 0.05)
        drag(0.6, 0.6, on: rightArm)
        await keep(app.screenshot(), name: "Independent arm positions")
        let both = try await poseSamples()
        let held = try XCTUnwrap(both.last)
        XCTAssertEqual(held[0], lifted[0])
        XCTAssertEqual(held[4], lifted[4])
        XCTAssertEqual(held[1], 0.55, accuracy: 0.05)
        XCTAssertEqual(held[5], -0.55, accuracy: 0.05)
        XCTAssertTrue(both.allSatisfy { $0[2] == 0 && $0[3] == 0 })
        XCTAssertEqual(app.staticTexts["status"].label, "Stand")
        mode.buttons["Head"].tap()
        XCTAssertEqual(pad.label, "Head joystick")
        XCTAssertFalse(left.isHittable)
        XCTAssertFalse(right.isHittable)
        await keep(app.screenshot(), name: "Head controls")
        drag(-1.1, 0)
        drag(0, -1.1)
        drag(0.8, 0.8)
        let looks = try await poseSamples()
        XCTAssertTrue(looks.contains { $0[2] > 0.95 && $0[3] == 0 })
        XCTAssertTrue(looks.contains { $0[2] == 0 && $0[3] < -0.95 })
        XCTAssertTrue(looks.contains { $0[2] < -0.5 && $0[3] > 0.5 })
        XCTAssertEqual(looks.last, both.last)
        XCTAssertEqual(app.staticTexts["status"].label, "Stand")
        mode.buttons["Walk"].tap()
        XCTAssertEqual(pad.label, "Walk joystick")
        // A tap near the edge and a small movement inside the dead zone must not send motion.
        pad.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.1)).tap()
        drag(0.04, 0)
        drag(0, -0.48)
        // The Pi now eases forward releases through the stride before enabling the pose controls.
        XCTAssertTrue(mode.wait(for: \.isEnabled, toEqual: true, timeout: 3))
        let reset = try await poseSamples()
        XCTAssertEqual(reset.last, [0, 0, 0, 0, 0, 0])
        mode.buttons["Arms"].tap()
        drag(0, -1.1, on: rightArm)
        let afterWalk = try await poseSamples()
        XCTAssertEqual(afterWalk.last, [0, 0, 0, 0, 0, 1])
        drag(0, 1.05, on: rightArm)
        let lowered = try await poseSamples()
        XCTAssertEqual(lowered.last, [0, 0, 0, 0, 0, 0])
        // Rotate two touches across the pads. Both arms should swing in opposite directions.
        app.otherElements["armJoysticks"].rotate(.pi / 4, withVelocity: 1)
        let simultaneous = try await poseSamples()
        XCTAssertTrue(simultaneous.dropFirst(lowered.count).contains { $0[4] * $0[5] < 0 })
        mode.buttons["Walk"].tap()
        drag(0, -1.15)
        XCTAssertTrue(mode.wait(for: \.isEnabled, toEqual: true, timeout: 3))
        drag(-0.56, 0.06)
        drag(-1.1, 0)
        drag(1.1, 0)
        drag(0, 1.1)
        drag(0.8, -0.8)
        XCTAssertTrue(mode.wait(for: \.isEnabled, toEqual: true, timeout: 3))
        left.press(forDuration: 0.45)
        right.press(forDuration: 0.45)
        XCTAssertTrue(app.staticTexts["status"].wait(for: \.label, toEqual: "Stand", timeout: 3))
        app.descendants(matching: .any)["policy"].firstMatch.tap()
        app.buttons["All fours"].tap()
        app.buttons["run"].tap()
        XCTAssertTrue(app.staticTexts["status"].wait(for: \.label, toEqual: "All fours", timeout: 3))
        XCTAssertFalse(mode.isEnabled)
        XCTAssertFalse(leftArm.exists)
        XCTAssertFalse(rightArm.exists)
        XCTAssertTrue(pad.isEnabled)
        XCTAssertTrue(left.isEnabled)
        drag(0, -1.15)
        left.press(forDuration: 0.45)
        XCTAssertEqual(app.staticTexts["status"].label, "All fours")
        app.buttons["run"].tap()  // Stand is selected after entering All fours.
        XCTAssertTrue(app.staticTexts["status"].wait(for: \.label, toEqual: "Stand", timeout: 3))
        XCTAssertTrue(mode.isEnabled)
        let (walks, _) = try await URLSession.shared.data(from: URL(string: "http://127.0.0.1:18770/walks")!)
        let samples = try JSONDecoder().decode([[Double]].self, from: walks)
        XCTAssertTrue(try XCTUnwrap(samples.last).isEmpty)
        let strokes = samples.split(whereSeparator: { $0.isEmpty })
        // Forward and lateral speeds in m/s, followed by yaw in rad/s.
        let upright = [(0.114, 0.0, 0.0), (0.25, 0.0, 0.0), (0.0, 0.0, 0.30),
                       (0.0, 0.0, 0.60), (0.0, 0.0, -0.60), (-0.10, 0.0, 0.0),
                       (0.173, 0.0, -0.40), (0.0, 0.08, 0.0), (0.0, -0.08, 0.0)]
        let targets = upright + [(0.20, 0.0, 0.0), (0.0, 0.05, 0.0)]
        XCTAssertEqual(strokes.count, targets.count)
        for (index, (stroke, target)) in zip(strokes, targets).enumerated() {
            let last = try XCTUnwrap(stroke.last)
            // Upright forward strokes include a braking tail. Check full speed and the subsequent slowdown.
            let brakes = index < upright.count && target.0 > 0
            let full = try XCTUnwrap(brakes ? stroke.max { $0[0] < $1[0] } : stroke.last)
            if brakes { XCTAssertLessThan(last[0], full[0]) }
            XCTAssertEqual(full[0], target.0, accuracy: 0.005)
            XCTAssertEqual(full[1], target.1, accuracy: 0.001)
            XCTAssertEqual(full[2], target.2, accuracy: 0.01)
            if target.1 == 0 { XCTAssertTrue(stroke.allSatisfy { $0[1] == 0 }) }
            if target.0 == 0 { XCTAssertTrue(stroke.allSatisfy { $0[0] == 0 }) }
            if target.2 == 0 { XCTAssertTrue(stroke.allSatisfy { $0[2] == 0 }) }
        }
        app.descendants(matching: .any)["policy"].firstMatch.tap()
        app.buttons["Wave"].tap()
        app.buttons["run"].tap()
        XCTAssertTrue(app.staticTexts["status"].wait(for: \.label, toEqual: "Wave", timeout: 3))
        XCTAssertFalse(leftArm.exists)
        XCTAssertFalse(rightArm.exists)
        XCTAssertFalse(mode.isEnabled)
        XCTAssertFalse(pad.isEnabled)
        XCTAssertFalse(app.buttons["run"].isEnabled)
        XCTAssertTrue(app.staticTexts["status"].wait(for: \.label, toEqual: "Stand", timeout: 7))
        XCTAssertTrue(pad.isEnabled)
        XCTAssertTrue(mode.isEnabled)
        app.descendants(matching: .any)["policy"].firstMatch.tap()
        app.buttons["Dance"].tap()
        mode.buttons["Arms"].tap()
        drag(0.7, 0, on: rightArm)
        app.buttons["run"].tap()
        XCTAssertTrue(app.staticTexts["Dance accepted."].waitForExistence(timeout: 4))
        XCTAssertFalse(leftArm.exists)
        XCTAssertFalse(rightArm.exists)
        XCTAssertFalse(pad.isEnabled)
        XCTAssertFalse(left.isEnabled)
        XCTAssertFalse(right.isEnabled)
        app.buttons["motion"].tap()
        XCTAssertTrue(app.staticTexts["status"].wait(for: \.label, toEqual: "Connected", timeout: 6))
        XCTAssertFalse(app.staticTexts["Torque off."].exists)
        for (decivolts, percent, color) in [(70, 20, "orange"), (68, 10, "red")] {
            let url = URL(string: "http://127.0.0.1:18770/voltage/\(decivolts)")!
            _ = try await URLSession.shared.data(from: url)
            XCTAssertTrue(showsBattery("Idle estimate \(percent)%"))
            await keep(battery.firstMatch.screenshot(), name: "Battery \(color)")
        }
        app.buttons["Connection settings"].tap()
        let usage = app.descendants(matching: .any)["chargeUsed"].firstMatch
        XCTAssertTrue(usage.waitForExistence(timeout: 3))
        XCTAssertEqual(usage.value as? String, "From 80% to 10%")
        await keep(app.screenshot(), name: "Battery usage")
        app.descendants(matching: .any)["powerSource"].firstMatch.tap()
        app.buttons["Bench supply"].tap()
        XCTAssertFalse(usage.exists)
        app.buttons["Done"].tap()
        XCTAssertTrue(showsBattery("6.8 V"))
        app.buttons["shutdown"].tap()
        app.alerts.buttons["Cancel"].firstMatch.tap()
        XCTAssertTrue(app.images["Live camera feed"].exists)
        app.buttons["shutdown"].tap()
        app.alerts.buttons["confirmShutdown"].firstMatch.tap()
        XCTAssertTrue(app.staticTexts["Pi shutdown scheduled."].waitForExistence(timeout: 4))
        XCTAssertFalse(battery.firstMatch.exists)
        XCTAssertFalse(app.buttons["shutdown"].isEnabled)
        app.buttons["Connection settings"].tap()
        app.buttons["Forget this pairing"].tap()
        XCTAssertTrue(app.staticTexts["Not paired"].waitForExistence(timeout: 3))
        XCTAssertFalse(app.staticTexts["Policy"].exists)
        XCTAssertEqual(app.buttons["policy"].label, "Select policy")
        XCTAssertFalse(app.staticTexts["Pi shutdown scheduled."].exists)
        await keep(app.screenshot(), name: "Unpaired")
    }
}
#endif
