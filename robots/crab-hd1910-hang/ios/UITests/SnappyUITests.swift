import XCTest

final class SnappyUITests: XCTestCase {
    func testFilmStairs() throws {
        #if targetEnvironment(simulator)
        let app = XCUIApplication()
        app.launchArguments = ["-simulatedPi", "-filmFixture"]
        app.launch()
        let slider = app.buttons["armSlider"]
        XCTAssertTrue(slider.waitForExistence(timeout:10))
        slider.coordinate(withNormalizedOffset:CGVector(dx:0.08,dy:0.5))
            .press(forDuration:0.1,thenDragTo:slider.coordinate(withNormalizedOffset:CGVector(dx:0.96,dy:0.5)))
        XCTAssertTrue(app.buttons["stop"].waitForExistence(timeout:4))
        app.buttons["choosePolicy"].tap()
        app.buttons["stairs"].tap()
        app.buttons["filmStairs"].tap()
        let run = app.buttons["filmPolicy"]
        XCTAssertTrue(run.waitForExistence(timeout:6))
        app.buttons["filmTakes"].tap()
        XCTAssertTrue(app.navigationBars["Takes"].waitForExistence(timeout:4))
        app.buttons["Done"].tap()
        XCTAssertFalse(app.buttons["recordTake"].exists)
        XCTAssertTrue(run.label.contains("Find edge"))
        run.tap()
        XCTAssertTrue(app.staticTexts["Climbing from edge"].waitForExistence(timeout:10))
        XCTAssertTrue(run.waitForExistence(timeout:12))
        app.buttons["Walk in"].tap()
        XCTAssertTrue(run.label.contains("Walk + climb"))
        run.tap()
        XCTAssertTrue(app.staticTexts["Climbing one step"].waitForExistence(timeout:10))
        XCTAssertTrue(run.waitForExistence(timeout:12))
        run.tap()
        XCTAssertTrue(app.buttons["cancelFilmMotion"].waitForExistence(timeout:3))
        app.buttons["cancelFilmMotion"].tap()
        XCTAssertFalse(app.buttons["cancelFilmMotion"].exists)
        app.buttons["recordTake"].tap()
        #endif
    }

    func testStairSequence() throws {
        #if targetEnvironment(simulator)
        let app = XCUIApplication()
        app.launchArguments = ["-simulatedPi", "-filmFixture"]
        app.launch()
        let slider = app.buttons["armSlider"]
        XCTAssertTrue(slider.waitForExistence(timeout:10))
        slider.coordinate(withNormalizedOffset:CGVector(dx:0.08,dy:0.5))
            .press(forDuration:0.1,thenDragTo:slider.coordinate(withNormalizedOffset:CGVector(dx:0.96,dy:0.5)))
        XCTAssertTrue(app.buttons["stop"].waitForExistence(timeout:4))
        app.buttons["choosePolicy"].tap()
        app.buttons["stairs"].tap()
        let advance = app.buttons["stairAdvance"]
        for title in ["Find edge","Climb one","Climbing…"] {
            wait(for:[XCTNSPredicateExpectation(predicate:NSPredicate(format:"label == %@",title),object:advance)],timeout:5)
            if title != "Climbing…" { XCTAssertTrue(advance.isEnabled); advance.tap() }
        }
        XCTAssertFalse(advance.isEnabled)
        XCTAssertTrue(app.buttons["stop"].isHittable)
        app.buttons["stop"].tap()
        #endif
    }

    // Each flip needs a fresh standing pose. The servo fixture cannot simulate a landing.
    func testSingleTapFlips() throws {
        #if targetEnvironment(simulator)
        for title in ["Backflip","Barrel roll"] {
            let app = XCUIApplication()
            app.launchArguments = ["-simulatedPi","-filmFixture"]
            app.launch()
            let slider = app.buttons["armSlider"]
            XCTAssertTrue(slider.waitForExistence(timeout:10))
            slider.coordinate(withNormalizedOffset:CGVector(dx:0.08,dy:0.5))
                .press(forDuration:0.1,thenDragTo:slider.coordinate(withNormalizedOffset:CGVector(dx:0.96,dy:0.5)))
            XCTAssertTrue(app.buttons["stop"].waitForExistence(timeout:4))
            app.buttons["choosePolicy"].tap()
            XCTAssertTrue(app.buttons[title].waitForExistence(timeout:3))
            app.buttons[title].tap()
            XCTAssertTrue(app.staticTexts["Run drive cap 100%"].waitForExistence(timeout:3))
            app.buttons["runPolicy"].tap()
            XCTAssertFalse(app.alerts.firstMatch.exists)
            XCTAssertTrue(app.staticTexts["Policy drive cap 100%"].waitForExistence(timeout:4))
            app.buttons["stop"].tap()
            app.terminate()
        }
        #endif
    }

    func testBatchMenu() throws {
        #if targetEnvironment(simulator)
        let app = XCUIApplication()
        app.launchArguments = ["-simulatedPi"]
        app.launch()
        let slider = app.buttons["armSlider"]
        XCTAssertTrue(slider.waitForExistence(timeout:10))
        let menu = app.buttons["choosePolicy"]
        guard menu.exists, menu.isEnabled else { throw XCTSkip("Use simulated_pi.py --batch") }
        func tap(_ id:String) throws {
            let button = app.buttons[id]
            XCTAssertTrue(button.waitForExistence(timeout:6), id)
            wait(for:[XCTNSPredicateExpectation(predicate:NSPredicate(format:"isEnabled == true"),object:button)],timeout:5)
            button.tap()
        }
        try tap("choosePolicy")
        guard app.buttons["Backflip"].waitForExistence(timeout:3) else { throw XCTSkip("Use simulated_pi.py --batch") }
        for old in ["Claw swing", "Dance", "Swing test", "Dance test", "Rocking dance", "Grasp & carry"] {
            XCTAssertFalse(app.buttons[old].exists, "Deprecated or superseded entry: \(old)")
        }
        let list = XCTAttachment(screenshot:app.screenshot())
        list.name = "Current policies"
        list.lifetime = .keepAlways
        add(list)
        try tap("Backflip")
        slider.coordinate(withNormalizedOffset:CGVector(dx:0.08,dy:0.5))
            .press(forDuration:0.1,thenDragTo:slider.coordinate(withNormalizedOffset:CGVector(dx:0.96,dy:0.5)))
        for title in ["Backflip","Barrel roll","Crab Rave · full"] {
            if title != "Backflip" {
                try tap("choosePolicy")
                if title == "Crab Rave · full" {
                    try tap("Crab Rave")
                    XCTAssertTrue(app.buttons[title].waitForExistence(timeout:4))
                    let clips = XCTAttachment(screenshot:app.screenshot())
                    clips.name = "Crab Rave"
                    clips.lifetime = .keepAlways
                    add(clips)
                }
                try tap(title)
            }
            let percent = title == "Crab Rave · full" ? 51 : 100
            XCTAssertTrue(app.staticTexts["Run drive cap \(percent)%"].waitForExistence(timeout:4))
            XCTAssertTrue(app.buttons["runPolicy"].isEnabled)
        }
        try tap("choosePolicy")
        try tap("Carry · long step")
        XCTAssertTrue(app.staticTexts["Run drive cap 100%"].waitForExistence(timeout:3))
        XCTAssertTrue(app.buttons["graspOffer"].waitForExistence(timeout:3))
        try tap("choosePolicy")
        try tap("Walk")
        XCTAssertTrue(app.staticTexts["Max stick input"].waitForExistence(timeout:3))
        XCTAssertTrue(app.staticTexts["Hold drive cap 30%"].waitForExistence(timeout:3))
        try tap("runPolicy")
        XCTAssertTrue(app.staticTexts["Walk drive cap 100%"].waitForExistence(timeout:5))
        try tap("hold")
        XCTAssertTrue(app.staticTexts["Hold drive cap 30%"].waitForExistence(timeout:4))
        try tap("choosePolicy")
        try tap("Crab Rave")
        try tap("Crab Rave · full")
        try tap("runPolicy")
        XCTAssertFalse(app.alerts.firstMatch.exists)
        try tap("stop")
        XCTAssertTrue(slider.waitForExistence(timeout:4))
        #else
        throw XCTSkip("Simulator only")
        #endif
    }

    func testHandover() throws {
        #if targetEnvironment(simulator)
        let app = XCUIApplication()
        app.launchArguments = ["-simulatedPi"]
        app.launch()
        let slider = app.buttons["armSlider"]
        XCTAssertTrue(slider.waitForExistence(timeout:10))
        let offer = app.buttons["graspOffer"]
        guard offer.waitForExistence(timeout:2) else { throw XCTSkip("Use simulated_pi.py --handover") }
        slider.coordinate(withNormalizedOffset:CGVector(dx:0.08,dy:0.5))
            .press(forDuration:0.1,thenDragTo:slider.coordinate(withNormalizedOffset:CGVector(dx:0.96,dy:0.5)))
        func tap(_ id:String) {
            let b = app.buttons[id]
            XCTAssertTrue(b.waitForExistence(timeout:7))
            wait(for:[XCTNSPredicateExpectation(predicate:NSPredicate(format:"isEnabled == true"),object:b)],timeout:5)
            XCTAssertTrue(b.isHittable)
            b.tap()
        }
        tap("graspOffer")
        tap("grasp-grip")
        tap("grasp-lift")
        let center = app.buttons["grasp-center"]
        XCTAssertTrue(center.waitForExistence(timeout:6))
        let arm = app.buttons["armView"]
        let original = arm.label
        tap("armView")
        XCTAssertNotEqual(arm.label,original)
        tap("carrySpeed")
        XCTAssertTrue(app.buttons["carrySpeed"].label.contains("75%"))
        tap("armView")
        XCTAssertEqual(arm.label,original)
        XCTAssertTrue(app.buttons["stop"].isHittable)
        XCTAssertTrue(app.buttons["hold"].isHittable)
        let shot = XCTAttachment(screenshot:app.screenshot())
        shot.lifetime = .keepAlways
        add(shot)
        tap("grasp-center")
        tap("grasp-present")
        tap("grasp-open")
        tap("grasp-finish")
        tap("stop")
        XCTAssertTrue(slider.waitForExistence(timeout:4))
        #else
        throw XCTSkip("Simulator only")
        #endif
    }

    func testSlideAndStop() throws {
        #if targetEnvironment(simulator)
        let app = XCUIApplication()
        app.launchArguments = ["-simulatedPi"]
        app.launch()
        let slider = app.buttons["armSlider"]
        XCTAssertTrue(slider.waitForExistence(timeout:10))
        let start = slider.coordinate(withNormalizedOffset:CGVector(dx:0.08,dy:0.5))
        start.press(forDuration:0.1,thenDragTo:slider.coordinate(withNormalizedOffset:CGVector(dx:0.45,dy:0.5)))
        XCTAssertFalse(app.buttons["stop"].exists)
        start.press(forDuration:0.1,thenDragTo:slider.coordinate(withNormalizedOffset:CGVector(dx:0.96,dy:0.5)))
        let stop = app.buttons["stop"]
        XCTAssertTrue(stop.waitForExistence(timeout:4))
        stop.tap()
        XCTAssertTrue(slider.waitForExistence(timeout:5))
        #else
        throw XCTSkip("Simulator only")
        #endif
    }
}

extension SnappyUITests {
    func testBackgroundAndLower() throws {
        #if targetEnvironment(simulator)
        let app = XCUIApplication()
        app.launchArguments = ["-simulatedPi"]
        app.launch()
        let slider = app.buttons["armSlider"]
        XCTAssertTrue(slider.waitForExistence(timeout:10))
        slider.coordinate(withNormalizedOffset:CGVector(dx:0.08,dy:0.5))
            .press(forDuration:0.1,thenDragTo:slider.coordinate(withNormalizedOffset:CGVector(dx:0.96,dy:0.5)))
        let lower = app.buttons["lower"]
        wait(for:[XCTNSPredicateExpectation(predicate:NSPredicate(format:"isEnabled == true"),object:lower)],timeout:6)
        XCUIDevice.shared.press(.home)
        app.activate()
        let holding = XCTNSPredicateExpectation(predicate:NSPredicate(format:"label == 'Holding · torque on'"),
                                                 object:app.staticTexts["status"])
        wait(for:[holding],timeout:8)
        XCTAssertFalse(slider.exists)
        XCTAssertTrue(app.buttons["hold"].isEnabled)
        XCTAssertTrue(lower.isEnabled)
        app.buttons["film"].tap()
        let filmLower = app.buttons["filmLower"]
        XCTAssertTrue(filmLower.waitForExistence(timeout:4))
        XCTAssertTrue(filmLower.isEnabled)
        app.buttons["Close Film"].tap()
        lower.tap()
        XCTAssertTrue(app.buttons["stop"].isEnabled)
        XCTAssertFalse(lower.isEnabled)
        XCTAssertTrue(slider.waitForExistence(timeout:7))
        #else
        throw XCTSkip("Simulator only")
        #endif
    }
}
