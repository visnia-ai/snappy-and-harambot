import XCTest

final class FilmUITests: XCTestCase {
    func testSavedTake() throws {
        #if targetEnvironment(simulator)
        // Seed a short Snappy-Export-test-<uuid>.mov in simulator Documents
        // and grant add-only Photos access on the simulator before this test.
        let app = XCUIApplication()
        app.launchArguments = ["-simulatedPi"]
        app.launch()
        XCTAssertTrue(app.buttons["film"].waitForExistence(timeout: 10))
        app.buttons["film"].tap()
        XCTAssertTrue(app.buttons["Race · Snappy + Harambot"].waitForExistence(timeout: 8))
        app.buttons["Race · Snappy + Harambot"].tap()
        XCTAssertTrue(app.buttons["Saved"].waitForExistence(timeout: 6))
        app.buttons["Saved"].tap()
        guard app.staticTexts["Export test"].waitForExistence(timeout: 4) else {
            throw XCTSkip("Seed the synthetic movie in the simulator first")
        }
        let share = app.buttons["shareTake"].firstMatch
        let save = app.buttons["saveTake"].firstMatch
        XCTAssertTrue(share.isEnabled && share.isHittable)
        XCTAssertTrue(save.isEnabled && save.isHittable)
        XCTAssertTrue(app.buttons["saveToday"].isEnabled)
        save.tap()
        XCTAssertTrue(app.staticTexts["Saved to Photos"].firstMatch.waitForExistence(timeout: 10))
        XCTAssertTrue(share.isEnabled)
        share.tap()
        XCTAssertTrue(app.otherElements["ActivityListView"].waitForExistence(timeout: 5)
                      || app.staticTexts["Save Video"].firstMatch.exists || app.buttons["Copy"].firstMatch.exists)
        #else
        throw XCTSkip("Simulator only")
        #endif
    }

    func testCakeCarry() throws {
        #if targetEnvironment(simulator)
        // Run with simulated_pi.py --batch pointing to just the long-step Carry export.
        let app = XCUIApplication()
        app.launchArguments = ["-simulatedPi"]
        app.launch()
        defer { if app.buttons["stop"].exists { app.buttons["stop"].tap() } }
        func tap(_ id: String) throws {
            let b = app.buttons[id]
            XCTAssertTrue(b.waitForExistence(timeout:8), id)
            wait(for:[XCTNSPredicateExpectation(predicate:NSPredicate(format:"isEnabled == true"),object:b)],timeout:5)
            XCTAssertTrue(b.isHittable,id)
            b.tap()
        }
        let slider = app.buttons["armSlider"]
        XCTAssertTrue(slider.waitForExistence(timeout:10))
        guard app.buttons["graspOffer"].waitForExistence(timeout:2) else {
            throw XCTSkip("Use --batch with Carry · long step as the only policy")
        }
        slider.coordinate(withNormalizedOffset:CGVector(dx:0.08,dy:0.5))
            .press(forDuration:0.1,thenDragTo:slider.coordinate(withNormalizedOffset:CGVector(dx:0.96,dy:0.5)))
        try tap("graspOffer")
        XCTAssertTrue(app.buttons["grasp-grip"].waitForExistence(timeout:7))
        XCTAssertFalse(app.buttons["film"].isEnabled)
        for id in ["grasp-grip","grasp-lift","film"] { try tap(id) }
        XCTAssertTrue(app.buttons["Timed take"].isSelected)
        XCTAssertFalse(app.buttons["filmPolicy"].isEnabled)
        for shot in ["01 · Cold open","05 · Cake reveal"] {
            try tap("cakeShots")
            XCTAssertFalse(app.buttons.matching(NSPredicate(format:"label BEGINSWITH '04 ·'")).firstMatch.exists)
            try tap(shot + " · Carry · long step")
            try tap("filmPolicy")
            XCTAssertFalse(app.buttons["confirmFilmPolicy"].exists)
            let cue = app.staticTexts["filmCue"]
            wait(for:[XCTNSPredicateExpectation(predicate:NSPredicate(format:"label CONTAINS 'Snappy’s right'"),object:cue)],timeout:7)
            if shot.hasPrefix("01") {
                app.buttons["cancelFilmMotion"].tap()
                XCTAssertTrue(app.staticTexts["filmState"].label.contains("REC"))
                try tap("recordTake")
            } else {
                XCTAssertTrue(app.staticTexts["Drive zero · return to Carry for handback"].waitForExistence(timeout:9))
            }
            XCTAssertTrue(app.buttons["filmPolicy"].waitForExistence(timeout:5))
        }
        for id in ["Close Film","grasp-present","grasp-open","grasp-finish","stop"] {
            try tap(id)
        }
        XCTAssertTrue(slider.waitForExistence(timeout:4))
        #else
        throw XCTSkip("Simulator only")
        #endif
    }

    func testCameraOnly() throws {
        #if targetEnvironment(simulator)
        let app = XCUIApplication()
        app.launchArguments = ["-simulatedPi"]
        app.launch()
        XCTAssertTrue(app.buttons["armSlider"].waitForExistence(timeout:12))
        app.buttons["film"].tap()
        let record = app.buttons["recordTake"]
        let state = app.staticTexts["filmState"]
        let free = app.buttons["Free take"]
        XCTAssertTrue(record.waitForExistence(timeout:5))
        XCTAssertFalse(app.buttons["filmTorqueOff"].isEnabled)
        record.tap()
        XCTAssertTrue(state.waitForExistence(timeout:4))
        XCTAssertTrue(state.label.contains("REC"))
        record.tap()
        app.buttons["Timed take"].tap()
        app.buttons["Edit timing"].tap()
        app.buttons["Done"].tap()
        record.tap()
        let cameraCue = app.staticTexts["filmCue"]
        XCTAssertTrue(cameraCue.waitForExistence(timeout:4))
        XCTAssertTrue(cameraCue.label.hasPrefix("Video only"))
        record.tap()
        app.buttons["rehearse"].tap()
        XCTAssertTrue(state.waitForExistence(timeout:4))
        XCTAssertTrue(state.label.contains("Rehearsal"))
        XCTAssertFalse(app.buttons["filmPolicy"].isEnabled)
        record.tap()
        app.buttons["Empty background"].tap()
        record.tap()
        XCTAssertTrue(state.waitForExistence(timeout:4))
        XCTAssertTrue(free.waitForExistence(timeout:9))
        app.buttons["Close Film"].tap()
        XCTAssertTrue(app.buttons["armSlider"].waitForExistence(timeout:5))
        #else
        throw XCTSkip("Simulator only")
        #endif
    }
}

extension FilmUITests {
    func testFlipCapture() throws {
        #if targetEnvironment(simulator)
        // The loopback server reports a successful roll and a failed backflip
        // landing. Only the successful take should stop automatically.
        let app = XCUIApplication()
        app.launchArguments = ["-simulatedPi","-filmFixture"]
        app.launch()
        let slider = app.buttons["armSlider"]
        XCTAssertTrue(slider.waitForExistence(timeout:10))
        let menu = app.buttons["choosePolicy"]
        XCTAssertTrue(menu.isEnabled)
        slider.coordinate(withNormalizedOffset:CGVector(dx:0.08,dy:0.5))
            .press(forDuration:0.1,thenDragTo:slider.coordinate(withNormalizedOffset:CGVector(dx:0.96,dy:0.5)))
        XCTAssertTrue(app.buttons["stop"].waitForExistence(timeout:4))
        for title in ["Barrel roll","Backflip"] {
            menu.tap()
            XCTAssertTrue(app.buttons[title].waitForExistence(timeout:3))
            app.buttons[title].tap()
            app.buttons["film"].tap()
            let policy = app.buttons["filmPolicy"]
            XCTAssertTrue(policy.waitForExistence(timeout:5))
            XCTAssertTrue(policy.label.contains(title))
            XCTAssertTrue(app.buttons["Timed take"].isSelected)
            policy.tap()
            XCTAssertFalse(app.buttons["confirmFilmPolicy"].exists)
            let cue = app.staticTexts["filmCue"]
            wait(for:[XCTNSPredicateExpectation(predicate:NSPredicate(format:"label CONTAINS 'one attempt'"),object:cue)],timeout:9)
            if title == "Barrel roll" {
                XCTAssertTrue(app.staticTexts["Hold confirmed"].waitForExistence(timeout:10))
                wait(for: [XCTNSPredicateExpectation(predicate: NSPredicate(format: "isEnabled == true"), object: policy)], timeout: 4)
                XCTAssertFalse(app.staticTexts["filmState"].exists)
            } else {
                XCTAssertTrue(app.staticTexts["Flip interrupted · check Snappy · end take to retry"].waitForExistence(timeout:10))
                XCTAssertTrue(app.staticTexts["filmState"].label.contains("REC"))
                app.buttons["recordTake"].tap()
            }
            app.buttons["Close Film"].tap()
        }
        app.buttons["stop"].tap()
        #else
        throw XCTSkip("Simulator only")
        #endif
    }

    func testPolicyCue() throws {
        #if targetEnvironment(simulator)
        let app = XCUIApplication()
        app.launchArguments = ["-simulatedPi", "-filmFixture"]
        app.launch()
        let slider = app.buttons["armSlider"]
        XCTAssertTrue(slider.waitForExistence(timeout:10))
        slider.coordinate(withNormalizedOffset:CGVector(dx:0.08,dy:0.5))
            .press(forDuration:0.1,thenDragTo:slider.coordinate(withNormalizedOffset:CGVector(dx:0.96,dy:0.5)))
        XCTAssertTrue(app.buttons["stop"].waitForExistence(timeout:4))
        app.buttons["film"].tap()
        app.buttons["Timed take"].tap()
        let policy = app.buttons["filmPolicy"]
        let cancel = app.buttons["cancelFilmMotion"]
        let record = app.buttons["recordTake"]
        XCTAssertTrue(policy.waitForExistence(timeout:5))
        policy.tap()
        XCTAssertTrue(cancel.waitForExistence(timeout:4))
        let cue = app.staticTexts["filmCue"]
        let action = XCTNSPredicateExpectation(predicate:NSPredicate(format:"label BEGINSWITH 'Wide dance ·'"),object:cue)
        wait(for:[action],timeout:8)
        wait(for: [XCTNSPredicateExpectation(predicate: NSPredicate(format: "isEnabled == true"), object: policy)], timeout: 12)
        app.buttons["Free take"].tap()
        record.tap()
        policy.tap()
        XCTAssertTrue(record.isEnabled)
        XCTAssertTrue(cancel.waitForExistence(timeout:3))
        cancel.tap()
        XCTAssertTrue(app.staticTexts["filmState"].label.contains("REC"))
        XCTAssertEqual(record.label, "End take")
        record.tap()
        app.buttons["filmTorqueOff"].tap()
        app.buttons["Close Film"].tap()
        XCTAssertTrue(slider.waitForExistence(timeout:5))
        #else
        throw XCTSkip("Simulator only")
        #endif
    }
}
