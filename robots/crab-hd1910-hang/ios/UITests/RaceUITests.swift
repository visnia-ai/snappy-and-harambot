import XCTest

final class RaceUITests:XCTestCase {
    func testRaceOffline() {
        #if targetEnvironment(simulator)
        let app = XCUIApplication()
        app.launchArguments = ["-simulatedPi"]
        app.launch()
        XCTAssertTrue(app.buttons["film"].waitForExistence(timeout:10))
        app.buttons["film"].tap()
        let button = app.buttons["Race · Snappy + Harambot"]
        XCTAssertTrue(button.waitForExistence(timeout:8))
        button.tap()
        let preview = app.buttons["Preview"]
        XCTAssertTrue(preview.waitForExistence(timeout:5))
        XCTAssertFalse(app.buttons["Record + run shot"].isEnabled)
        preview.tap()
        XCTAssertTrue(app.buttons["Reset"].waitForExistence(timeout:3))
        let shot = XCTAttachment(screenshot:app.screenshot())
        shot.name = "RaceCamera"
        shot.lifetime = .keepAlways
        add(shot)
        app.buttons["Reset"].tap()
        func choose(_ id:Int) {
            app.buttons["Race shots"].tap()
            let row = app.buttons["raceRow\(id)"]
            let list = app.descendants(matching:.any)["raceList"]
            XCTAssertTrue(list.waitForExistence(timeout:4))
            // A row partly covered by the pinned header may still report
            // isHittable. Tap inside the visible area after scrolling settles.
            for _ in 0..<8 {
                if row.exists && row.isHittable && row.frame.midY > list.frame.minY + 92 &&
                    row.frame.midY < list.frame.maxY - 30 { break }
                if row.exists && row.frame.midY < list.frame.minY + 92 {
                    list.swipeDown(velocity: 420)
                } else {
                    list.swipeUp(velocity: 420)
                }
            }
            XCTAssertTrue(row.isHittable)
            row.tap()
            XCTAssertTrue(list.waitForNonExistence(timeout: 3))
        }
        choose(108)
        XCTAssertTrue(app.staticTexts["09 Pickup"].waitForExistence(timeout:4))
        XCTAssertFalse(app.buttons["Record + run shot"].isEnabled)
        XCTAssertTrue(app.buttons["Video only"].isEnabled)
        choose(111)
        XCTAssertTrue(app.buttons["Record 12A + 12B"].waitForExistence(timeout:4))
        choose(112)
        XCTAssertTrue(app.buttons["Record + throw"].waitForExistence(timeout:4))
        XCTAssertFalse(app.buttons["Record + throw"].isEnabled)
        choose(116)
        XCTAssertTrue(app.staticTexts["17 Overtaken"].waitForExistence(timeout:4))
        XCTAssertTrue(app.staticTexts["Traction pass · Harambot stays in Stand"].exists)
        XCTAssertFalse(app.buttons["Record + run shot"].isEnabled)
        app.buttons["Preview"].tap()
        XCTAssertTrue(app.buttons["Reset"].waitForExistence(timeout:4))
        app.buttons["Reset"].tap()
        choose(121)
        XCTAssertTrue(app.staticTexts["22 Winner"].waitForExistence(timeout:4))
        choose(21)
        XCTAssertTrue(app.buttons["Record + start both"].waitForExistence(timeout:4))
        app.buttons["Race shots"].tap()
        let straight = app.buttons["raceStraight"]
        XCTAssertTrue(straight.waitForExistence(timeout:4))
        straight.tap()
        XCTAssertTrue(app.staticTexts["3 s lead  ·  10.84 s action  ·  2 s tail"].waitForExistence(timeout:4))
        XCTAssertFalse(app.buttons["filmPolicy"].isEnabled)
        XCTAssertFalse(app.buttons["Record + start both"].exists)
        #endif
    }
}
