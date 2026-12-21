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
        XCTAssertFalse(app.buttons["Record + start both"].isEnabled)
        preview.tap()
        XCTAssertTrue(app.buttons["Reset"].waitForExistence(timeout:3))
        let shot = XCTAttachment(screenshot:app.screenshot())
        shot.name = "RaceCamera"
        shot.lifetime = .keepAlways
        add(shot)
        app.buttons["Reset"].tap()
        app.buttons["22 takes"].tap()
        let pickup = app.buttons["09  Pickup"]
        XCTAssertTrue(pickup.waitForExistence(timeout:4))
        pickup.tap()
        XCTAssertTrue(app.buttons["Record + run shot"].waitForExistence(timeout:4))
        XCTAssertFalse(app.buttons["Record + run shot"].isEnabled)
        XCTAssertTrue(app.buttons["Video only"].isEnabled)
        app.buttons["22 takes"].tap()
        app.buttons["12  The reveal"].tap()
        XCTAssertTrue(app.buttons["Record 12A + 12B"].waitForExistence(timeout:4))
        app.buttons["22 takes"].tap()
        app.buttons["13  The lead"].tap()
        XCTAssertTrue(app.buttons["Record + throw"].waitForExistence(timeout:4))
        XCTAssertFalse(app.buttons["Record + throw"].isEnabled)
        #endif
    }
}
