import XCTest
import UIKit

final class GuideUITests: XCTestCase {
    func testFramingPreview() throws {
        #if targetEnvironment(simulator)
        let app = XCUIApplication()
        app.launchArguments = ["-simulatedPi"]
        app.launch()
        XCTAssertTrue(app.buttons["film"].waitForExistence(timeout:12))
        app.buttons["film"].tap()
        let menu = app.buttons["v7Guides"]
        XCTAssertTrue(menu.waitForExistence(timeout:6))
        for letter in ["A","B","C","D"] {
            menu.tap()
            let shot = app.buttons["guide" + letter]
            XCTAssertTrue(shot.waitForExistence(timeout:3))
            shot.tap()
            let play = app.buttons["v7Preview"]
            XCTAssertTrue(play.waitForExistence(timeout:3))
            if letter == "A" { save("V7 Hold") }
            play.tap()
            let cue = app.staticTexts["v7Clock"]
            XCTAssertTrue(cue.waitForExistence(timeout:3))
            XCTAssertFalse(app.staticTexts["filmState"].exists)
            XCTAssertFalse(app.buttons["filmTorqueOff"].isEnabled)
            if letter == "B" { save("V7 Motion") }
            play.tap()
            XCTAssertFalse(cue.exists)
        }
        for letter in ["A", "B", "C", "D"] {
            menu.tap()
            let shot = app.buttons["duetGuide" + letter]
            XCTAssertTrue(shot.waitForExistence(timeout: 3))
            shot.tap()
            XCTAssertTrue(menu.label.contains("Duet"))
            let play = app.buttons["v7Preview"]
            XCTAssertTrue(play.waitForExistence(timeout: 3))
            play.tap()
            XCTAssertTrue(app.staticTexts["v7Clock"].waitForExistence(timeout: 3))
            XCTAssertFalse(app.staticTexts["filmState"].exists)
            XCTAssertFalse(app.buttons["filmTorqueOff"].isEnabled)
            play.tap()
        }
        let selected = menu.label
        app.buttons["Hide guide"].tap()
        XCTAssertFalse(app.buttons["v7Preview"].exists)
        app.buttons["Show guide"].tap()
        app.buttons["Timed take"].tap()
        app.buttons["rehearse"].tap()
        XCTAssertTrue(app.staticTexts["filmState"].waitForExistence(timeout:3))
        XCTAssertFalse(menu.exists)
        app.buttons["recordTake"].tap()
        XCTAssertTrue(menu.waitForExistence(timeout:4))
        XCTAssertEqual(menu.label, selected)
        app.buttons["Close Film"].tap()
        #else
        throw XCTSkip("Simulator only")
        #endif
    }

    private func save(_ name: String) {
        let screenshot = XCUIScreen.main.screenshot()
        let shot = XCTAttachment(screenshot:screenshot)
        shot.name = name
        shot.lifetime = .keepAlways
        add(shot)
        guard let image = screenshot.image.cgImage else { return XCTFail("No image") }
        let w = image.width, h = image.height
        var rgb = [UInt8](repeating: 0, count: w*h*4)
        rgb.withUnsafeMutableBytes { bytes in
            let ctx = CGContext(data:bytes.baseAddress,width:w,height:h,bitsPerComponent:8,
                                bytesPerRow:w*4,space:CGColorSpaceCreateDeviceRGB(),
                                bitmapInfo:CGImageAlphaInfo.premultipliedLast.rawValue)!
            ctx.draw(image,in:CGRect(x:0,y:0,width:w,height:h))
        }
        var mint = 0
        for i in stride(from:w*(h*36/100)*4,to:w*(h*64/100)*4,by:4) {
            if rgb[i]<145 && rgb[i+1]>175 && rgb[i+2]>130 { mint += 1 }
        }
        XCTAssertGreaterThan(mint, 650, "Guide must be visible in the preview")
    }
}
