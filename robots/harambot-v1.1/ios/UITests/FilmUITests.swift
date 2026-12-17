import XCTest

#if targetEnvironment(simulator)
final class FilmUITests: XCTestCase {
    @MainActor
    private func openFilm() async throws -> XCUIApplication {
        continueAfterFailure = false
        let app = XCUIApplication()
        app.launch()
        func fixture(_ path: String) async throws -> Data {
            try await URLSession.shared.data(from: URL(string: "http://127.0.0.1:18770/\(path)")!).0
        }
        let code = try await fixture("fixture")
        app.buttons["Connection settings"].tap()
        if app.buttons["Disconnect"].exists {
            app.buttons["Disconnect"].tap()
            app.buttons["Connection settings"].tap()
        }
        let host = app.textFields["host"]
        host.tap()
        if let text = host.value as? String { host.typeText(String(repeating: XCUIKeyboardKey.delete.rawValue, count: text.count)) }
        host.typeText("127.0.0.1")
        app.textFields["code"].tap()
        app.textFields["code"].typeText(String(decoding: code, as: UTF8.self))
        app.buttons["pair"].tap()
        let slider = app.buttons["armSlider"]
        XCTAssertTrue(slider.waitForExistence(timeout: 10))
        slider.coordinate(withNormalizedOffset: CGVector(dx: 0.08, dy: 0.5))
            .press(forDuration: 0.1, thenDragTo: slider.coordinate(withNormalizedOffset: CGVector(dx: 1.0, dy: 0.5)))
        let film = app.buttons["film"]
        XCTAssertTrue(film.wait(for: \.isEnabled, toEqual: true, timeout: 7))
        film.tap()
        XCTAssertTrue(app.buttons["filmShot"].waitForExistence(timeout: 5))
        return app
    }

    @MainActor
    func testSaluteRoll() async throws {
        let app = try await openFilm()
        app.buttons["filmShot"].tap()
        app.buttons["Salute + backward roll"].tap()
        let record = app.buttons["recordTake"]
        let run = app.buttons["recordTrick"]
        let cue = app.staticTexts["filmCue"]
        XCTAssertTrue(run.waitForExistence(timeout: 3))
        func capture(_ name: String) {
            let shot = XCTAttachment(screenshot: app.screenshot())
            shot.name = name
            shot.lifetime = .keepAlways
            add(shot)
        }
        capture("Combined framing")
        app.buttons["rehearse"].tap()
        try await Task.sleep(for: .seconds(3))
        capture("Saluting")
        XCTAssertFalse(run.exists)
        record.tap()
        XCTAssertTrue(run.waitForExistence(timeout: 2))
        run.tap()
        record.tap()
        try await Task.sleep(for: .seconds(2.2))
        XCTAssertTrue(run.exists)
        run.tap()
        XCTAssertTrue(cue.wait(for: \.label, toEqual: "Salute · hold steady", timeout: 4))
        XCTAssertTrue(cue.wait(for: \.label, toEqual: "Backward roll · keep still", timeout: 5))
        try await Task.sleep(for: .seconds(1))
        capture("Rolling")
        XCTAssertTrue(cue.wait(for: \.label, toEqual: "Hold for the landing", timeout: 4))
        XCTAssertTrue(run.waitForExistence(timeout: 6))
        XCTAssertEqual(record.label, "Record")
        app.buttons["filmTorqueOff"].tap()
    }

    @MainActor
    func testBackwardSomersault() async throws {
        let app = try await openFilm()
        app.buttons["filmShot"].tap()
        app.buttons["Backward somersault"].tap()
        let record = app.buttons["recordTake"]
        let run = app.buttons["runFilmRoll"]
        let cue = app.staticTexts["filmCue"]
        XCTAssertFalse(app.switches["filmWalk"].exists)
        XCTAssertFalse(run.exists)
        XCTAssertEqual(cue.label, "Match the mint outline")
        func capture(_ name: String) {
            let shot = XCTAttachment(screenshot: app.screenshot())
            shot.name = name
            shot.lifetime = .keepAlways
            add(shot)
        }
        capture("Roll framing")
        app.buttons["rehearse"].tap()
        XCTAssertTrue(cue.wait(for: \.label, toEqual: "Keep the phone still", timeout: 4))
        XCTAssertFalse(run.exists)
        capture("Roll in motion")
        XCTAssertTrue(cue.wait(for: \.label, toEqual: "Hold for the landing", timeout: 4))
        capture("Roll landing")
        XCTAssertTrue(record.wait(for: \.label, toEqual: "Record", timeout: 6))
        record.tap()
        XCTAssertTrue(run.waitForExistence(timeout: 3))
        try await Task.sleep(for: .seconds(2.2))
        XCTAssertTrue(run.exists)
        XCTAssertEqual(cue.label, "Match the mint outline")
        run.tap()
        XCTAssertTrue(cue.wait(for: \.label, toEqual: "Keep the phone still", timeout: 2))
        XCTAssertFalse(run.exists)
        record.tap()
        app.buttons["filmTorqueOff"].tap()
    }

    @MainActor
    func testMonkeyWalk() async throws {
        let app = try await openFilm()
        let record = app.buttons["recordTake"]
        let auto = app.switches["filmWalk"].firstMatch
        let shot = app.buttons["filmShot"]
        func commands() async throws -> [[Double]] {
            let data = try await URLSession.shared.data(from: URL(string: "http://127.0.0.1:18770/walks")!).0
            return try JSONDecoder().decode([[Double]].self, from: data)
        }
        func capture(_ name: String) {
            let attachment = XCTAttachment(screenshot: app.screenshot())
            attachment.name = name
            attachment.lifetime = .keepAlways
            add(attachment)
        }
        shot.tap()
        app.buttons["Monkey walk"].tap()
        XCTAssertTrue(auto.waitForExistence(timeout: 3))
        XCTAssertFalse(auto.isEnabled)
        XCTAssertFalse(app.staticTexts["Guide unavailable"].exists)
        app.buttons["rehearse"].tap()
        try await Task.sleep(for: .seconds(3))
        capture("Monkey stride")
        try await Task.sleep(for: .seconds(3))
        capture("Monkey front")
        XCTAssertTrue(record.wait(for: \.label, toEqual: "Record", timeout: 4))
        app.buttons["Close Film"].tap()
        app.descendants(matching: .any)["policy"].firstMatch.tap()
        app.buttons["All fours"].tap()
        app.buttons["run"].tap()
        XCTAssertTrue(app.staticTexts["status"].wait(for: \.label, toEqual: "All fours", timeout: 4))
        app.buttons["film"].tap()
        XCTAssertTrue(auto.waitForExistence(timeout: 4))
        XCTAssertTrue(auto.isEnabled)
        XCTAssertEqual(shot.label, "Monkey walk")
        XCTAssertEqual(record.label, "Record")
        capture("Monkey framing")
        func enable() {
            auto.coordinate(withNormalizedOffset: CGVector(dx: 0.94, dy: 0.5)).tap()
            XCTAssertEqual(record.label, "Record and walk")
        }
        enable()
        record.tap()
        app.buttons["cancelFilmWalk"].tap()
        try await Task.sleep(for: .seconds(2.2))
        let canceled = try await commands()
        XCTAssertTrue(canceled.isEmpty)
        record.tap()
        enable()
        record.tap()
        try await Task.sleep(for: .seconds(1))
        let early = try await commands()
        XCTAssertTrue(early.isEmpty)
        XCTAssertTrue(record.wait(for: \.label, toEqual: "Record", timeout: 10))
        let walked = try await commands()
        XCTAssertTrue(walked.contains { $0.count == 3 && $0[0] > 0.11 })
        XCTAssertTrue(walked.dropLast().allSatisfy {
            $0.count == 3 && $0[0] > 0 && $0[0] < 0.115 && $0[1] == 0 && $0[2] == 0
        })
        XCTAssertEqual(walked.last, [])
        app.buttons["Close Film"].tap()
        XCTAssertTrue(app.staticTexts["status"].wait(for: \.label, toEqual: "All fours", timeout: 3))
        app.buttons["film"].tap()
        app.buttons["filmTorqueOff"].tap()
    }

    @MainActor
    func testOverheadChair() async throws {
        let app = try await openFilm()
        func commands() async throws -> [[Double]] {
            let data = try await URLSession.shared.data(from: URL(string: "http://127.0.0.1:18770/walks")!).0
            return try JSONDecoder().decode([[Double]].self, from: data)
        }
        func capture(_ name: String) {
            let shot = XCTAttachment(screenshot: app.screenshot())
            shot.name = name
            shot.lifetime = .keepAlways
            add(shot)
        }
        app.buttons["filmShot"].tap()
        app.buttons["Overhead chair"].tap()
        let record = app.buttons["recordTake"]
        let auto = app.switches["filmWalk"].firstMatch
        XCTAssertTrue(auto.waitForExistence(timeout: 4))
        XCTAssertTrue(auto.isEnabled)
        XCTAssertEqual(record.label, "Record")
        capture("Chair framing")
        app.buttons["rehearse"].tap()
        try await Task.sleep(for: .seconds(3))
        record.tap()
        let practice = try await commands()
        XCTAssertTrue(practice.isEmpty)
        func enable() {
            auto.coordinate(withNormalizedOffset: CGVector(dx: 0.94, dy: 0.5)).tap()
            XCTAssertEqual(record.label, "Record and walk")
        }
        enable()
        record.tap()
        app.buttons["cancelFilmWalk"].tap()
        try await Task.sleep(for: .seconds(2.1))
        let canceled = try await commands()
        XCTAssertTrue(canceled.isEmpty)
        XCTAssertEqual(record.label, "Stop take")
        record.tap()
        enable()
        record.tap()
        try await Task.sleep(for: .seconds(1))
        let lead = try await commands()
        XCTAssertTrue(lead.isEmpty)
        try await Task.sleep(for: .seconds(8.7))
        capture("Chair pass")
        XCTAssertTrue(record.wait(for: \.label, toEqual: "Record", timeout: 15))
        let full = try await commands()
        XCTAssertEqual(full.last, [])
        let turns = full.filter { $0.count == 3 }.map { $0[2] }
        XCTAssertTrue(turns.contains { abs($0 + 0.44) < 0.001 })
        XCTAssertTrue(turns.contains { abs($0 - 0.44) < 0.001 })
        XCTAssertTrue(turns.contains { abs($0 - 0.41) < 0.001 })
        XCTAssertTrue(full.dropLast().allSatisfy {
            $0.count == 3 && $0[0] > 0 && $0[0] <= 0.191 && $0[1] == 0 && abs($0[2]) <= 0.441
        })
        XCTAssertEqual(record.label, "Record")
        app.buttons["filmTorqueOff"].tap()
    }

    @MainActor
    func testPortalWalk() async throws {
        let app = try await openFilm()
        func commands() async throws -> [[Double]] {
            let data = try await URLSession.shared.data(from: URL(string: "http://127.0.0.1:18770/walks")!).0
            return try JSONDecoder().decode([[Double]].self, from: data)
        }
        let auto = app.switches["filmWalk"].firstMatch
        XCTAssertTrue(auto.waitForExistence(timeout: 5))
        XCTAssertTrue(auto.isEnabled)
        let record = app.buttons["recordTake"]
        XCTAssertEqual(record.label, "Record")
        let attachment = XCTAttachment(screenshot: app.screenshot())
        attachment.name = "Portal guide"
        attachment.lifetime = .keepAlways
        add(attachment)
        app.buttons["rehearse"].tap()
        try await Task.sleep(for: .seconds(3.9))
        let step = XCTAttachment(screenshot: app.screenshot())
        step.name = "Portal stride"
        step.lifetime = .keepAlways
        add(step)
        try await Task.sleep(for: .seconds(4.4))
        let close = XCTAttachment(screenshot: app.screenshot())
        close.name = "Portal close"
        close.lifetime = .keepAlways
        add(close)
        XCTAssertTrue(record.wait(for: \.label, toEqual: "Record", timeout: 3))
        let practice = try await commands()
        XCTAssertTrue(practice.isEmpty)
        func enable() {
            auto.coordinate(withNormalizedOffset: CGVector(dx: 0.92, dy: 0.5)).tap()
            XCTAssertEqual(record.label, "Record and walk")
        }
        enable()
        record.tap()
        record.tap()
        try await Task.sleep(for: .seconds(2.1))
        let canceled = try await commands()
        XCTAssertTrue(canceled.isEmpty)
        enable()
        record.tap()
        try await Task.sleep(for: .seconds(1))
        let early = try await commands()
        XCTAssertTrue(early.isEmpty)
        try await Task.sleep(for: .seconds(1.7))
        let moving = try await commands()
        XCTAssertFalse(moving.isEmpty)
        XCTAssertTrue(moving.allSatisfy { $0.count == 3 && $0[0] > 0 && $0[0] <= 0.191 && $0[1] == 0 && $0[2] == 0 })
        XCTAssertTrue(moving.contains { abs($0[0] - 0.19) < 0.001 })
        try await Task.sleep(for: .seconds(3.8))
        let ended = try await commands()
        XCTAssertEqual(ended.last, [])
        XCTAssertTrue(record.wait(for: \.label, toEqual: "Record", timeout: 6))
        enable()
        record.tap()
        try await Task.sleep(for: .seconds(2.2))
        app.buttons["cancelFilmWalk"].tap()
        try await Task.sleep(for: .seconds(1))
        let stopped = try await commands()
        XCTAssertGreaterThan(stopped.count, ended.count)
        XCTAssertEqual(stopped.last, [])
        XCTAssertEqual(record.label, "Stop take")
        record.tap()
        app.buttons["filmTorqueOff"].tap()
    }
}
#endif
