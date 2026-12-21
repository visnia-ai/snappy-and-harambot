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
        // Auto-connect can finish while the connection sheet is presenting.
        if app.buttons["Disconnect"].waitForExistence(timeout: 2) {
            app.buttons["Disconnect"].tap()
            app.buttons["Connection settings"].tap()
        }
        let host = app.textFields["host"]
        XCTAssertTrue(host.waitForExistence(timeout: 4))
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
    func testBananaStoryboard() async throws {
        let app = try await openFilm()
        let shot = app.buttons["filmShot"]
        let selector = app.buttons["bananaShot"]
        let guide = app.descendants(matching: .any)["bananaGuide"].firstMatch
        let scrub = app.sliders["bananaScrub"]
        let cue = app.staticTexts["filmCue"]
        let record = app.buttons["recordTake"]
        let walk = app.switches["filmWalk"].firstMatch
        func capture(_ name: String) {
            let attachment = XCTAttachment(screenshot: app.screenshot())
            attachment.name = name
            attachment.lifetime = .keepAlways
            add(attachment)
        }
        // Switching away from an armed walk must keep the red button camera-only.
        XCTAssertTrue(walk.wait(for: \.isEnabled, toEqual: true, timeout: 4))
        walk.coordinate(withNormalizedOffset: CGVector(dx: 0.94, dy: 0.5)).tap()
        XCTAssertEqual(record.label, "Record and walk")
        shot.tap()
        app.buttons["Banana"].tap()
        XCTAssertTrue(selector.waitForExistence(timeout: 5))
        XCTAssertFalse(walk.exists)
        XCTAssertEqual(record.label, "Record")
        XCTAssertFalse(app.staticTexts["Guide unavailable"].exists)
        XCTAssertTrue(guide.waitForExistence(timeout: 3))
        app.buttons["Toggle guide"].tap()
        XCTAssertFalse(guide.exists)
        app.buttons["Toggle guide"].tap()
        for (i, frame) in [0, 90, 120, 147, 164, 176, 271].enumerated() {
            if i > 0 { app.buttons["Next shot"].tap() }
            XCTAssertEqual(guide.value as? String, "Frame \(frame)")
            XCTAssertTrue(selector.label.hasPrefix("\(i+1)/7"))
            XCTAssertFalse(app.buttons["recordTrick"].exists)
            XCTAssertFalse(app.buttons["runFilmRoll"].exists)
            capture("Banana \(i+1)")
        }
        XCTAssertTrue(scrub.waitForExistence(timeout: 2))
        // Hold the slider thumb at the first bite before lifting the finger.
        // adjust(toNormalizedSliderPosition:) can overshoot short inserts.
        let thumb = scrub.coordinate(withNormalizedOffset: CGVector(dx: 0.09, dy: 0.5))
        let bite = scrub.coordinate(withNormalizedOffset: CGVector(dx: 0.335, dy: 0.5))
        thumb.press(forDuration: 0.2, thenDragTo: bite, withVelocity: .slow, thenHoldForDuration: 0.5)
        let value = try XCTUnwrap(guide.value as? String)
        let frame = try XCTUnwrap(Int(value.dropFirst("Frame ".count)))
        XCTAssertTrue((288..<297).contains(frame), value)
        XCTAssertEqual(cue.label, "First bite")
        capture("First bite")
        scrub.adjust(toNormalizedSliderPosition: 0.85)
        XCTAssertEqual(cue.label, "Last bite · hold on the peel")
        let pinned = guide.value as? String
        XCTAssertFalse(app.buttons["recordBanana"].isEnabled)
        capture("Empty peel")
        record.tap()
        try await Task.sleep(for: .seconds(2.5))
        XCTAssertEqual(guide.value as? String, pinned)
        XCTAssertFalse(selector.exists)
        record.tap()
        app.buttons["bananaReset"].tap()
        XCTAssertEqual(guide.value as? String, "Frame 271")
        app.buttons["Previous shot"].tap()
        record.tap()
        XCTAssertTrue(cue.wait(for: \.label, toEqual: "Track left to right", timeout: 6))
        capture("Dash")
        XCTAssertTrue(cue.wait(for: \.label, toEqual: "Keep the banana in frame", timeout: 5))
        capture("Banana arrival")
        record.tap()
        selector.tap()
        app.buttons["Full edit · 11.4 s"].tap()
        XCTAssertFalse(app.buttons["recordBanana"].exists)
        app.buttons["rehearse"].tap()
        // This insert lasts 0.9 seconds, shorter than XCTest's usual polling interval.
        let deadline = ContinuousClock.now + .seconds(8)
        var sawBanana = false
        while ContinuousClock.now < deadline {
            if cue.label == "Stalk right · push in" { sawBanana = true; break }
            try await Task.sleep(for: .milliseconds(150))
        }
        XCTAssertTrue(sawBanana)
        XCTAssertTrue(cue.wait(for: \.label, toEqual: "Last bite · hold on the peel", timeout: 9))
        XCTAssertTrue(selector.waitForExistence(timeout: 5))
        XCTAssertEqual(guide.value as? String, "Frame 0")
        for route in ["walks", "poses"] {
            let data = try await URLSession.shared.data(from: URL(string: "http://127.0.0.1:18770/\(route)")!).0
            let sent = try JSONDecoder().decode([[Double]].self, from: data)
            XCTAssertTrue(sent.isEmpty, route)
        }
        shot.tap()
        app.buttons["Portal walk"].tap()
        XCTAssertTrue(walk.waitForExistence(timeout: 3))
        XCTAssertEqual(record.label, "Record")
        app.buttons["filmTorqueOff"].tap()
    }

    private struct FilmEvent: Decodable {
        let at: Double
        let type: String
        let state, policy: String?
        let accepted: Bool?
        let command, levels: [Double]?
    }

    private func filmEvents() async throws -> [FilmEvent] {
        let url = URL(string: "http://127.0.0.1:18770/film-events")!
        let data = try await URLSession.shared.data(from: url).0
        return try JSONDecoder().decode([FilmEvent].self, from: data)
    }

    @MainActor
    func testBananaPerformance() async throws {
        let app = try await openFilm()
        app.buttons["filmShot"].tap()
        app.buttons["Banana"].tap()
        let perform = app.buttons["recordBanana"]
        let stop = app.buttons["recordTake"]
        let cancel = app.buttons["cancelBanana"]
        let picker = app.buttons["bananaShot"]
        func capture(_ name: String) {
            let attachment = XCTAttachment(screenshot: app.screenshot())
            attachment.name = name
            attachment.lifetime = .keepAlways
            add(attachment)
        }
        XCTAssertTrue(perform.wait(for: \.isEnabled, toEqual: true, timeout: 5))
        capture("Perform walk")
        perform.tap()
        cancel.tap()
        try await Task.sleep(for: .seconds(2.2))
        let canceled = try await filmEvents()
        XCTAssertTrue(canceled.isEmpty)
        XCTAssertEqual(stop.label, "Stop take")
        stop.tap()

        for shot in 1...7 {
            if shot > 1 { app.buttons["Next shot"].tap() }
            XCTAssertTrue(picker.label.hasPrefix("\(shot)/7"))
            XCTAssertTrue(perform.isEnabled)
            XCTAssertEqual(stop.label, "Record")
            let count = try await filmEvents().count
            if shot == 6 { capture("Perform dash") }
            perform.tap()
            XCTAssertTrue(cancel.waitForExistence(timeout: 2))
            if shot == 1 || shot == 6 || shot == 7 {
                let early = try await filmEvents()
                XCTAssertEqual(early.count, count)
            }
            if shot == 6 {
                try await Task.sleep(for: .seconds(3))
                capture("Dash recording")
            }
            if shot == 7 {
                try await Task.sleep(for: .seconds(4))
                capture("Bites recording")
            }
            XCTAssertTrue(picker.waitForExistence(timeout: 16))
            let events = Array(try await filmEvents().dropFirst(count))
            let velocity = events.filter { $0.type == "velocity" }
            let poses = events.compactMap(\.levels)
            let policies = events.filter { $0.type == "policy" }
            let states = events.compactMap(\.state)
            if shot == 1 || shot == 6 {
                let vmax: Double = shot == 1 ? 0.16 : 0.18
                let samples = velocity.compactMap(\.command)
                XCTAssertTrue(samples.contains { $0[0] > vmax - 0.001 })
                XCTAssertTrue(samples.allSatisfy {
                    $0.count == 3 && $0[0] >= 0 && $0[0] <= vmax + 0.0001 && $0[1] == 0 && $0[2] == 0
                })
                XCTAssertEqual(samples.last, [0,0,0])
                let travel = try XCTUnwrap(velocity.last).at - XCTUnwrap(velocity.first).at
                XCTAssertEqual(travel, shot == 1 ? 2.85 : 4.8, accuracy: 0.35)
            } else {
                XCTAssertTrue(velocity.isEmpty)
            }
            if [1,2,4].contains(shot) {
                XCTAssertTrue(poses.contains { $0[2] == 0.84 && $0[3] == 0.42 })
                XCTAssertEqual(poses.contains { $0[2] == 0.84 && $0[3] == 0.62 }, shot == 4)
                XCTAssertTrue(try XCTUnwrap(poses.last).allSatisfy { $0 == 0 })
            } else {
                XCTAssertTrue(poses.isEmpty)
            }
            if shot == 1 {
                XCTAssertTrue(states.contains("walk"))
                let stand = try XCTUnwrap(events.last { $0.state == "stand" })
                XCTAssertLessThan(stand.at, try XCTUnwrap(events.first { $0.type == "pose" }).at)
            }
            if shot == 6 {
                XCTAssertEqual(policies.compactMap(\.policy), ["fours"])
                let down = try XCTUnwrap(events.first { $0.state == "fours" })
                XCTAssertGreaterThan(try XCTUnwrap(velocity.first).at - down.at, 1.1)
            } else if shot == 7 {
                XCTAssertEqual(policies.compactMap(\.policy), ["pushup"])
                XCTAssertTrue(states.contains("pushup") && states.contains("fours_up"))
            } else {
                XCTAssertTrue(policies.isEmpty)
            }
            XCTAssertTrue(policies.allSatisfy { $0.accepted == true })
        }
        app.buttons["filmTorqueOff"].tap()
    }

    @MainActor
    func testBananaCancelDuringWalk() async throws {
        let app = try await openFilm()
        app.buttons["filmShot"].tap()
        app.buttons["Banana"].tap()
        let button = app.buttons["recordBanana"]
        XCTAssertTrue(button.wait(for: \.isEnabled, toEqual: true, timeout: 4))
        button.tap()
        try await Task.sleep(for: .seconds(2.9))
        app.buttons["cancelBanana"].tap()
        XCTAssertEqual(app.buttons["recordTake"].label, "Stop take")
        try await Task.sleep(for: .seconds(3))
        let events = try await filmEvents()
        XCTAssertTrue(events.contains { ($0.command?.first ?? 0) > 0.1 })
        XCTAssertEqual(events.compactMap(\.command).last, [0,0,0])
        XCTAssertFalse(events.contains { $0.type == "pose" || $0.type == "policy" })
        app.buttons["recordTake"].tap()
        app.buttons["filmTorqueOff"].tap()
    }

    @MainActor
    func testBananaLostSignal() async throws {
        let app = try await openFilm()
        app.buttons["filmShot"].tap()
        app.buttons["Banana"].tap()
        let perform = app.buttons["recordBanana"]
        app.buttons["bananaShot"].tap()
        app.buttons["6/7 · Drop and dash"].tap()
        XCTAssertTrue(perform.wait(for: \.isEnabled, toEqual: true, timeout: 4))
        perform.tap()
        let until = ContinuousClock.now + .seconds(4)
        var down = false
        while ContinuousClock.now < until && !down {
            try await Task.sleep(for: .milliseconds(80))
            down = try await filmEvents().contains { $0.state == "fours" }
        }
        XCTAssertTrue(down)
        _ = try await URLSession.shared.data(from: URL(string: "http://127.0.0.1:18770/film-gap")!)
        try await Task.sleep(for: .seconds(2.5))
        XCTAssertFalse(app.buttons["cancelBanana"].exists)
        let events = try await filmEvents()
        XCTAssertFalse(events.contains { $0.type == "velocity" })
        XCTAssertEqual(app.buttons["recordTake"].label, "Stop take")
        app.buttons["recordTake"].tap()
        XCTAssertFalse(perform.isEnabled)
        app.buttons["filmTorqueOff"].tap()
        app.buttons["Close Film"].tap()
        XCTAssertTrue(app.buttons["armSlider"].waitForExistence(timeout: 5))
    }

    @MainActor
    func testBananaBitesFromStand() async throws {
        let app = try await openFilm()
        app.buttons["filmShot"].tap()
        app.buttons["Banana"].tap()
        let picker = app.buttons["bananaShot"]
        picker.tap()
        app.buttons["7/7 · Three bites"].tap()
        let perform = app.buttons["recordBanana"]
        XCTAssertTrue(perform.wait(for: \.isEnabled, toEqual: true, timeout: 4))
        perform.tap()
        XCTAssertTrue(picker.waitForExistence(timeout: 18))
        let events = try await filmEvents()
        XCTAssertEqual(events.compactMap(\.policy), ["pushup"])
        XCTAssertTrue(events.compactMap(\.state).starts(with: ["pushup_down", "pushup", "fours_up"]))
        XCTAssertFalse(events.contains { $0.type == "velocity" })
        app.buttons["filmTorqueOff"].tap()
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
