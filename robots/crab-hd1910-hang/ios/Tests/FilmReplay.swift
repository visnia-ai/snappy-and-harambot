import Foundation

/// A fake movie-output delegate. It writes only into the test's temporary Documents directory.
@MainActor
final class FilmCamera {
    var recording = false
    var onStart: (@MainActor (URL) -> Void)?
    var onFinish: (@MainActor (URL, String?) -> Void)?
    var finishProblem: String?
    var dropFinishCallback = false
    var pending: URL?
    static var canAutoImport = false
    static var needsPhotoPrompt = false
    static var imports: [String] = []
    static var failSave = false
    static func requestPhotos() async {
        guard needsPhotoPrompt else { return }
        canAutoImport = true
        needsPhotoPrompt = false
    }

    func prepareForFilm(powered: Bool) async throws -> String { "Mock camera" }

    func capture(_ url: URL) {
        precondition(pending == nil)
        pending = url
        try! Data("mock movie".utf8).write(to: url)
        recording = true
        onStart?(url)
    }

    func stop(shutdown: Bool = false) {
        guard let url = pending else { return }
        pending = nil
        recording = false
        // Model the differing filesystem aliases used by camera and library.
        let reported = url.deletingLastPathComponent().appendingPathComponent(".").appendingPathComponent(url.lastPathComponent)
        if !dropFinishCallback { onFinish?(reported, finishProblem) }
    }

    func shutdown() async { stop() }
    static func save(_ url: URL) async throws {
        guard canAutoImport && !failSave else { throw CocoaError(.fileWriteUnknown) }
        try await Task.sleep(for: .milliseconds(5))
        imports.append(url.lastPathComponent)
    }
}

@MainActor
enum FilmDiagnostics {
    static var events: [String] = []
    static func record(_ event: String) { events.append(event) }
}

@MainActor
final class MockDJ: DJTransport {
    var outgoing: [[String: Any]] = []
    private var receiver: ((Data) -> Void)?
    private var failure: ((String) -> Void)?

    func attach(_ receive: @escaping (Data) -> Void, _ failed: @escaping (String) -> Void) -> any DJTransport {
        receiver = receive
        failure = failed
        return self
    }

    func send(_ message: [String: Any]) { outgoing.append(message) }
    func close() { receiver = nil; failure = nil }
    func drop() {
        let callback = failure
        close()
        callback?("Mock link dropped.")
    }
    func reply(_ message: [String: Any]) throws {
        let data = try JSONSerialization.data(withJSONObject: message)
        receiver?(data)
    }

    func hello(running: Bool, version: Int = 3) throws {
        try reply(["type": "hello", "running": running, "arm_reach": true, "dj_version": version, "race_walk": true, "tick": 100])
    }

    func stand(_ id: Int, stage: String) throws {
        try reply(["type": "state", "state": "stand", "stand_id": id])
        try reply(["type": "dj", "stage": stage, "stand_id": id, "ready_seconds": 45, "extended": false])
    }
}

@main
struct FilmReplay {
    @MainActor static func main() async throws {
        let directory = URL(fileURLWithPath: CommandLine.arguments[1], isDirectory: true)
        let hold = URL(fileURLWithPath: CommandLine.arguments[2])
        let offer: [Double] = [-0.451,0.5446,-1.7043,0.2424,0.6949,-2.4943,-1.0048,-0.8866,0.1549,-1.2977,-0.1703,
                               0.4357,-0.5384,1.7012,-0.2439,-0.7026,2.5035,1.5064,-3.1416,1.2057,-1.195,0.5967]
        var held = try JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath:CommandLine.arguments[2]))) as! [String:Any]
        held["mode"] = "hold"
        held["race_throw"] = true
        held["gravity"] = [0.0233,-0.0393,-0.999]
        held["stair_stage"] = "ready"
        held["neutral_pose"] = NSNull()
        held["policy"] = NSNull()
        held["handover"] = NSNull()
        held["q"] = offer
        func parked() throws -> Bool {
            try JSONDecoder().decode(Snapshot.self,from:JSONSerialization.data(withJSONObject:held)).parkedRaceOffer
        }
        let wasParked = try parked()
        precondition(wasParked)
        held["q"] = Array(offer.dropLast()) + [0.27]
        let wasLoaded = try parked()
        precondition(!wasLoaded)
        held["q"] = offer
        held["stair_stage"] = "placed"
        let onStairs = try parked()
        precondition(!onStairs)
        print("PASS interrupted open offer recognized without treating a grip or stair placement as an empty offer")
        try testPerformances(hold)
        let store = "FilmReplay.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: store)!
        defer { defaults.removePersistentDomain(forName: store) }
        let pairing = DJPairing(host: "127.0.0.1", code: Data(repeating: 7, count: 64).base64EncodedString())!
        let wire = MockDJ()
        let dj = DJRemote(defaults: defaults, makeLink: { _, rx, failed in wire.attach(rx, failed) },
                          loadPairing: { pairing }, storePairing: { _ in preconditionFailure("Fixture never writes the Keychain") })
        let robot = Remote()
        let take = FilmTake(dj: dj, directory: directory, defaults: defaults)
        try robot.replayHold(hold)
        await take.open(robot)
        dj.connect(pairing)
        try wire.hello(running: true)
        try wire.reply(["type":"state","state":"stand","stand_id":44,"can_walk":true])
        try wire.reply(["type":"dj","stage":"stand","stand_id":44])
        precondition(dj.raceStand && dj.raceSupported)
        dj.raceDrive(0.124)
        let oldLink = dj.generation
        wire.drop()
        let sentBeforeReconnect = wire.outgoing.count
        try await Task.sleep(for:.milliseconds(800))
        precondition(dj.connected && !dj.raceStand && dj.generation != oldLink)
        try wire.hello(running:true)
        try wire.reply(["type":"state","state":"stand","stand_id":44,"can_walk":true])
        try wire.reply(["type":"dj","stage":"stand","stand_id":44])
        precondition(dj.raceStand && wire.outgoing.dropFirst(sentBeforeReconnect).allSatisfy {
            $0["type"] as? String == "heartbeat" && $0["direction"] == nil
        })
        try robot.replayHold(hold)
        print("PASS Harambot automatic neutral reconnect without replay")
        let walkStart = wire.outgoing.count
        dj.raceDrive(0.124)
        dj.raceDrive(0)
        dj.raceDrive(-0.075)
        precondition(wire.outgoing.last?["direction"] as? String == "backward")
        try wire.reply(["type":"state","state":"stand","can_walk":true])
        precondition(dj.raceStarting && !dj.raceStand && !dj.raceWalk)
        try wire.reply(["type":"ping","tick":101])
        precondition(wire.outgoing.last?["direction"] as? String == "backward")
        try wire.reply(["type":"state","state":"walk","can_walk":true])
        try wire.reply(["type":"ping","tick":102])
        precondition(dj.raceWalk && wire.outgoing.last?["speed"] as? Double == 0.075)
        dj.raceDrive(0)
        precondition(wire.outgoing.last?["direction"] == nil)
        if let file = ProcessInfo.processInfo.environment["RACE_WIRE_OUTPUT"] {
            let packets = Array(wire.outgoing.dropFirst(walkStart))
            try JSONSerialization.data(withJSONObject: packets).write(to: URL(fileURLWithPath:file))
        }
        print("PASS race walk replies, backward heartbeat and zero without a DJ cue")
        try wire.stand(45, stage: "ready")
        precondition(dj.ready && dj.framingSeconds == 45 && dj.canExtend)
        dj.extend()
        precondition((wire.outgoing.last?["dj"] as? [String: Any])?["action"] as? String == "extend")
        try wire.reply(["type": "dj", "stage": "ready", "stand_id": 45, "ready_seconds": 60, "extended": true])
        precondition(dj.framingSeconds == 60 && !dj.canExtend)

        try run(take, robot, hold)
        wire.drop()
        take.replayTime(2.12)
        precondition(robot.pending == "hold" && take.live && take.motion == nil && take.needsEnd)
        precondition(take.policyRefusal == "End interrupted take to retry" && dj.torque == .unknown)
        precondition(DJRemote(defaults: defaults).torque == .unknown)
        print("PASS DJ loss during action requests Hold, keeps recording, and persists unknown torque")

        try robot.replayOffline()
        precondition(!robot.online && take.live)
        let reconnect = wire.outgoing.count
        dj.connect(dj.savedPairing!)
        try wire.hello(running: true)
        try wire.stand(45, stage: "returning")
        precondition(dj.canStop && !dj.ready)
        precondition(wire.outgoing.dropFirst(reconnect).allSatisfy {
            $0["type"] as? String == "heartbeat" && (($0["dj"] as? [String: Any])?["action"] as? String ?? "keep") == "keep"
        })
        dj.stop()
        try wire.reply(["type": "ended", "torque_off": false])
        precondition(dj.torque == .unknown)
        try wire.reply(["type": "torque", "torque_off": true])
        precondition(dj.torque == .off)
        print("PASS saved DJ connection and explicit Stop work during recording with Snappy offline")

        take.camera.finishProblem = "Interrupted capture"
        let failedID = take.currentRecording
        take.stop()
        await finalization(take)
        precondition(take.canRecord && take.movies.count == 1)
        precondition(!take.saved(failedID) && !take.saved(nil))
        let first = take.movies[0]
        precondition(FileManager.default.fileExists(atPath: first.path))
        try robot.replayHold(hold, pose: nil)
        precondition(take.policyRefusal == "Start from a neutral stand")
        try robot.replayHold(hold, owned: false)
        precondition(take.policyRefusal == "Policy cues need an active Hold")
        try robot.replayHold(hold)
        dj.arm()
        try wire.stand(46, stage: "ready")
        take.camera.finishProblem = nil
        try run(take, robot, hold)
        let expectedID = take.currentRecording
        precondition(take.live && take.motion?.stage == .running)
        take.stop()
        await finalization(take)
        precondition(take.movies.count == 2 && take.movies.contains(first))
        precondition(take.saved(expectedID) && !take.saved(failedID))
        precondition(FilmCamera.imports.isEmpty && take.photos.pending == [expectedID!])
        precondition(take.unsavedToday.count == 2)
        FilmCamera.needsPhotoPrompt = true
        FilmCamera.failSave = true
        await take.save(take.unsavedToday)
        await drain(take)
        precondition(take.photos.failed.count == 2 && take.photos.imported.isEmpty)
        FilmCamera.failSave = false
        await take.save(take.unsavedToday)
        await take.save([first])
        await drain(take)
        precondition(take.photos.failed.isEmpty && take.unsavedToday.isEmpty)
        precondition(FilmCamera.imports.count == 2 && Set(FilmCamera.imports) == Set(take.movies.map(\.lastPathComponent)))
        precondition(take.movies.allSatisfy { FileManager.default.fileExists(atPath:$0.path) })
        print("PASS Photos permission, retained originals, batch retry and deduplication while DJ is connected")
        print("PASS handoff accepts only the completed movie across directory aliases")
        print("PASS ending the interrupted take preserves the movie and permits a second duet in the same Film session")

        let reopened = FilmTake(dj: dj, directory: directory, defaults: defaults)
        await reopened.open(robot)
        precondition(reopened.canRecord && reopened.movies.count == 2)
        precondition(reopened.unsavedToday.isEmpty && reopened.photos.pending.isEmpty)
        reopened.record(label:"02 The crab")
        let auto = reopened.currentRecording!
        reopened.stop()
        await finalization(reopened)
        await drain(reopened)
        precondition(auto.hasPrefix("Snappy-02-The-crab-") && reopened.saved(auto))
        precondition(FilmCamera.imports.count == 3 && FilmCamera.imports.last == auto)
        print("PASS new labelled takes auto-import, prior imports survive reopening")
        reopened.camera.dropFinishCallback = true
        reopened.record()
        reopened.stop()
        precondition(reopened.phase == .finishing)
        await finalization(reopened, timeout: .seconds(14))
        precondition(reopened.movies.count == 4 && reopened.issue != nil)
        precondition(FilmCamera.imports.count == 3)
        await reopened.prepareCamera()
        precondition(reopened.canRecord)
        print("PASS a missing camera completion leaves the file in Takes and offers camera retry")

        precondition(!FilmDiagnostics.events.contains { $0.contains(pairing.token) })
        dj.suspend()
        dj.connect(pairing)
        try wire.hello(running: true, version: 2)
        try wire.stand(46, stage: "ready")
        precondition(dj.canStop && !dj.ready && dj.refusal == "Update Harambot’s DJ service")
        dj.stop()
        precondition(wire.outgoing.last?["type"] as? String == "stop")
        print("PASS archived takes reopen without a gate, and Build 15 service still allows explicit Stop")
    }

    @MainActor static func run(_ take: FilmTake, _ robot: Remote, _ hold: URL) throws {
        precondition(take.policyRefusal == nil, take.policyRefusal ?? "available")
        take.record(withPolicy: true)
        precondition(take.live && take.motion?.stage == .lead)
        for k in 0...20 { take.replayTime(Double(k) * 0.1) }
        precondition(robot.pending == "policy")
        try robot.replayPolicy(hold)
        take.replayTime(2.06)
        precondition(take.motion?.stage == .running)
    }

    @MainActor static func drain(_ take: FilmTake) async {
        for _ in 0..<100 {
            if take.photos.exporting.isEmpty { return }
            try? await Task.sleep(for: .milliseconds(5))
        }
        preconditionFailure("Photo import did not finish")
    }

    @MainActor static func finalization(_ take: FilmTake, timeout: Duration = .seconds(1)) async {
        let deadline = ContinuousClock.now.advanced(by: timeout)
        while ContinuousClock.now < deadline {
            if take.phase == .idle && !take.preparingCamera { return }
            try? await Task.sleep(for: .milliseconds(5))
        }
        preconditionFailure("Fixture did not receive the camera delegate's completion")
    }
}
