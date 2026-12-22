import Foundation
import Observation

/// One queue across Film presentations. A Photos import can outlive the camera
/// screen. Only a confirmed PhotoKit transaction counts as an imported take.
@Observable @MainActor
final class TakePhotos {
    static let shared = TakePhotos(defaults: .standard)
    private let defaults: UserDefaults
    private(set) var allowed = FilmCamera.canAutoImport
    private(set) var canAsk = FilmCamera.needsPhotoPrompt
    private(set) var imported: Set<String>
    private(set) var pending: Set<String>
    private(set) var exporting: Set<String> = []
    private(set) var failed: Set<String> = []
    private var requesting = false

    init(defaults: UserDefaults) {
        self.defaults = defaults
        let saved = Set(defaults.stringArray(forKey: "SnappyFilmImported") ?? [])
        imported = saved
        pending = Set(defaults.stringArray(forKey: "SnappyFilmPending") ?? []).subtracting(saved)
    }

    func refresh() {
        allowed = FilmCamera.canAutoImport
        canAsk = FilmCamera.needsPhotoPrompt
    }

    func request() async {
        refresh()
        guard canAsk, !requesting else { return }
        requesting = true
        await FilmCamera.requestPhotos()
        requesting = false
        refresh()
    }

    func enqueue(_ urls: [URL]) {
        let files = urls.filter { !imported.contains($0.lastPathComponent) }
        pending.formUnion(files.map(\.lastPathComponent))
        defaults.set(Array(pending), forKey: "SnappyFilmPending")
        resume(files)
    }

    func resume(_ movies: [URL]) {
        refresh()
        guard allowed else { return }
        let batch = movies.filter {
            let name = $0.lastPathComponent
            return pending.contains(name) && exporting.insert(name).inserted
        }
        guard !batch.isEmpty else { return }
        Task {
            for url in batch {
                let name = url.lastPathComponent
                defer { exporting.remove(name) }
                do {
                    try await FilmCamera.save(url)
                    imported.insert(name)
                    defaults.set(Array(imported), forKey: "SnappyFilmImported")
                    pending.remove(name)
                    defaults.set(Array(pending), forKey: "SnappyFilmPending")
                    failed.remove(name)
                    FilmDiagnostics.record("camera exported to Photos · " + name)
                } catch {
                    failed.insert(name)
                    refresh()
                    FilmDiagnostics.record("camera Photos export failed · " + name)
                }
            }
        }
    }
}

@Observable @MainActor
final class FilmTake {
    enum Phase { case idle, rehearsal, starting, recording, finishing }
    let dj: DJRemote
    private let directory: URL
    let photos: TakePhotos
    private var duet = false
    private var djSession: Int?
    let camera = FilmCamera()
    private(set) var phase: Phase = .idle {
        didSet {
            if oldValue != phase { FilmDiagnostics.record("camera " + String(describing: phase)) }
        }
    }
    var plan = FilmPlan()
    var stairs = false
    var distance = 15
    var walkIn = false
    private var filmedWalkIn = false
    private var placement: (token:String, time:Double)?
    private var climbSent = false
    private(set) var stairRunning = false
    private var stairSent = false
    private var stairSeen = false
    private var stairHold = 0
    private var stairInterruptions = 0
    private var stairLast = 0.0

    private func advanceStair(_ robot: Remote, _ t: Double) {
        let age = t - Double(plan.lead)
        guard recording, robot.owns, !robot.uncertain, robot.online, robot.djFrameAge < 0.24,
              let s = robot.state, !s.filmFault, robot.filmInterruptions == stairInterruptions,
              t - stairLast < 0.4, age < 45 else { cancelMotion(); return }
        stairLast = t
        // Only the Pi owns the pause deadline. Do not send Hold or a new
        // command while an existing plan waits for fresh sensor samples.
        if stairSent, robot.stairActive, s.mode == "plan", robot.holdID == stairHold,
           s.imuWaiting || s.retryingPosition {
            placement = nil
            return
        }
        guard robot.freshForSteeringCue else { cancelMotion(); return }
        if !stairSent {
            guard robot.holdID == stairHold, robot.stairAction == "find", s.stair_film == true else {
                cancelMotion(); return
            }
            if age >= 0 {
                stairSent = true
                if filmedWalkIn { robot.filmStairs(distance) }
                else { robot.advanceStairs("find",token:nil) }
            }
        } else if robot.stairActive && s.mode == "plan" && robot.holdID == stairHold {
            stairSeen = true
            // The Pi only sends this one-use placement token to the socket
            // that started the search. It rechecks pad load when climbing.
            if !filmedWalkIn && !climbSent {
                if s.stair_stage == "placed", let token = s.stair_token, !token.isEmpty {
                    if let placement {
                        guard placement.token == token else { cancelMotion(); return }
                        if t - placement.time >= 0.4 && robot.stairAction == "climb" {
                            climbSent = true
                            robot.advanceStairs("climb",token:token)
                        }
                    } else { placement = (token,t) }
                } else if s.stair_stage == "withdrawing" {
                    climbSent = true
                }
            }
        } else if stairSeen && s.mode == "hold" && s.stair_stage == "ready" {
            stairRunning = false
            notice = s.note
            finishAt = t + Double(plan.tail)
        } else if stairSeen || age > 2 || s.mode != "hold" {
            cancelMotion()
        }
    }
    var issue: String?
    var notice: String?
    private(set) var movies: [URL] = []
    private(set) var needsEnd = false
    private(set) var preparingCamera = false
    private(set) var format = ""
    private(set) var elapsed = 0.0
    private(set) var motion: FilmMotion?
    private var robot: Remote?
    var currentRecording: String? { file?.lastPathComponent }
    private var lastSaved: String?
    func saved(_ id: String?) -> Bool { id != nil && lastSaved == id }
    private var file: URL?
    private var visible = false
    private var clock: Task<Void, Never>?
    private var waiting: Task<Void, Never>?
    private var finalization: Task<Void, Never>?
    private var motionStart = 0.0
    private var timedRoutine: Routine?
    private var finishAt: Double?
    private(set) var usedCue = false

    var busy: Bool { phase != .idle }
    var canRecord: Bool { cameraRefusal == nil }
    var cameraRefusal: String? {
        switch phase {
        case .idle: break
        case .starting: return "Waiting for camera to start"
        case .finishing: return "Waiting for camera to finish saving"
        case .rehearsal: return "End rehearsal first"
        case .recording: return needsEnd ? "End interrupted take to retry" : "End current take to start another"
        }
        if let issue { return issue }
        if format.isEmpty || preparingCamera { return "Waiting for camera" }
        return nil
    }

    var policyRefusal: String? {
        guard let robot, visible, robot.active else { return "Film must be active" }
        if plan.mode == .timed, let reason = cameraRefusal { return reason }
        if stairs {
            guard robot.state?.stair_film == true else { return "Update the Pi for stair filming" }
            return robot.stairAction == "find" && robot.freshForSteeringCue ? nil : "Requires a level claws-down Hold and control"
        }
        if plan.mode == .free && (!recording || usedCue) { return cameraRefusal ?? "Start a free take to cue motion" }
        if robot.state?.handover != nil && plan.shot?.loaded != true {
            return "Choose Knife entrance in Timed or return to Carry"
        }
        if plan.shot?.loaded == false && (robot.state?.timed_return != true || robot.state?.neutral_pose != "down") {
            return "Shot presets require timed return and claws-down Hold"
        }
        if let hint = robot.shotHint(plan) { return hint }
        if dj.enabled {
            if robot.selected != .rave || plan.mode != .timed { return "Choose Timed V7 Seven or disconnect DJ" }
            if robot.state?.rave_clock_s?.isFinite != true { return "Waiting for Snappy’s Seven clock" }
            if !robot.freshForSteeringCue { return "Waiting for fresh Snappy feedback" }
            return dj.refusal
        }
        return nil
    }

    init(dj: DJRemote? = nil, directory: URL = .documentsDirectory, defaults: UserDefaults = .standard) {
        self.dj = dj ?? DJRemote()
        self.directory = directory
        photos = defaults === UserDefaults.standard ? .shared : TakePhotos(defaults: defaults)
    }
    var live: Bool { phase == .recording }
    var timerDuration: Double? { plan.duration(for: timedRoutine) }
    var cue: String {
        if stairRunning {
            if robot?.state?.imuWaiting == true { return "Paused · waiting for IMU" }
            if !stairSent { return (filmedWalkIn ? "Walk in " : "Find edge in ") + String(max(1,Int(ceil(Double(plan.lead)-elapsed)))) }
            if !filmedWalkIn && robot?.state?.stair_stage == "placed" { return "Checking pads · automatic climb" }
            if !filmedWalkIn && !stairSeen { return "Finding edge" }
            return stairSeen ? (robot?.state?.note ?? "Approaching") : "Starting approach"
        }
        if let motion { return motion.cue(at: elapsed - motionStart) }
        if usedCue { return finishAt == nil ? "Video continues" : "Hold the shot" }
        let timing = plan.cue(at: elapsed, for: timedRoutine)
        guard plan.mode == .timed else { return timing }
        return (phase == .rehearsal ? "Rehearsal" : "Video only") + " · " + timing
    }
    private var recording: Bool {
        #if targetEnvironment(simulator)
        return live
        #else
        return live && camera.recording
        #endif
    }

    func open(_ robot: Remote) async {
        self.robot = robot
        if robot.selected?.flip == true || robot.selected == .rave { plan.mode = .timed }
        if robot.carryStill { plan.mode = .timed }
        visible = true
        refreshMovies()
        camera.onStart = { [weak self] url in self?.started(url) }
        camera.onFinish = { [weak self] url, problem in
            guard let self else { return }
            Task { await self.finished(url, problem) }
        }
        // Never pop a permission dialog mid-run. Saved takes can also request
        // add-only access explicitly, without disconnecting either robot.
        #if !targetEnvironment(simulator)
        if !robot.owns && !dj.powered && !busy { await photos.request() }
        #endif
        photos.resume(movies)
        guard visible, !Task.isCancelled else { return }
        await prepareCamera()
    }

    func prepareCamera() async {
        guard visible, !busy, !preparingCamera else { return }
        preparingCamera = true
        issue = nil
        defer { preparingCamera = false }
        #if targetEnvironment(simulator)
        format = "Simulator · no file"
        #else
        do {
            format = try await camera.prepareForFilm(powered: robot?.owns == true || dj.powered)
            if !visible || Task.isCancelled { camera.stop(shutdown: true) }
        } catch is CancellationError {
            return
        } catch {
            issue = error.localizedDescription
            FilmDiagnostics.record("camera preparation failed")
        }
        #endif
    }

    func rehearse() {
        guard !busy, visible, plan.mode == .timed else { return }
        timedRoutine = robot?.selected
        notice = nil
        phase = .rehearsal
        beginClock()
    }

    func record(withPolicy: Bool = false, approval: StuntApproval? = nil, label: String? = nil) {
        guard canRecord, visible, let robot, robot.active else { return }
        if stairs {
            guard withPolicy, plan.mode == .timed, policyRefusal == nil else { return }
            filmedWalkIn = walkIn
            placement = nil
            climbSent = false
            stairRunning = true
            stairSeen = false
            stairSent = false
            stairHold = robot.holdID
            stairInterruptions = robot.filmInterruptions
            stairLast = 0
        } else if withPolicy {
            guard plan.mode == .timed, policyRefusal == nil,
                  let request = FilmMotion(robot, plan: plan, approval:approval) else { notice = policyRefusal ?? "Review the performance again"; return }
            duet = dj.enabled
            djSession = dj.session
            motion = request
        }
        // Snapshot what the user saw when tapping the shutter, before camera startup.
        timedRoutine = robot.selected
        needsEnd = false
        usedCue = withPolicy
        motionStart = 0
        notice = nil
        phase = .starting
        let title = label ?? (stairs ? "Stairs" : plan.shot?.rawValue ??
            (withPolicy ? robot.selected?.title : nil) ?? plan.mode.rawValue)
        let slug = title.split(whereSeparator: { !$0.isLetter && !$0.isNumber }).joined(separator: "-")
        let url = directory.appendingPathComponent("Snappy-\(slug)-\(UUID().uuidString).mov")
        file = url
        #if targetEnvironment(simulator)
        started(url)
        #else
        camera.capture(url)
        waiting = Task {
            try? await Task.sleep(for: .seconds(5))
            guard !Task.isCancelled, file == url, phase == .starting else { return }
            notice = "Camera didn’t start"
            FilmDiagnostics.record("camera start timed out")
            stop()
        }
        #endif
    }

    func cueNow() {
        guard !dj.enabled else { notice = "Use Timed for DJ"; return }
        guard plan.mode == .free, !usedCue, recording, visible,
              let robot, let request = FilmMotion(robot, plan: plan) else { return }
        usedCue = true
        motionStart = elapsed
        motion = request
    }

    private func started(_ url: URL) {
        guard file?.lastPathComponent == url.lastPathComponent else { return }
        waiting?.cancel()
        guard visible, phase == .starting, robot?.active == true else { stop(); camera.stop(); return }
        phase = .recording
        beginClock()
    }

    private func beginClock() {
        let start = ContinuousClock.now
        elapsed = 0
        finishAt = !stairRunning && motion == nil && !needsEnd ? timerDuration : nil
        clock = Task { [weak self] in
            while !Task.isCancelled {
                let delta = start.duration(to: .now).components
                guard let self else { return }
                self.advance(Double(delta.seconds) + Double(delta.attoseconds) / 1e18)
                try? await Task.sleep(for: .milliseconds(40))
            }
        }
    }

    private func advance(_ time: Double) {
        guard visible, let robot, robot.active, recording || phase == .rehearsal else { stop(); return }
        elapsed = time
        if stairRunning { advanceStair(robot,time) }
        if let motion {
            let previousStage = motion.stage
            if duet && (!dj.ready || dj.session != djSession || !robot.freshForSteeringCue ||
                        robot.state?.rave_clock_s?.isFinite != true) {
                let reason = dj.session != djSession ? "Harambot Stand changed" :
                    !dj.ready ? (dj.refusal ?? "DJ hover unavailable") : "Snappy feedback or Seven clock lost"
                motion.cancel(robot)
                notice = reason + " · end take to retry"
                FilmDiagnostics.record("duet cancelled · " + (dj.ready ? "snappy feedback or session" : "harambot unavailable"))
            }
            motion.advance(robot, at: time - motionStart, recording: recording)
            if previousStage != motion.stage { FilmDiagnostics.record("film cue " + String(describing: motion.stage)) }
            if duet {
                if motion.stage == .running, let s = robot.state?.rave_clock_s,
                   s.isFinite, (0...62).contains(s) {
                    dj.follow(s + min(0.13,robot.djFrameAge))
                } else if motion.stage == .holding || motion.stage == .done {
                    dj.finish()
                    duet = false
                } else if motion.stage == .interrupted {
                    dj.withdraw()
                    duet = false
                }
            }
            switch motion.stage {
            case .interrupted:
                self.motion = nil
                if let issue = motion.issue { notice = issue + " · end take to retry" }
                else if notice?.hasSuffix(" · end take to retry") != true {
                    notice = motion.routine.flip ? "Flip interrupted · check Snappy · end take to retry" :
                        "Cue interrupted · end take to retry"
                }
                needsEnd = true
                finishAt = nil
                FilmDiagnostics.record("film cue interrupted")
            case .done:
                self.motion = nil
                if plan.mode == .timed { finishAt = time + Double(plan.tail) }
                notice = motion.shot?.loaded == true ? "Drive zero · return to Carry for handback" : "Hold confirmed"
            default: break
            }
        }
        if let finishAt, elapsed >= finishAt { stop() }
    }

    func cancelMotion() {
        if stairRunning {
            stairRunning = false
            if stairSent, let robot, robot.owns, !robot.lowering { robot.hold() }
            needsEnd = true
            notice = "Stairs interrupted · support body before Lower · end take"
            return
        }
        if duet { dj.withdraw() }
        duet = false
        guard let motion, let robot else { return }
        motion.cancel(robot)
        self.motion = nil
        finishAt = nil
        needsEnd = true
        notice = "Cue canceled · end take to retry"
        FilmDiagnostics.record("film cue cancelled by operator")
    }

    func stopHarambot() {
        dj.stop()
        if duet {
            duet = false
            cancelMotion()
        }
    }

    private func clear() {
        if stairRunning { cancelMotion() }
        if duet { dj.withdraw() }
        duet = false
        needsEnd = false
        waiting?.cancel()
        if let motion, let robot { motion.cancel(robot) }
        motion = nil
        clock?.cancel()
        elapsed = 0
        finishAt = nil
        usedCue = false
    }

    func stop() {
        guard busy, phase != .finishing else { return }
        clear()
        if phase == .rehearsal {
            phase = .idle
            return
        }
        phase = .finishing
        #if targetEnvironment(simulator)
        phase = .idle
        file = nil
        notice = "Simulator · no file"
        #else
        camera.stop()
        guard let url = file else { phase = .idle; return }
        finalization = Task { [weak self] in
            try? await Task.sleep(for: .seconds(12))
            guard !Task.isCancelled, let self, self.file == url, self.phase == .finishing else { return }
            FilmDiagnostics.record("camera finalization timed out")
            self.file = nil
            self.format = ""
            self.issue = "Camera took too long to finish · retry camera"
            self.preparingCamera = true
            self.phase = .idle
            await self.camera.shutdown()
            self.refreshMovies()
            self.preparingCamera = false
        }
        #endif
    }

    func cameraInterrupted(runtimeError: Bool) {
        FilmDiagnostics.record(runtimeError ? "camera runtime error" : "camera interrupted")
        notice = busy ? "Recording interrupted · open Takes to check the file" : "Camera paused · saved videos are in Takes"
        stop()
        format = ""
        issue = "Camera interrupted · retry camera"
    }

    private func finished(_ url: URL, _ problem: String?) async {
        refreshMovies()
        guard let requested = file, requested.lastPathComponent == url.lastPathComponent else { return }
        finalization?.cancel()
        clear()
        phase = .finishing
        defer { phase = .idle; file = nil }
        // Verify this capture's UUID under our own directory. AVFoundation
        // and a directory enumeration can spell a sandbox URL differently.
        let stored = directory.appendingPathComponent(requested.lastPathComponent)
        let info = try? stored.resourceValues(forKeys: [.fileSizeKey, .isRegularFileKey])
        let exists = info?.isRegularFile == true && (info?.fileSize ?? 0) > 0
        if exists && !movies.contains(where: { $0.lastPathComponent == stored.lastPathComponent }) {
            movies.insert(stored,at:0)
        }
        if problem != nil {
            FilmDiagnostics.record("camera ended with recording error")
            notice = exists ? "Recording interrupted · file kept in Takes" :
                "Recording interrupted before a file was created"
            return
        }
        guard exists else {
            FilmDiagnostics.record("camera file missing or empty")
            notice = "Camera ended before a file was created"
            return
        }
        lastSaved = stored.lastPathComponent
        FilmDiagnostics.record("camera file verified · " + stored.lastPathComponent)
        photos.enqueue([stored])
        notice = photos.allowed ? "Take saved · copying to Photos" : "Take saved · allow Photos in Takes"
    }

    private func refreshMovies() {
        let dates: [URLResourceKey] = [.creationDateKey, .isRegularFileKey]
        let files = (try? FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: dates)) ?? []
        let takes: [(url: URL, created: Date)] = files.compactMap { url in
            guard url.lastPathComponent.hasPrefix("Snappy-"), url.pathExtension == "mov",
                  let attributes = try? url.resourceValues(forKeys: Set(dates)),
                  attributes.isRegularFile == true else { return nil }
            return (url, attributes.creationDate ?? .distantPast)
        }
        movies = takes.sorted {
            if $0.created == $1.created { return $0.url.lastPathComponent < $1.url.lastPathComponent }
            return $0.created > $1.created
        }.map(\.url)
    }

    func importedMovie(_ url: URL) -> Bool { photos.imported.contains(url.lastPathComponent) }

    var unsavedToday: [URL] {
        movies.filter { url in
            guard !importedMovie(url), !photos.exporting.contains(url.lastPathComponent),
                  let created = try? url.resourceValues(forKeys: [.creationDateKey]).creationDate else { return false }
            return Calendar.current.isDateInToday(created)
        }
    }
    func save(_ urls: [URL]) async {
        guard !busy else { return }
        let names = Set(urls.map(\.lastPathComponent))
        let files = movies.filter { names.contains($0.lastPathComponent) && !importedMovie($0) }
        guard !files.isEmpty else { return }
        await photos.request()
        photos.enqueue(files)
        photos.resume(movies)
    }

    func close() {
        visible = false
        if dj.powered { dj.suspend() }
        else { dj.disconnect() }
        stop()
        camera.stop(shutdown: true)
    }
}
