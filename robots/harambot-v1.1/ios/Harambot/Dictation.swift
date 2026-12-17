import AVFoundation
import Speech

/// AI mode's voice while the GPT realtime voice is off (the Mac bridge's `--voice dictation`): the iPhone transcribes
/// the operator with Apple's speech recognition, on the device where it can, and reads the agent's answers aloud.
/// A pause ends a request; a cancel word ends it at once. The microphone is muted while the phone speaks, so it never
/// transcribes itself.
@MainActor
final class Dictation: NSObject, AVSpeechSynthesizerDelegate {
    enum Failure: Error { case unavailable }

    /// The microphone's buffers go to the current request, from the audio thread.
    private final class Feed: @unchecked Sendable {
        private let lock = NSLock()
        private var request: SFSpeechAudioBufferRecognitionRequest?

        func set(_ request: SFSpeechAudioBufferRecognitionRequest?) {
            lock.lock()
            self.request = request
            lock.unlock()
        }

        func append(_ buffer: AVAudioPCMBuffer) {
            lock.lock()
            let request = request
            lock.unlock()
            request?.append(buffer)
        }
    }

    private static let pause: Duration = .milliseconds(1300)
    private static let cancelWords: Set<String> = ["stop", "cancel", "freeze", "halt", "abort", "arrête", "arrêter",
                                                   "arrêtez", "annule", "annuler", "annulez"]
    private let recognizer = SFSpeechRecognizer()  // the phone's language
    private let engine = AVAudioEngine()
    private let feed = Feed()
    private let voice = AVSpeechSynthesizer()
    private var task: SFSpeechRecognitionTask?
    private var generation = 0
    private var words = ""
    private var changed = ContinuousClock.now
    private var listening = ContinuousClock.now
    private var quickFailures = 0
    private var watcher: Task<Void, Never>?
    private var heard: (String) -> Void = { _ in }
    private var said: (String) -> Void = { _ in }
    private var failed: (String) -> Void = { _ in }

    static func authorize() async -> Bool {
        await withCheckedContinuation { done in
            SFSpeechRecognizer.requestAuthorization { done.resume(returning: $0 == .authorized) }
        }
    }

    /// `heard`: the words so far; `said`: a finished request; `failed`: why dictation stopped.
    func start(heard: @escaping (String) -> Void, said: @escaping (String) -> Void,
               failed: @escaping (String) -> Void) throws {
        guard recognizer?.isAvailable == true else { throw Failure.unavailable }
        self.heard = heard
        self.said = said
        self.failed = failed
        voice.delegate = self
        let session = AVAudioSession.sharedInstance()
        try session.setCategory(.playAndRecord, mode: .default, options: [.defaultToSpeaker])
        try session.setActive(true)
        Self.tap(engine.inputNode, into: feed)
        engine.prepare()
        try engine.start()
        listen()
        watcher = Task { [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(for: .milliseconds(200))
                guard let self else { return }
                if !words.isEmpty && ContinuousClock.now - changed > Self.pause { finish() }
            }
        }
    }

    func speak(_ text: String) {
        guard engine.isRunning, !text.isEmpty else { return }
        mute()
        voice.speak(AVSpeechUtterance(string: text))
    }

    func stop() {
        watcher?.cancel()
        watcher = nil
        mute()
        if engine.isRunning { engine.stop() }
        engine.inputNode.removeTap(onBus: 0)
        voice.stopSpeaking(at: .immediate)
        try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
    }

    private func mute() {
        generation += 1
        task?.cancel()
        task = nil
        feed.set(nil)
        words = ""
    }

    /// A fresh recognition task per request (Apple limits one to about a minute).
    private func listen() {
        mute()
        guard let recognizer, engine.isRunning, !voice.isSpeaking else { return }
        let request = SFSpeechAudioBufferRecognitionRequest()
        request.shouldReportPartialResults = true
        request.taskHint = .dictation
        request.addsPunctuation = true
        if recognizer.supportsOnDeviceRecognition { request.requiresOnDeviceRecognition = true }
        feed.set(request)
        listening = .now
        let generation = generation
        task = Self.recognize(recognizer, request) { [weak self] text, ended in
            Task { @MainActor in self?.update(generation, text, ended) }
        }
    }

    private func update(_ generation: Int, _ text: String?, _ ended: Bool) {
        guard generation == self.generation else { return }
        if let text, !text.isEmpty, text != words {
            words = text
            changed = .now
            quickFailures = 0
            heard(text)
            let spoken = text.lowercased().components(separatedBy: CharacterSet.letters.inverted)
            if spoken.contains(where: Self.cancelWords.contains) { finish() }
        }
        guard ended, generation == self.generation else { return }
        // The recognizer ended this task: a final result, silence or an error. Hand over what was said, listen again.
        if !words.isEmpty { finish(); return }
        quickFailures = ContinuousClock.now - listening < .seconds(1) ? quickFailures + 1 : 0
        if quickFailures > 5 {
            failed("Dictation stopped working on this iPhone. AI mode ended.")
            return
        }
        Task { [weak self] in
            try? await Task.sleep(for: .milliseconds(300))
            self?.listen()
        }
    }

    private func finish() {
        let request = words.trimmingCharacters(in: .whitespacesAndNewlines)
        listen()
        if !request.isEmpty { said(request) }
    }

    nonisolated private static func tap(_ input: AVAudioInputNode, into feed: Feed) {
        input.installTap(onBus: 0, bufferSize: 1024, format: input.outputFormat(forBus: 0)) { buffer, _ in
            feed.append(buffer)
        }
    }

    nonisolated private static func recognize(_ recognizer: SFSpeechRecognizer,
                                              _ request: SFSpeechAudioBufferRecognitionRequest,
                                              report: @escaping @Sendable (String?, Bool) -> Void)
        -> SFSpeechRecognitionTask {
        recognizer.recognitionTask(with: request) { result, error in
            report(result?.bestTranscription.formattedString, error != nil || result?.isFinal == true)
        }
    }

    nonisolated func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didFinish utterance: AVSpeechUtterance) {
        Task { @MainActor in self.spoken() }
    }

    nonisolated func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didCancel utterance: AVSpeechUtterance) {
        Task { @MainActor in self.spoken() }
    }

    private func spoken() {
        if !voice.isSpeaking { listen() }
    }
}
