import AVFoundation
import Photos
import SwiftUI

/// The preview layer and file output share the same 1x lens, orientation and 16:9 format.
/// The framing graphics are SwiftUI siblings of the preview and never enter the movie.
struct PhonePreview: UIViewRepresentable {
    let session: AVCaptureSession
    final class Surface: UIView {
        override class var layerClass: AnyClass { AVCaptureVideoPreviewLayer.self }
        var preview: AVCaptureVideoPreviewLayer { layer as! AVCaptureVideoPreviewLayer }
    }
    func makeUIView(context: Context) -> Surface {
        let v = Surface()
        v.preview.videoGravity = .resizeAspect
        return v
    }
    func updateUIView(_ view: Surface, context: Context) {
        if view.preview.session !== session { view.preview.session = session }
        guard let link = view.preview.connection else { return }
        if link.videoRotationAngle != 90, link.isVideoRotationAngleSupported(90) {
            link.videoRotationAngle = 90
        }
        if link.isVideoStabilizationSupported, link.preferredVideoStabilizationMode != .standard,
           let device = (link.inputPorts.first?.input as? AVCaptureDeviceInput)?.device,
           device.activeFormat.isVideoStabilizationModeSupported(.standard) {
            link.preferredVideoStabilizationMode = .standard
        }
    }
}

// Configure and start on a serial queue so the paired remote can keep sending heartbeats.
final class FilmCamera: NSObject, AVCaptureFileOutputRecordingDelegate, @unchecked Sendable {
    let session = AVCaptureSession()
    private let movie = AVCaptureMovieFileOutput()
    private let queue = DispatchQueue(label: "Snappy.film")
    private var lens: AVCaptureDevice?
    private var pending: URL?
    private var stopRequested = false
    var onStart: (@MainActor (URL) -> Void)?
    var onFinish: (@MainActor (URL, String?) -> Void)?

    @MainActor
    func prepareForFilm(powered: Bool) async throws -> String {
        // Permission prompts can deactivate Film and interrupt the control links.
        if powered && (AVCaptureDevice.authorizationStatus(for: .video) == .notDetermined ||
                       AVCaptureDevice.authorizationStatus(for: .audio) == .notDetermined) {
            throw Failure.torqueOn
        }
        guard await AVCaptureDevice.requestAccess(for: .video) else { throw Failure.permission }
        try Task.checkCancellation()
        let mic = await AVCaptureDevice.requestAccess(for: .audio)
        try Task.checkCancellation()
        return try await prepare(microphone: mic)
    }

    private func prepare(microphone: Bool) async throws -> String {
        try await withCheckedThrowingContinuation { continuation in
            queue.async {
                do {
                    if self.lens == nil { try self.configure(microphone: microphone) }
                    self.session.startRunning()
                    guard self.session.isRunning, let device = self.lens,
                          let video = self.movie.connection(with: .video) else { throw Failure.unavailable }
                    let active = device.activeFormat
                    let size = active.formatDescription.dimensions
                    let fps = 1 / device.activeVideoMinFrameDuration.seconds
                    let rate = fps.isFinite ? String(Int(fps.rounded())) : "–"
                    let quality = size.width == 3840 ? "4K" : "HD"
                    let stabilization = video.activeVideoStabilizationMode == .off ? "" : " · Stabilized"
                    let audio = self.movie.connection(with: .audio) == nil ? " · Muted" : ""
                    continuation.resume(returning: "\(quality) · \(rate) fps" + stabilization + audio)
                } catch { continuation.resume(throwing: error) }
            }
        }
    }

    private enum Failure: LocalizedError {
        case unavailable, torqueOn, permission
        var errorDescription: String? {
            switch self {
            case .unavailable: return "Couldn’t open the rear camera. Close other camera apps and try again."
            case .torqueOn: return "Switch off both robots before granting camera access."
            case .permission: return "Allow Camera in Settings to film."
            }
        }
    }

    private func configure(microphone: Bool) throws {
        session.beginConfiguration()
        defer {
            if self.lens == nil {
                for input in session.inputs { session.removeInput(input) }
                for output in session.outputs { session.removeOutput(output) }
            }
            session.commitConfiguration()
        }
        guard let device = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back)
        else { throw Failure.unavailable }
        let lens = try AVCaptureDeviceInput(device: device)
        guard session.canAddInput(lens) else { throw Failure.unavailable }
        session.addInput(lens)
        if microphone, let mic = AVCaptureDevice.default(for: .audio),
           let input = try? AVCaptureDeviceInput(device: mic), session.canAddInput(input) {
            session.addInput(input)
        }
        guard session.canAddOutput(movie) else { throw Failure.unavailable }
        session.addOutput(movie)
        for (width, fps) in [(3840, 60), (3840, 30), (1920, 60), (1920, 30)] {
            let candidates = device.formats.filter { f in
                let size = f.formatDescription.dimensions
                return size.width == width && size.height * 16 == size.width * 9 &&
                    f.videoSupportedFrameRateRanges.contains { $0.minFrameRate <= Double(fps) && $0.maxFrameRate >= Double(fps) }
            }
            guard let match = candidates.first(where: { $0.isVideoStabilizationModeSupported(.standard) })
                ?? candidates.first else { continue }
            try device.lockForConfiguration()
            device.activeFormat = match
            let interval = CMTime(value: 1, timescale: CMTimeScale(fps))
            device.activeVideoMinFrameDuration = interval
            device.activeVideoMaxFrameDuration = interval
            device.videoZoomFactor = 1
            if device.isFocusModeSupported(.continuousAutoFocus) { device.focusMode = .continuousAutoFocus }
            if device.isExposureModeSupported(.continuousAutoExposure) { device.exposureMode = .continuousAutoExposure }
            device.unlockForConfiguration()
            guard let link = movie.connection(with: .video), link.isVideoRotationAngleSupported(90)
            else { throw Failure.unavailable }
            link.videoRotationAngle = 90
            if link.isVideoStabilizationSupported, match.isVideoStabilizationModeSupported(.standard) {
                link.preferredVideoStabilizationMode = .standard
            }
            if movie.availableVideoCodecTypes.contains(.hevc) {
                movie.setOutputSettings([AVVideoCodecKey: AVVideoCodecType.hevc], for: link)
            }
            self.lens = device
            return
        }
        throw Failure.unavailable
    }

    /// Show what the file reports even if the device negotiated a different frame rate.
    static func recordedFormat(_ url: URL) async -> String? {
        let asset = AVURLAsset(url: url)
        guard let track = try? await asset.loadTracks(withMediaType: .video).first,
              let (size, fps) = try? await track.load(.naturalSize, .nominalFrameRate),
              fps.isFinite, fps > 0 else { return nil }
        let width = Int(min(size.width, size.height))
        let height = Int(max(size.width, size.height))
        let rate = fps.formatted(.number.precision(.fractionLength(0...2)))
        return "\(width)×\(height) · \(rate) fps"
    }

    var recording: Bool { movie.isRecording && session.isRunning && !session.isInterrupted }

    func capture(_ url: URL) {
        queue.async {
            guard self.session.isRunning, !self.session.isInterrupted, !self.movie.isRecording, self.pending == nil else {
                Task { @MainActor in self.onFinish?(url, "Camera unavailable") }
                return
            }
            self.pending = url
            self.stopRequested = false
            self.movie.startRecording(to: url, recordingDelegate: self)
        }
    }

    func stop(shutdown: Bool = false) {
        queue.async { self.stopOnQueue(shutdown: shutdown) }
    }

    func shutdown() async {
        await withCheckedContinuation { (complete: CheckedContinuation<Void, Never>) in
            queue.async {
                self.stopOnQueue(shutdown: true)
                self.pending = nil
                complete.resume()
            }
        }
    }

    private func stopOnQueue(shutdown: Bool) {
        stopRequested = true
        if movie.isRecording { movie.stopRecording() }
        if shutdown && session.isRunning { session.stopRunning() }
    }

    func fileOutput(_ output: AVCaptureFileOutput, didStartRecordingTo url: URL, from connections: [AVCaptureConnection]) {
        queue.async {
            guard self.pending == url else { return }
            if self.stopRequested {
                self.movie.stopRecording()
            } else {
                Task { @MainActor in self.onStart?(url) }
            }
        }
    }

    func fileOutput(_ output: AVCaptureFileOutput, didFinishRecordingTo url: URL,
                    from connections: [AVCaptureConnection], error: Error?) {
        let success = error == nil || (error as NSError?)?.userInfo[AVErrorRecordingSuccessfullyFinishedKey] as? Bool == true
        let problem = success ? nil : error?.localizedDescription
        queue.async {
            if self.pending == url { self.pending = nil }
            Task { @MainActor in self.onFinish?(url, problem) }
        }
    }

    static var canAutoImport: Bool {
        let access = PHPhotoLibrary.authorizationStatus(for: .addOnly)
        return access == .authorized || access == .limited
    }

    static var needsPhotoPrompt: Bool {
        PHPhotoLibrary.authorizationStatus(for: .addOnly) == .notDetermined
    }

    static func requestPhotos() async {
        if needsPhotoPrompt { _ = await PHPhotoLibrary.requestAuthorization(for: .addOnly) }
    }

    static func save(_ url: URL) async throws {
        // A system prompt here could interrupt a linked take or a handoff.
        guard canAutoImport else { throw CocoaError(.fileWriteNoPermission) }
        try await PHPhotoLibrary.shared().performChanges {
            let asset = PHAssetCreationRequest.forAsset()
            asset.creationDate = try? url.resourceValues(forKeys: [.creationDateKey]).creationDate
            let options = PHAssetResourceCreationOptions()
            options.originalFilename = url.lastPathComponent
            options.shouldMoveFile = false
            asset.addResource(with: .video, fileURL: url, options: options)
        }
    }
}
