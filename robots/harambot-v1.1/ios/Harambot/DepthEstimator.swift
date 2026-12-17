import Accelerate
import CoreGraphics
import CoreML
import CoreVideo
import Foundation
import ImageIO

/// Relative inverse depth of one picture, row-major from the top-left. Larger is nearer. The scale is the
/// model's own and changes from frame to frame: read it against the floor in the same picture (FloorScan).
struct DepthMap {
    let width, height: Int
    var values: [Float]
}

/// Apple's Core ML build of Depth Anything V2 Small (Apache-2.0, huggingface.co/apple/coreml-depth-anything-v2-small).
/// The package is not in git: ios/fetch_depth_model.sh puts it in ios/Harambot, where Xcode compiles it into the app.
final class DepthEstimator: @unchecked Sendable {
    static let name = "DepthAnythingV2SmallF16"
    private let model: MLModel
    private let input: String, output: String
    private let width, height: Int

    init(contentsOf url: URL, units: MLComputeUnits = .all) throws {
        let configuration = MLModelConfiguration()
        configuration.computeUnits = units
        model = try MLModel(contentsOf: url, configuration: configuration)
        let description = model.modelDescription
        guard let image = description.inputDescriptionsByName.first(where: { $0.value.type == .image }),
              let size = image.value.imageConstraint,
              let depth = description.outputDescriptionsByName.first(where: { $0.value.type == .image }) else {
            throw CocoaError(.coderInvalidValue)
        }
        input = image.key
        output = depth.key
        width = size.pixelsWide
        height = size.pixelsHigh
    }

    /// The model compiled into the app, loaded and run once so the first camera frame is not the slow one; nil in a
    /// build made without it. Throws when the model is there but Core ML cannot load it.
    static func bundled() throws -> DepthEstimator? {
        guard let url = Bundle.main.url(forResource: name, withExtension: "mlmodelc") else { return nil }
        // The CPU alone. Timed on the iPhone 11 Pro Max (A13, iOS 27.0), 2026-12-15, a 640x480 camera picture:
        //   .cpuOnly     loads in 0.74 s, then 0.165 s a frame;
        //   .cpuAndGPU   loads in 1.68 s, 5.5 s for the first frame, then 0.45-0.50 s a frame;
        //   .all         (Core ML's default, which compiles the model for the Neural Engine first) was still
        //                loading about 4.5 min later, when the test stopped. The app used
        //                it before 2026-12-15 and sat at "Starting…".
        // The simulator has no Neural Engine, and its GPU path takes 3-9 s a frame (2026-12-14): 0.6 s on its CPU.
        let estimator = try DepthEstimator(contentsOf: url, units: .cpuOnly)
        estimator.warmUp()
        return estimator
    }

    /// One reading of a blank picture, while the status still says the model is loading: on the GPU the first
    /// prediction is the slow one (5.5 s against 0.45 s on the iPhone 11), on the CPU it costs one frame.
    func warmUp() {
        guard let context = CGContext(data: nil, width: 64, height: 48, bitsPerComponent: 8, bytesPerRow: 0,
                                      space: CGColorSpaceCreateDeviceRGB(),
                                      bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else { return }
        context.setFillColor(gray: 0.5, alpha: 1)
        context.fill(CGRect(x: 0, y: 0, width: 64, height: 48))
        if let image = context.makeImage() { _ = depth(image) }
    }

    /// Half the model's resolution (259 x 196 for the 518 x 392 model): each value averages four outputs.
    func depth(jpeg: Data) -> DepthMap? {
        guard let source = CGImageSourceCreateWithData(jpeg as CFData, nil),
              let image = CGImageSourceCreateImageAtIndex(source, 0, nil) else { return nil }
        return depth(image)
    }

    func depth(_ image: CGImage) -> DepthMap? {
        var buffer: CVPixelBuffer?
        let attributes = [kCVPixelBufferCGImageCompatibilityKey: true,
                          kCVPixelBufferCGBitmapContextCompatibilityKey: true] as CFDictionary
        guard CVPixelBufferCreate(nil, width, height, kCVPixelFormatType_32BGRA, attributes, &buffer) == kCVReturnSuccess,
              let buffer else { return nil }
        CVPixelBufferLockBaseAddress(buffer, [])
        // The camera's 4:3 picture fills the model's 518 x 392 input; FloorScan allows for the 1 % stretch.
        let context = CGContext(data: CVPixelBufferGetBaseAddress(buffer), width: width, height: height,
                                bitsPerComponent: 8, bytesPerRow: CVPixelBufferGetBytesPerRow(buffer),
                                space: CGColorSpaceCreateDeviceRGB(),
                                bitmapInfo: CGImageAlphaInfo.noneSkipFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue)
        context?.interpolationQuality = .medium
        context?.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
        CVPixelBufferUnlockBaseAddress(buffer, [])
        guard context != nil,
              let features = try? MLDictionaryFeatureProvider(dictionary: [input: MLFeatureValue(pixelBuffer: buffer)]),
              let result = try? model.prediction(from: features),
              let depth = result.featureValue(for: output)?.imageBufferValue else { return nil }
        return Self.halved(depth)
    }

    private static func halved(_ buffer: CVPixelBuffer) -> DepthMap? {
        CVPixelBufferLockBaseAddress(buffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
        let w = CVPixelBufferGetWidth(buffer), h = CVPixelBufferGetHeight(buffer)
        guard let base = CVPixelBufferGetBaseAddress(buffer), w >= 2, h >= 2 else { return nil }
        var full = [Float](repeating: 0, count: w * h)
        let converted: vImage_Error = full.withUnsafeMutableBytes { bytes in
            var destination = vImage_Buffer(data: bytes.baseAddress, height: vImagePixelCount(h),
                                            width: vImagePixelCount(w), rowBytes: w * 4)
            var source = vImage_Buffer(data: base, height: vImagePixelCount(h), width: vImagePixelCount(w),
                                       rowBytes: CVPixelBufferGetBytesPerRow(buffer))
            switch CVPixelBufferGetPixelFormatType(buffer) {
            case kCVPixelFormatType_OneComponent16Half, kCVPixelFormatType_DepthFloat16, kCVPixelFormatType_DisparityFloat16:
                return vImageConvert_Planar16FtoPlanarF(&source, &destination, 0)
            case kCVPixelFormatType_OneComponent32Float, kCVPixelFormatType_DepthFloat32, kCVPixelFormatType_DisparityFloat32:
                return vImageCopyBuffer(&source, &destination, 4, 0)
            default:
                return kvImageInvalidImageFormat
            }
        }
        guard converted == kvImageNoError else { return nil }
        let width = w / 2, height = h / 2
        var values = [Float](repeating: 0, count: width * height)
        for y in 0..<height {
            let top = 2 * y * w, bottom = top + w
            for x in 0..<width {
                let i = 2 * x
                values[y * width + x] = 0.25 * (full[top + i] + full[top + i + 1] + full[bottom + i] + full[bottom + i + 1])
            }
        }
        return DepthMap(width: width, height: height, values: values)
    }
}
