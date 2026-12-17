import CoreGraphics
import CoreML
import CoreVideo
import Foundation
import ImageIO
import Vision

/// Something the robot camera sees: a person, or an object Apple's Vision lifts off its background (a chair, a box, a
/// bag...). Walls and floors are background to Vision, and the few it still returns are dropped (`ObjectFinder.labels`).
/// Coordinates are 0...1 from the picture's top-left corner.
struct SeenObject: Identifiable, Equatable {
    let id: Int
    var person: Bool
    /// One closed line per separate piece of it in the picture.
    var outlines: [[CGPoint]]
    var box: CGRect
    /// Metres along the floor from the lens's point on the floor to where the object stands, from the lowest part of it
    /// in the picture, the lens height and the camera's pitch. Nil when its base is below the picture (`belowView`),
    /// when no part of it is below the horizon, or without a pitch (All fours).
    var range: Double?
    /// Its base is below the picture: it is nearer than the picture's near edge.
    var belowView: Bool
}

/// One frame's people and objects, with their pixels for the tint.
struct ObjectScan: Equatable {
    var objects: [SeenObject] = []
    /// Metres from the lens's point on the floor to the nearest floor in the picture; nil without a pitch.
    var nearEdge: Double?
    /// Each cell of the picture: 0 nothing, 1 an object, 2 a person.
    var mask: [UInt8] = []
    var width = 0, height = 0

    /// The nearest object: its distance, or the near edge for one standing below the picture.
    var nearest: (range: Double, below: Bool)? {
        let below = objects.contains(where: \.belowView)
        if below, let nearEdge { return (nearEdge, true) }
        return objects.compactMap(\.range).min().map { ($0, false) }
    }

    /// The objects' cells as a picture to lay over the camera's. Colours are (red, green, blue), 0...255.
    func tint(object: (UInt8, UInt8, UInt8), person: (UInt8, UInt8, UInt8), alpha: UInt8 = 255) -> CGImage? {
        guard width > 0, mask.count == width * height else { return nil }
        var pixels = [UInt8](repeating: 0, count: mask.count * 4)
        let scale = UInt32(alpha)
        for (index, kind) in mask.enumerated() where kind != 0 {
            let colour = kind == 2 ? person : object
            pixels[index * 4] = UInt8(UInt32(colour.0) * scale / 255)  // premultiplied
            pixels[index * 4 + 1] = UInt8(UInt32(colour.1) * scale / 255)
            pixels[index * 4 + 2] = UInt8(UInt32(colour.2) * scale / 255)
            pixels[index * 4 + 3] = alpha
        }
        guard let provider = CGDataProvider(data: Data(pixels) as CFData) else { return nil }
        return CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: width * 4,
                       space: CGColorSpaceCreateDeviceRGB(),
                       bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue),
                       provider: provider, decode: nil, shouldInterpolate: true, intent: .defaultIntent)
    }
}

/// People and objects in a robot camera frame, from two of Vision's built-in requests (no model to download): person
/// instance masks (up to four people) and foreground instance masks ("lift subject from background"). Distances come
/// from where each one meets the floor, not from a depth model. It only reports: nothing here steers or stops.
enum ObjectFinder {
    /// The grid the two masks are merged on, the camera's 4:3.
    static let width = 192, height = 144
    /// Cells a piece needs to count: a chair leg 2 cm across at 1.5 m still has more.
    static let minCells = 24
    /// Vision lifts a whole picture of plain floor, or a wall, as one "object": nothing that covers this share of the
    /// picture, or reaches from its left edge to its right, is kept. People are kept whatever their size.
    static let maxShare = 0.45
    /// A piece of a person or an object smaller than its largest piece divided by this is dropped (see `scan`).
    static let keepShare = 5

    struct Unavailable: Error {}

    /// Vision's masks for one picture, merged into labels on the grid: people first, then the objects that are not
    /// mostly a person already. Throws only when neither request runs (the simulator may lack them).
    static func labels(jpeg: Data) throws -> (labels: [Int32], people: Int32)? {
        guard let source = CGImageSourceCreateWithData(jpeg as CFData, nil),
              let image = CGImageSourceCreateImageAtIndex(source, 0, nil) else { return nil }
        let handler = VNImageRequestHandler(cgImage: image)
        let peopleRequest = VNGeneratePersonInstanceMaskRequest()
        let objectRequest = VNGenerateForegroundInstanceMaskRequest()
        var failures: [Error] = []
        for request in [peopleRequest, objectRequest] as [VNRequest] {
            prepare(request)
            do { try handler.perform([request]) } catch { failures.append(error) }
        }
        if failures.count == 2 { throw failures[0] }
        return merge(people: peopleRequest.results?.first.map(grid), objects: objectRequest.results?.first.map(grid))
    }

    /// The masks on the grid, as Vision numbers them: 0 background, then 1, 2... per instance.
    static func merge(people: [UInt8]?, objects: [UInt8]?) -> (labels: [Int32], people: Int32) {
        let w = width, h = height, count = w * h
        var labels = [Int32](repeating: 0, count: count)
        var next: Int32 = 1
        func cells(_ mask: [UInt8]) -> [UInt8: [Int]] {
            var found: [UInt8: [Int]] = [:]
            for (index, value) in mask.enumerated() where value != 0 { found[value, default: []].append(index) }
            return found
        }
        if let people {
            for (_, found) in cells(people).sorted(by: { $0.key < $1.key }) where found.count >= minCells {
                for index in found where labels[index] == 0 { labels[index] = next }
                next += 1
            }
        }
        let peopleCount = next - 1
        if let objects {
            for (_, found) in cells(objects).sorted(by: { $0.key < $1.key }) where found.count >= minCells {
                let onPeople = found.filter { labels[$0] != 0 }.count
                let left = found.contains { $0 % w == 0 }, right = found.contains { $0 % w == w - 1 }
                guard onPeople * 2 < found.count, Double(found.count) < maxShare * Double(count), !(left && right) else { continue }
                for index in found where labels[index] == 0 { labels[index] = next }
                next += 1
            }
        }
        return (labels, peopleCount)
    }

    /// An instance mask sampled onto the grid, nearest cell.
    private static func grid(_ observation: VNInstanceMaskObservation) -> [UInt8] {
        let buffer = observation.instanceMask
        CVPixelBufferLockBaseAddress(buffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
        let w = width, h = height
        var cells = [UInt8](repeating: 0, count: w * h)
        guard CVPixelBufferGetPixelFormatType(buffer) == kCVPixelFormatType_OneComponent8,
              let base = CVPixelBufferGetBaseAddress(buffer) else { return cells }
        let mw = CVPixelBufferGetWidth(buffer), mh = CVPixelBufferGetHeight(buffer)
        let row = CVPixelBufferGetBytesPerRow(buffer)
        let bytes = base.assumingMemoryBound(to: UInt8.self)
        for j in 0..<h {
            let y = min(mh - 1, (2 * j + 1) * mh / (2 * h))
            for i in 0..<w {
                cells[j * w + i] = bytes[y * row + min(mw - 1, (2 * i + 1) * mw / (2 * w))]
            }
        }
        return cells
    }

    /// Outlines, boxes and distances for the labelled cells. `pitch` is the camera's angle below level (rad), nil when
    /// the robot is not upright and the floor geometry does not hold.
    static func scan(labels: [Int32], people: Int32, pitch: Double?, lensHeight: Double = NoseCamera.height) -> ObjectScan {
        let w = width, h = height
        var result = ObjectScan(width: w, height: h)
        guard labels.count == w * h else { return result }

        // Where a ray through a point of the picture meets the floor, metres from the lens's point on the floor.
        // x right and y down on a picture plane one unit ahead of the lens.
        func ground(_ x: Double, _ y: Double) -> Double? {
            guard let pitch else { return nil }
            let down = sin(pitch) + y * cos(pitch)
            guard down > 0.02 else { return nil }  // at or above the horizon
            let reach = lensHeight / down
            return hypot(reach * (cos(pitch) - y * sin(pitch)), reach * x)
        }
        result.nearEdge = ground(0, 0.5 / NoseCamera.focalY)

        // Each label's 4-connected pieces. Vision's masks come with specks round the edges of a person or an object,
        // and with stray patches away from it: on a robot camera frame (2026-12-15) the one person's mask also held a
        // patch of plain wall a sixth of its size. A piece is kept if it has `minCells` and at least a fifth of the
        // cells of its label's largest piece; the rest are dropped before anything is drawn or measured.
        var labels = labels
        var found: [Int32: [[Int]]] = [:]
        var seen = [Bool](repeating: false, count: w * h)
        var stack: [Int] = []
        for seed in 0..<(w * h) where labels[seed] != 0 && !seen[seed] {
            let label = labels[seed]
            var cells: [Int] = []
            seen[seed] = true
            stack.append(seed)
            while let p = stack.popLast() {
                cells.append(p)
                let x = p % w
                for q in [x > 0 ? p - 1 : -1, x < w - 1 ? p + 1 : -1, p - w, p + w] where q >= 0 && q < w * h {
                    if !seen[q] && labels[q] == label { seen[q] = true; stack.append(q) }
                }
            }
            found[label, default: []].append(cells)
        }
        var pieces: [Int32: [Int]] = [:]  // the kept pieces, by their first cell
        for (label, list) in found {
            let largest = list.map(\.count).max() ?? 0
            for cells in list {
                if cells.count >= minCells && cells.count * keepShare >= largest {
                    pieces[label, default: []].append(cells[0])
                } else {
                    for p in cells { labels[p] = 0 }
                }
            }
        }
        result.mask = labels.map { $0 == 0 ? 0 : $0 <= people ? 2 : 1 }

        for label in pieces.keys.sorted() {
            var x0 = w, x1 = -1, y0 = h, y1 = -1
            var lowest = [Int](repeating: -1, count: w)
            for p in 0..<(w * h) where labels[p] == label {
                let x = p % w, y = p / w
                x0 = min(x0, x); x1 = max(x1, x); y0 = min(y0, y); y1 = max(y1, y)
                lowest[x] = max(lowest[x], y)
            }
            guard x1 >= 0 else { continue }
            let belowView = lowest.contains(h - 1)
            // Each column's lowest cell stands on the floor at its lower edge; a stray cell or two does not decide.
            var ranges: [Double] = []
            if !belowView {
                for (i, j) in lowest.enumerated() where j >= 0 {
                    let x = ((Double(i) + 0.5) / Double(w) - 0.5) / NoseCamera.focalX
                    let y = (Double(j + 1) / Double(h) - 0.5) / NoseCamera.focalY
                    if let range = ground(x, y) { ranges.append(range) }
                }
            }
            ranges.sort()
            let lines = pieces[label]!.map { start in
                FloorScan.outline(labels, w, h, label: label, start: start)
                    .map { CGPoint(x: $0.x / Double(w), y: $0.y / Double(h)) }
            }
            result.objects.append(SeenObject(
                id: result.objects.count, person: label <= people, outlines: lines,
                box: CGRect(x: Double(x0) / Double(w), y: Double(y0) / Double(h),
                            width: Double(x1 - x0 + 1) / Double(w), height: Double(y1 - y0 + 1) / Double(h)),
                range: ranges.isEmpty ? nil : ranges[ranges.count / 10], belowView: belowView))
        }
        return result
    }

    /// The whole reading of one frame.
    static func find(jpeg: Data, pitch: Double?, lensHeight: Double = NoseCamera.height) throws -> ObjectScan? {
        try labels(jpeg: jpeg).map { scan(labels: $0.labels, people: $0.people, pitch: pitch, lensHeight: lensHeight) }
    }

    /// One reading of a small gray picture, while the status says the finder is starting: Vision loads its models on
    /// the first request. Throws when neither request runs on this device.
    static func warmUp() throws {
        let context = CGContext(data: nil, width: 64, height: 48, bitsPerComponent: 8, bytesPerRow: 0,
                                space: CGColorSpaceCreateDeviceRGB(),
                                bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)
        context?.setFillColor(gray: 0.5, alpha: 1)
        context?.fill(CGRect(x: 0, y: 0, width: 64, height: 48))
        guard let image = context?.makeImage() else { return }
        let handler = VNImageRequestHandler(cgImage: image)
        var failures = 0
        for request in [VNGeneratePersonInstanceMaskRequest(), VNGenerateForegroundInstanceMaskRequest()] as [VNRequest] {
            prepare(request)
            do { try handler.perform([request]) } catch { failures += 1 }
        }
        if failures == 2 { throw Unavailable() }
    }

    /// In the simulator Vision picks its GPU, where neither request runs ("Could not create inference context"). The
    /// person request runs on its CPU; the object request offers only the GPU there, so the simulator finds people only
    /// (checked 2026-12-15, Xcode 27, iOS 27 simulator).
    private static func prepare(_ request: VNRequest) {
        #if targetEnvironment(simulator)
        let cpu = (try? request.supportedComputeStageDevices)?[.main]?.first { device in
            if case .cpu = device { return true } else { return false }
        }
        if let cpu { request.setComputeDevice(cpu, for: .main) }
        #endif
    }
}
