import CoreGraphics
import Foundation
import Observation
import os

/// Harambot's nose camera. On the robot it is a Raspberry Pi Camera Module v1 (OV5647: 3.60 mm lens, 1.4 µm pixels),
/// not the Module 3 Wide of the parts sheet. The Pi streams its 4x4-binned 640x480 mode, which reads 2560x1920 of the
/// 2592x1944 sensor (rpicam-hello --list-cameras, 2026-12-14): 5.6 µm a pixel, 643 px, 53 x 41 degrees.
enum NoseCamera {
    /// Focal length over the picture's width and over its height.
    static let focalX = 3.60 / (0.0014 * 4) / 640
    static let focalY = 3.60 / (0.0014 * 4) / 480
    static let halfView = atan(0.5 / focalX)
    /// The lens above the floor in Stand, m. The CAD has 0.285 m on straight legs; Stand's bent knees lower it (estimate).
    static let height = 0.275
    /// The lens ahead of the torso's axis, m (CAD: head centre 12 mm forward, the nose 50 mm further).
    static let ahead = 0.062
    /// The lens below level with the neck at zero and the torso upright, rad (NOSE_DIR in mico_robot.py).
    static let mountPitch = 33.4 * Double.pi / 180
    /// Obstacle view: the head this much higher, as a fraction of the Pi's 30 degree neck pitch axis (8 degrees).
    /// At the mount's 33 degrees the picture ends 1.2 m ahead; 8 degrees higher it reaches about 3 m.
    static let look = -0.27
    static let lookPitch = mountPitch + look * 30 * Double.pi / 180
}

/// A point on the floor to keep off, in metres from the torso's axis: ahead of it and to its left.
struct Hazard: Equatable {
    var forward, left: Double
    var range: Double { hypot(forward, left) }
}

/// One detected object in the picture, 0...1 from the picture's top-left corner: its edge as a closed line and the
/// box round it.
struct ObstacleOutline: Identifiable, Equatable {
    let id: Int
    var points: [CGPoint]
    var box: CGRect
    /// Metres from the lens's point on the floor to the object's nearest part.
    var range: Double
    /// Part of it stands in the strip of floor the robot would walk straight ahead.
    var inPath: Bool
}

/// One camera frame read for obstacles. The depth model gives relative inverse depth, whose scale and offset change
/// with every picture; the floor under the robot fixes both. Over a flat floor inverse depth is a plane across the
/// picture, so the plane is fitted first and everything standing proud of it is an obstacle. The plane gives the
/// camera's roll; its pitch comes from the robot (the picture alone cannot separate pitch from the model's offset),
/// and with the lens height that turns each pixel into metres.
struct FloorScan {
    var outlines: [ObstacleOutline] = []
    /// The nearest point per 3 degree sector, for steering.
    var hazards: [Hazard] = []
    /// False when no floor was found at the bottom of the picture: something fills the view, or the view is not of a floor.
    var floor = false
    var roll = 0.0
    /// Metres from the torso's axis to the nearest floor in the picture. Low things nearer than this are out of view.
    var nearEdge = 0.0
    /// The objects' pixels, row by row: 0 none, 1 beside the path, 2 in it.
    var mask: [UInt8] = []
    var width = 0, height = 0

    // Taller than this is passed under: the head's top is 0.38 m up. Lower than `low` is walked over.
    static let clearance = 0.45, low = 0.035
    static let reach = 2.5  // m: nothing further is reported
    static let sector = 3.0 * Double.pi / 180
    private static let sectors = 32
    private static let minArea = 30  // px of 259 x 196: a 2 cm chair leg at 1.5 m still covers more

    private struct Plane {
        var a = 0.0, b = 0.0, c = 0.0
        func at(_ x: Double, _ y: Double) -> Double { a * x + b * y + c }
        /// The floor rises to the picture's bottom and the camera rolls less than 20 degrees.
        var plausible: Bool { b > 0 && abs(a) <= 0.36 * b }
    }

    static func scan(_ depth: DepthMap, pitch: Double, lensHeight: Double = NoseCamera.height) -> FloorScan {
        let w = depth.width, h = depth.height
        var result = FloorScan()
        guard w >= 32, h >= 24, depth.values.count == w * h, (0.09...1.2).contains(pitch) else { return result }
        // Rays through the pixel centres: x to the right, y down, 1 forward.
        let xs = (0..<w).map { ((Double($0) + 0.5) / Double(w) - 0.5) / NoseCamera.focalX }
        let ys = (0..<h).map { ((Double($0) + 0.5) / Double(h) - 0.5) / NoseCamera.focalY }
        guard let (plane, rms) = floorPlane(depth, xs, ys) else { return result }

        // depth = S (n . ray) + t on the floor, with n the floor's unit normal seen from the camera and S the model's
        // scale over the lens height. The fit has S nx, S ny and S nz + t; the pitch gives nz and so separates t.
        let scale = hypot(plane.a, plane.b) / cos(pitch)
        let offset = plane.c - scale * sin(pitch)
        let n = (plane.a / scale, plane.b / scale, sin(pitch))
        // Level axes on the floor: straight ahead of the camera, and to its right.
        let f = (-n.0 * n.2 / cos(pitch), -n.1 * n.2 / cos(pitch), cos(pitch))
        let r = (n.1 * f.2 - n.2 * f.1, n.2 * f.0 - n.0 * f.2, n.0 * f.1 - n.1 * f.0)
        let proud = max(0.02, 3 * rms)
        result.floor = true
        result.roll = atan2(plane.a, plane.b)
        result.nearEdge = lensHeight / tan(min(1.5, pitch + atan(0.5 / NoseCamera.focalY))) + NoseCamera.ahead

        var mask = [Bool](repeating: false, count: w * h), base = mask
        var forward = [Float](repeating: 0, count: w * h), left = forward
        let faint = max(0.008, 1.5 * rms)
        for j in 0..<h {
            let y = ys[j]
            for i in 0..<w {
                let x = xs[i], index = j * w + i
                let value = Double(depth.values[index]), ground = plane.at(x, y)
                let inverse = value - offset
                guard value - ground > faint, inverse > 1e-3 * scale else { continue }
                // Along one ray, height over the floor falls from the lens height to zero as the depth reaches the floor's.
                let height = lensHeight * (1 - (ground - offset) / inverse)
                let z = lensHeight * scale / inverse
                let ahead = z * (x * f.0 + y * f.1 + f.2)
                guard height > 0.008, height < clearance, ahead > 0, ahead < reach else { continue }
                base[index] = true
                guard value - ground > proud, height > low else { continue }
                mask[index] = true
                forward[index] = Float(ahead + NoseCamera.ahead)
                left[index] = Float(-z * (x * r.0 + y * r.1 + r.2))
            }
        }

        // Objects: 4-connected regions of the mask, largest first. Specks are dropped.
        var labels = [Int32](repeating: 0, count: w * h)
        var regions: [(label: Int32, start: Int, pixels: [Int])] = []
        var stack: [Int] = []
        for seed in 0..<(w * h) where mask[seed] && labels[seed] == 0 {
            let label = Int32(regions.count + 1)
            var pixels: [Int] = []
            labels[seed] = label
            stack.append(seed)
            while let p = stack.popLast() {
                pixels.append(p)
                let x = p % w
                if x > 0, mask[p - 1], labels[p - 1] == 0 { labels[p - 1] = label; stack.append(p - 1) }
                if x < w - 1, mask[p + 1], labels[p + 1] == 0 { labels[p + 1] = label; stack.append(p + 1) }
                if p >= w, mask[p - w], labels[p - w] == 0 { labels[p - w] = label; stack.append(p - w) }
                if p < w * (h - 1), mask[p + w], labels[p + w] == 0 { labels[p + w] = label; stack.append(p + w) }
            }
            regions.append((label, seed, pixels))
        }
        let kept = regions.filter { $0.pixels.count >= minArea }.sorted { $0.pixels.count > $1.pixels.count }.prefix(16)
        // For the picture only, each object is carried down to where it stands: the lowest centimetres of anything
        // are too near the floor to count as an obstacle, and an outline that stops short of the floor looks wrong.
        var feet = [Int32: [Int]]()
        for region in kept {
            for p in region.pixels {
                var q = p + w, rows = 0
                while q < w * h, rows < 14, !mask[q], base[q], labels[q] == 0 {
                    labels[q] = region.label
                    feet[region.label, default: []].append(q)
                    q += w
                    rows += 1
                }
            }
        }

        // Per sector the third nearest pixel: one or two stray pixels do not make an obstacle.
        var nearest = [[(range: Float, pixel: Int)]](repeating: [], count: sectors)
        result.mask = [UInt8](repeating: 0, count: w * h)
        result.width = w
        result.height = h
        let strip = Float(ObstaclePilot.halfWidth), far = Float(ObstaclePilot.open + 0.5)
        for region in kept {
            var ranges: [Float] = []
            ranges.reserveCapacity(region.pixels.count)
            var x0 = w, x1 = 0, y0 = h, y1 = 0, inStrip = 0
            for p in region.pixels {
                let range = hypot(forward[p], left[p])
                ranges.append(range)
                x0 = min(x0, p % w); x1 = max(x1, p % w); y0 = min(y0, p / w); y1 = max(y1, p / w)
                if abs(left[p]) < strip, forward[p] < far { inStrip += 1 }
                let bearing = atan2(Double(left[p]), Double(forward[p]))
                let bin = Int((bearing / sector + Double(sectors) / 2).rounded(.down))
                guard bin >= 0, bin < sectors else { continue }
                if nearest[bin].count < 3 {
                    nearest[bin].append((range, p))
                    nearest[bin].sort { $0.range < $1.range }
                } else if range < nearest[bin][2].range {
                    nearest[bin][2] = (range, p)
                    nearest[bin].sort { $0.range < $1.range }
                }
            }
            ranges.sort()
            let inPath = inStrip >= max(3, region.pixels.count / 50)
            for p in region.pixels { result.mask[p] = inPath ? 2 : 1 }
            for p in feet[region.label] ?? [] {
                result.mask[p] = inPath ? 2 : 1
                y1 = max(y1, p / w)
            }
            let line = outline(labels, w, h, label: region.label, start: region.start)
            result.outlines.append(ObstacleOutline(
                id: result.outlines.count, points: line.map { CGPoint(x: $0.x / Double(w), y: $0.y / Double(h)) },
                box: CGRect(x: Double(x0) / Double(w), y: Double(y0) / Double(h),
                            width: Double(x1 - x0 + 1) / Double(w), height: Double(y1 - y0 + 1) / Double(h)),
                range: max(0, Double(ranges[ranges.count / 33]) - NoseCamera.ahead), inPath: inPath))
        }
        result.hazards = nearest.compactMap { found in
            guard found.count == 3 else { return nil }
            return Hazard(forward: Double(forward[found[2].pixel]), left: Double(left[found[2].pixel]))
        }
        return result
    }

    /// The objects' pixels as a picture to lay over the camera's: one colour beside the path, one in it, clear elsewhere.
    /// Colours are (red, green, blue), 0...255.
    func tint(beside: (UInt8, UInt8, UInt8), inPath: (UInt8, UInt8, UInt8), alpha: UInt8 = 255) -> CGImage? {
        guard width > 0, mask.count == width * height else { return nil }
        var pixels = [UInt8](repeating: 0, count: mask.count * 4)
        let scale = UInt32(alpha)
        for (index, kind) in mask.enumerated() where kind != 0 {
            let colour = kind == 2 ? inPath : beside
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

    /// The floor as a plane of depth over the picture, with its residual: a consensus fit that starts from the lower
    /// picture, where the robot's own floor is, and must hold along the bottom rows.
    private static func floorPlane(_ depth: DepthMap, _ xs: [Double], _ ys: [Double]) -> (Plane, Double)? {
        let step = 4, w = depth.width, h = depth.height
        var x: [Double] = [], y: [Double] = [], d: [Double] = [], weight: [Double] = []
        var pool: [Int] = [], bottom: [Int] = []
        for j in stride(from: step / 2, to: h, by: step) {
            for i in stride(from: step / 2, to: w, by: step) {
                if j * 20 > h * 7 { pool.append(x.count) }
                if j * 100 >= h * 86 { bottom.append(x.count) }
                x.append(xs[i]); y.append(ys[j]); d.append(Double(depth.values[j * w + i]))
                weight.append(1 + 2 * Double(j) / Double(h))
            }
        }
        guard pool.count >= 12, !bottom.isEmpty else { return nil }
        var state: UInt64 = 0x9E37_79B9_7F4A_7C15  // fixed: the same picture always reads the same
        func pick() -> Int {
            state ^= state << 13; state ^= state >> 7; state ^= state << 17
            return pool[Int(state % UInt64(pool.count))]
        }
        var best = Plane(), bestScore = 0.0
        for _ in 0..<220 {
            let p = pick(), q = pick(), s = pick()
            guard let plane = solve(
                [(x[p] * x[p] + x[q] * x[q] + x[s] * x[s], x[p] * y[p] + x[q] * y[q] + x[s] * y[s], x[p] + x[q] + x[s]),
                 (x[p] * y[p] + x[q] * y[q] + x[s] * y[s], y[p] * y[p] + y[q] * y[q] + y[s] * y[s], y[p] + y[q] + y[s]),
                 (x[p] + x[q] + x[s], y[p] + y[q] + y[s], 3)],
                (x[p] * d[p] + x[q] * d[q] + x[s] * d[s], y[p] * d[p] + y[q] * d[q] + y[s] * d[s], d[p] + d[q] + d[s])),
                  plane.plausible else { continue }
            var score = 0.0
            for k in x.indices where abs(plane.at(x[k], y[k]) - d[k]) < 0.03 { score += weight[k] }
            if score > bestScore { (best, bestScore) = (plane, score) }
        }
        guard bestScore > 0 else { return nil }
        var rms = 0.0
        for tolerance in [0.03, 0.018, 0.012] {
            var m = [(0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)], v = (0.0, 0.0, 0.0)
            var count = 0.0, squares = 0.0
            for k in x.indices {
                let error = best.at(x[k], y[k]) - d[k]
                guard abs(error) < tolerance else { continue }
                count += 1; squares += error * error
                m[0].0 += x[k] * x[k]; m[0].1 += x[k] * y[k]; m[0].2 += x[k]
                m[1].1 += y[k] * y[k]; m[1].2 += y[k]
                v.0 += x[k] * d[k]; v.1 += y[k] * d[k]; v.2 += d[k]
            }
            m[1].0 = m[0].1; m[2] = (m[0].2, m[1].2, count)
            guard count >= 30, let plane = solve(m, v), plane.plausible else { return nil }
            best = plane
            rms = (squares / count).squareRoot()
        }
        // The robot stands on its floor: most of the bottom rows must lie on the plane, and a fair share of the picture.
        let tolerance = max(0.012, 2.5 * rms)
        let onFloor = x.indices.filter { abs(best.at(x[$0], y[$0]) - d[$0]) < tolerance }.count
        let atFeet = bottom.filter { abs(best.at(x[$0], y[$0]) - d[$0]) < tolerance }.count
        guard atFeet * 2 >= bottom.count, onFloor * 12 >= x.count else { return nil }
        return (best, rms)
    }

    private static func solve(_ m: [(Double, Double, Double)], _ v: (Double, Double, Double)) -> Plane? {
        func det(_ a: (Double, Double, Double), _ b: (Double, Double, Double), _ c: (Double, Double, Double)) -> Double {
            a.0 * (b.1 * c.2 - b.2 * c.1) - a.1 * (b.0 * c.2 - b.2 * c.0) + a.2 * (b.0 * c.1 - b.1 * c.0)
        }
        let whole = det(m[0], m[1], m[2])
        guard abs(whole) > 1e-12 else { return nil }
        return Plane(a: det((v.0, m[0].1, m[0].2), (v.1, m[1].1, m[1].2), (v.2, m[2].1, m[2].2)) / whole,
                     b: det((m[0].0, v.0, m[0].2), (m[1].0, v.1, m[1].2), (m[2].0, v.2, m[2].2)) / whole,
                     c: det((m[0].0, m[0].1, v.0), (m[1].0, m[1].1, v.1), (m[2].0, m[2].1, v.2)) / whole)
    }

    /// The outer edge of one region, walked along pixel edges with the region on the right from the top-left corner of
    /// its first pixel, then thinned to the corners that matter. Also draws ObjectFinder's outlines.
    static func outline(_ labels: [Int32], _ w: Int, _ h: Int, label: Int32, start: Int) -> [(x: Double, y: Double)] {
        func inside(_ x: Int, _ y: Int) -> Bool { x >= 0 && y >= 0 && x < w && y < h && labels[y * w + x] == label }
        let step = [(1, 0), (0, 1), (-1, 0), (0, -1)]
        // The pixels ahead of a corner, to the left and to the right of each heading.
        let aheadLeft = [(0, -1), (0, 0), (-1, 0), (-1, -1)], aheadRight = [(0, 0), (-1, 0), (-1, -1), (0, -1)]
        let sx = start % w, sy = start / w
        var x = sx, y = sy, heading = 0
        var corners = [(x: Double(x), y: Double(y))]
        for _ in 0..<(4 * (w + 1) * (h + 1)) {
            var next = heading
            if !inside(x + aheadRight[heading].0, y + aheadRight[heading].1) {
                next = (heading + 1) % 4
            } else if inside(x + aheadLeft[heading].0, y + aheadLeft[heading].1) {
                next = (heading + 3) % 4
            }
            if next != heading {
                corners.append((Double(x), Double(y)))
                heading = next
            }
            x += step[heading].0
            y += step[heading].1
            if x == sx && y == sy { break }
        }
        guard corners.count > 8 else { return corners }
        // Split the loop at the corner furthest from its start, and thin each half.
        var far = 0, farthest = 0.0
        for (index, corner) in corners.enumerated() {
            let distance = hypot(corner.x - corners[0].x, corner.y - corners[0].y)
            if distance > farthest { (far, farthest) = (index, distance) }
        }
        return thinned(Array(corners[0...far])).dropLast() + thinned(Array(corners[far...]) + [corners[0]]).dropLast()
    }

    /// Douglas-Peucker: keep the corners more than 1.2 px off the line between those kept.
    private static func thinned(_ line: [(x: Double, y: Double)]) -> [(x: Double, y: Double)] {
        guard line.count > 2 else { return line }
        var keep = [Bool](repeating: false, count: line.count)
        keep[0] = true
        keep[line.count - 1] = true
        var spans = [(0, line.count - 1)]
        while let (first, last) = spans.popLast() {
            let a = line[first], b = line[last]
            let length = max(hypot(b.x - a.x, b.y - a.y), 1e-9)
            var worst = 0.0, at = first
            for k in (first + 1)..<max(first + 1, last) {
                let p = line[k]
                let off = abs((b.x - a.x) * (a.y - p.y) - (a.x - p.x) * (b.y - a.y)) / length
                if off > worst { (worst, at) = (off, k) }
            }
            if worst > 1.2 {
                keep[at] = true
                spans.append((first, at))
                spans.append((at, last))
            }
        }
        return line.indices.filter { keep[$0] }.map { line[$0] }
    }
}

/// Steering round what the camera has seen. The picture is 53 degrees wide and starts a foot ahead of the toes, so
/// what leaves it is remembered for a few seconds and moved with the commands sent since.
struct ObstaclePilot {
    enum Course: Equatable { case clear, steering(left: Bool), turning(left: Bool), blocked }

    /// Metres per second at the stick's edge of the dead zone and at full travel, and radians per second at full turn.
    struct Walk: Equatable {
        var minimum = 0.02, top = 0.25, turnRate = 0.6
    }

    static let halfWidth = 0.19  // m: half the robot with its arms, and its sway
    static let open = 1.1        // m of free floor ahead of the torso that counts as a clear path
    static let slow = 0.85       // m ahead at which the walk starts to slow
    static let stop = 0.44       // m ahead at which it turns on the spot: 0.38 m from the lens, 0.3 m from the toes
    static let cap = 0.6         // of the stick's forward travel
    static let memory = 6.0      // s a point out of view is kept: at the capped pace an object seen last at the
                                 // picture's near edge is behind the robot by then
    private static let headings = stride(from: 6.0, through: 66.0, by: 6.0).map { $0 * Double.pi / 180 }

    private(set) var points: [(hazard: Hazard, seen: Double)] = []
    private(set) var course = Course.clear
    private(set) var floor = false
    private var side = 0.0, steer = 0.0  // +1 steers left
    private var clearSince: Double?, time: Double?, commanded: Double?
    private var spun = 0.0
    private var sent = (speed: 0.0, yaw: 0.0)

    /// Free floor straight ahead of the torso, m.
    var ahead: Double { floor ? clearance(0) : 0 }

    mutating func reset() {
        self = ObstaclePilot()
    }

    /// The finger left the stick: the next push chooses its side afresh. What was seen stays.
    mutating func release() {
        side = 0
        steer = 0
        spun = 0
        clearSince = nil
        commanded = nil
        course = .clear
        sent = (0, 0)
    }

    /// Move the remembered points by what the robot was told to do, and drop the old ones.
    private mutating func advance(to now: Double) {
        guard let last = time else {
            time = now
            return
        }
        guard now > last else { return }
        time = now
        let dt = min(now - last, 0.5)
        points = points.compactMap { point in
            let moved = moved(point.hazard, over: dt)
            guard now - point.seen < Self.memory, moved.forward > -0.2, moved.range < 3.5 else { return nil }
            return (moved, point.seen)
        }
    }

    /// Where a point is after the robot has walked as last commanded for a while.
    private func moved(_ hazard: Hazard, over dt: Double) -> Hazard {
        let angle = -sent.yaw * dt, forward = hazard.forward - sent.speed * dt
        return Hazard(forward: forward * cos(angle) - hazard.left * sin(angle),
                      left: forward * sin(angle) + hazard.left * cos(angle))
    }

    /// A frame's reading, with the time the frame arrived. The reading is ready a little later, so its points are
    /// first moved by what the robot has done since.
    mutating func ingest(_ scan: FloorScan, at seen: Double) {
        let now = max(seen, time ?? seen)
        advance(to: now)
        floor = scan.floor
        guard scan.floor else { return }
        let lag = min(now - seen, 0.5)
        let hazards = scan.hazards.map { moved($0, over: lag) }
        // What the picture covers now replaces what was remembered there.
        let view = NoseCamera.halfView - 0.05
        points.removeAll { point in
            let fromLens = Hazard(forward: point.hazard.forward - NoseCamera.ahead, left: point.hazard.left)
            let seen = abs(atan2(fromLens.left, fromLens.forward)) < view && point.hazard.forward > scan.nearEdge + 0.03
            return seen || hazards.contains { hypot($0.forward - point.hazard.forward, $0.left - point.hazard.left) < 0.08 }
        }
        points += hazards.map { ($0, now) }
        if points.count > 240 { points.removeFirst(points.count - 240) }
    }

    /// Free floor along a heading (rad, positive left) before the first point in the robot's width.
    func clearance(_ heading: Double) -> Double {
        let c = cos(heading), s = sin(heading)
        var nearest = Double.infinity
        for point in points {
            let along = point.hazard.forward * c + point.hazard.left * s
            let across = point.hazard.left * c - point.hazard.forward * s
            if along > 0, abs(across) < Self.halfWidth { nearest = min(nearest, along) }
        }
        return nearest
    }

    /// The stick asks to go forward: what to send instead. Positive turn is to the left.
    mutating func command(drive: Double, turn: Double, at now: Double, walk: Walk = Walk()) -> (drive: Double, turn: Double) {
        let dt = min(max(0, now - (commanded ?? now)), 0.5)
        commanded = now
        advance(to: now)
        if course == .blocked {
            sent = (0, 0)
            return (0, 0)
        }
        let ahead = self.ahead
        var goal = 0.0
        if ahead >= Self.open {
            // Hold the side through a short clear spell, so the edge of one object cannot flip it.
            if clearSince == nil { clearSince = now }
            if side != 0, now - clearSince! >= 0.5 {
                side = 0
                spun = 0
            }
        } else {
            clearSince = nil
            if abs(turn) > 0.5, turn * side <= 0 {
                side = turn > 0 ? 1 : -1  // the driver's own steering chooses
            } else if side == 0 {
                side = openSide(turn)
            }
            // Turn harder the further the first free heading is, and on the spot when the way is short.
            let wanted = Self.headings.first { clearance(side * $0) >= Self.open } ?? Self.headings.last!
            goal = side * min(0.8, 0.3 + wanted)
        }
        steer += max(-dt / 0.3, min(dt / 0.3, goal - steer))
        let pace = max(0, min(1, (ahead - Self.stop) / (Self.slow - Self.stop)))
        var result = (drive: min(drive, Self.cap) * pace, turn: turn)
        if side != 0 {
            // Never against the side being taken; the driver may steer harder the same way.
            result.turn = side * max(abs(steer), turn * side > 0 ? abs(turn) : 0)
            if pace == 0 { result.turn = side * max(0.5, abs(result.turn)) }
        }
        // Most of a full turn of steering without a clear way ahead: there is none to find from here.
        if side != 0 { spun += abs(result.turn) * walk.turnRate * dt }
        if spun > 5.0 {
            course = .blocked
        } else if pace == 0 {
            course = .turning(left: side > 0)
        } else {
            course = side == 0 || abs(result.turn) < 0.05 ? .clear : .steering(left: side > 0)
        }
        if course == .blocked { result = (0, 0) }
        sent = (result.drive > 0 ? walk.minimum + result.drive * (walk.top - walk.minimum) : 0, result.turn * walk.turnRate)
        return result
    }

    /// The driver's side if the stick leans; else the side whose first free heading is nearer straight on, judged
    /// first by headings with nothing seen along them at all (a slanting look at a wall is a long way to it, and not a
    /// way through), then by headings with room for now; else the side away from what is in the path.
    private func openSide(_ turn: Double) -> Double {
        if abs(turn) > 0.25 { return turn > 0 ? 1 : -1 }
        for room in [FloorScan.reach + 1, Self.open] {
            let left = Self.headings.first { clearance($0) >= room }
            let right = Self.headings.first { clearance(-$0) >= room }
            if let left, let right, left != right { return left < right ? 1 : -1 }
            if (left == nil) != (right == nil) { return left != nil ? 1 : -1 }
        }
        let lean = points.filter { $0.hazard.forward > 0 && abs($0.hazard.left) < Self.halfWidth }.map(\.hazard.left).reduce(0, +)
        return lean > 0 ? -1 : 1
    }
}

/// The obstacle view for the phone: Apple's Vision finds the people and objects in each robot camera frame
/// (ObjectFinder), and where each meets the floor gives its distance. Since 2026-12-15 it only shows them, as the user
/// asked: the stick, AI mode and the robot are never steered or stopped by what it sees. FloorScan, ObstaclePilot and
/// DepthEstimator above are the earlier depth-based steering, kept for when that comes back, and not used.
@Observable @MainActor
final class ObstacleAvoidance {
    /// failed: neither of Vision's requests runs on this device.
    enum Finder { case idle, starting, ready, failed }

    private(set) var enabled = false
    private(set) var finder = Finder.idle
    /// Whole seconds the finder has been starting, for the status line.
    private(set) var startingFor = 0
    /// From a frame's arrival to its reading, for the last frame read.
    private(set) var readTime: Duration?
    /// The last frame's reading, for the outlines over the camera picture.
    private(set) var scan: ObjectScan?
    /// False in a state the camera's floor geometry does not hold for (All fours): objects without distances.
    var upright = true
    /// The Pi raises the head for the obstacle view and reports where the camera points.
    var raised = false

    private var lastScan = ContinuousClock.now - .seconds(60)
    private var quietUntil = ContinuousClock.now
    private var scanning = false
    private var generation = 0
    private var pitches: [(at: ContinuousClock.Instant, pitch: Double)] = []
    private var startStarted = ContinuousClock.now
    private var frames = 0
    private let epoch = ContinuousClock.now
    /// Console.app or `log stream --predicate 'subsystem == "com.visnia.Harambot"'` shows start and frame times.
    private static let log = Logger(subsystem: "com.visnia.Harambot", category: "avoidance")

    /// How long after its frame arrived a reading still counts.
    private static let freshFor = Duration.milliseconds(1500)
    private var fresh: Bool { ContinuousClock.now - lastScan < Self.freshFor }
    private func seconds(_ time: ContinuousClock.Instant) -> Double {
        let span = time - epoch
        return Double(span.components.seconds) + Double(span.components.attoseconds) * 1e-18
    }

    var status: String? {
        guard enabled else { return finder == .failed ? "Object finder unavailable" : nil }
        if finder != .ready { return startingFor < 3 ? "Starting object finder…" : "Starting object finder… \(startingFor) s" }
        guard fresh, let scan else {
            // Every reading arrives stale when the phone takes longer than that to read a frame.
            if let readTime, readTime >= Self.freshFor {
                let parts = readTime.components
                return String(format: "Too slow: %.1f s a frame", Double(parts.seconds) + Double(parts.attoseconds) * 1e-18)
            }
            return "No view"
        }
        // People count as objects here: the view does not mark them apart (the user, 2026-12-15).
        let count = scan.objects.count
        guard count > 0 else { return "Nothing outlined" }
        let seen = count == 1 ? "1 object" : "\(count) objects"
        guard let nearest = scan.nearest else { return seen }
        return seen + (nearest.below ? ", under " : ", nearest ") + Self.metres(nearest.range)
    }

    static func metres(_ value: Double) -> String {
        value.formatted(.number.precision(.fractionLength(1))) + " m"
    }

    /// True when the status needs the driver's attention: shown in the warning colour.
    var alert: Bool { finder == .failed }

    func setEnabled(_ value: Bool) {
        if value, finder == .idle {
            finder = .starting
            startStarted = .now
            startingFor = 0
            Task {
                let started = await Task.detached(priority: .userInitiated) { () -> Result<Void, Error> in
                    Result { try ObjectFinder.warmUp() }
                }.value
                let took = ContinuousClock.now - startStarted
                switch started {
                case .success:
                    finder = .ready
                    Self.log.notice("object finder ready in \(took, privacy: .public)")
                case .failure(let error):
                    finder = .failed
                    enabled = false
                    Self.log.error("object finder failed after \(took, privacy: .public): \(String(describing: error), privacy: .public)")
                }
            }
        }
        if value, finder == .failed { return }
        enabled = value
        invalidate()
    }

    /// For tests and tools: the finder counted as ready, readings fed in with `update`.
    func use() {
        finder = .ready
    }

    /// The view is about to change (the head turns, the camera restarts): drop the reading, and skip frames until it
    /// has settled.
    func invalidate(settle: Duration = .zero) {
        generation += 1
        scan = nil
        lastScan = .now - .seconds(60)
        quietUntil = .now + settle
    }

    /// The Pi's report of where the camera points, degrees below level.
    func view(pitchDegrees: Double, at time: ContinuousClock.Instant = .now) {
        pitches.append((time, pitchDegrees * .pi / 180))
        if pitches.count > 40 { pitches.removeFirst(pitches.count - 40) }
    }

    /// The camera's pitch when a frame was taken: the Pi's report nearest a tenth of a second before the frame
    /// arrived (capture, JPEG and Wi-Fi; estimate), or the mount's angle without a recent one.
    func pitch(for frame: ContinuousClock.Instant) -> Double {
        let taken = frame - .milliseconds(100)
        let nearest = pitches.min { abs(seconds($0.at) - seconds(taken)) < abs(seconds($1.at) - seconds(taken)) }
        if let nearest, abs(seconds(nearest.at) - seconds(taken)) < 0.6 { return min(1.1, max(0.1, nearest.pitch)) }
        return raised ? NoseCamera.lookPitch : NoseCamera.mountPitch
    }

    func observe(_ jpeg: Data, at time: ContinuousClock.Instant) {
        guard enabled, finder == .ready, !scanning, time >= quietUntil else { return }
        scanning = true
        let version = generation, pitch: Double? = upright ? pitch(for: time) : nil
        Task {
            // Vision runs off the main thread, one frame at a time: frames that arrive meanwhile are skipped.
            let result = await Task.detached(priority: .userInitiated) {
                try? ObjectFinder.find(jpeg: jpeg, pitch: pitch)
            }.value
            scanning = false
            let took = ContinuousClock.now - time
            readTime = took
            frames += 1
            if frames == 1 || frames % 50 == 0 {
                Self.log.notice("frame \(self.frames) read in \(took, privacy: .public), \(result?.objects.count ?? -1) outlined")
            }
            guard version == generation, enabled, let result else { return }
            update(result, at: time)
        }
    }

    func update(_ result: ObjectScan, at time: ContinuousClock.Instant) {
        scan = result
        lastScan = time
    }

    func checkTimeout() {
        if finder == .starting {
            let seconds = Int((ContinuousClock.now - startStarted).components.seconds)
            if seconds != startingFor { startingFor = seconds }
        }
        if enabled && scan != nil && !fresh { scan = nil }
    }
}
