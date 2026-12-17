// Standalone test. Compile on the Mac with Harambot/ObstacleAvoidance.swift, ObjectFinder.swift and DepthEstimator.swift:
//   xcrun swiftc -O -parse-as-library Tests/ObstacleAvoidanceTests.swift Harambot/ObstacleAvoidance.swift \
//       Harambot/ObjectFinder.swift Harambot/DepthEstimator.swift -o /tmp/obstacle_tests && /tmp/obstacle_tests
// With the depth model in Harambot/ (fetch_depth_model.sh) it also reads the rendered pictures in Tests/views.
import CoreGraphics
import CoreML
import Foundation

/// A flat floor with boxes on it as the depth model would report it: inverse depth with a scale and an offset.
struct Scene {
    var pitch = NoseCamera.lookPitch, roll = 0.0, height = NoseCamera.height
    /// Boxes on the floor: metres ahead of the lens, to its left, and tall.
    var boxes: [(ahead: ClosedRange<Double>, left: ClosedRange<Double>, tall: Double)] = []
    var scale = 0.31, offset = -0.22, noise = 0.002

    static let width = 259, height = 196

    /// The depth picture, and which pixels show a box.
    func render() -> (DepthMap, [Bool]) {
        let w = Self.width, h = Self.height
        var values = [Float](repeating: 0, count: w * h), box = [Bool](repeating: false, count: w * h)
        var state: UInt64 = 88172645463325252
        for j in 0..<h {
            for i in 0..<w {
                let px = ((Double(i) + 0.5) / Double(w) - 0.5) / NoseCamera.focalX
                let py = ((Double(j) + 0.5) / Double(h) - 0.5) / NoseCamera.focalY
                // A rolled camera sees the level picture turned.
                let x = px * cos(roll) - py * sin(roll), y = px * sin(roll) + py * cos(roll)
                // The ray per metre along the lens's axis: ahead, to the left, up.
                let ray = (cos(pitch) - y * sin(pitch), -x, -sin(pitch) - y * cos(pitch))
                var depth = ray.2 < -1e-6 ? height / -ray.2 : 60
                for item in boxes {
                    // Slab test against the box, from the lens at (0, 0, height).
                    var near = 0.0, far = depth
                    for (origin, direction, range) in [(0.0, ray.0, item.ahead), (0.0, ray.1, item.left),
                                                       (height, ray.2, 0...item.tall)] {
                        guard abs(direction) > 1e-9 else {
                            if !range.contains(origin) { near = .infinity }
                            continue
                        }
                        let a = (range.lowerBound - origin) / direction, b = (range.upperBound - origin) / direction
                        near = max(near, min(a, b))
                        far = min(far, max(a, b))
                    }
                    if near < far {
                        depth = near
                        box[j * w + i] = true
                    }
                }
                state ^= state << 13; state ^= state >> 7; state ^= state << 17
                let jitter = (Double(state % 2001) / 1000 - 1) * noise
                values[j * w + i] = Float(scale / depth + offset + jitter)
            }
        }
        return (DepthMap(width: w, height: h, values: values), box)
    }

    func scan(pitchError: Double = 0) -> (FloorScan, [Bool]) {
        let (depth, box) = render()
        return (FloorScan.scan(depth, pitch: pitch + pitchError, lensHeight: height), box)
    }
}

/// A floor plan to walk the pilot through: the robot as a point that goes where it is told, and a camera that sees
/// what the real one would (53 degrees wide, from the picture's near edge to 2.5 m, the nearest thing per sector).
struct Walk {
    var obstacles: [(x: Double, y: Double)] = []
    var x = 0.0, y = 0.0, heading = 0.0
    var pilot = ObstaclePilot()
    /// The real robot's speed and turn rate over the ones the pilot reckons with.
    var speedScale = 1.0, turnScale = 1.0
    var stick = (drive: 1.0, turn: 0.0)
    var closest = Double.infinity, turned = 0.0, courses: [ObstaclePilot.Course] = []

    static let nearEdge = 0.33, body = 0.14

    mutating func box(x: ClosedRange<Double>, y: ClosedRange<Double>) {
        for px in stride(from: x.lowerBound, through: x.upperBound, by: 0.02) {
            obstacles.append((px, y.lowerBound))
            obstacles.append((px, y.upperBound))
        }
        for py in stride(from: y.lowerBound, through: y.upperBound, by: 0.02) {
            obstacles.append((x.lowerBound, py))
            obstacles.append((x.upperBound, py))
        }
    }

    func view() -> FloorScan {
        var nearest = [Int: Hazard]()
        for point in obstacles {
            let dx = point.x - x, dy = point.y - y
            let hazard = Hazard(forward: dx * cos(heading) + dy * sin(heading), left: -dx * sin(heading) + dy * cos(heading))
            guard hazard.forward > Self.nearEdge, hazard.range < FloorScan.reach,
                  abs(atan2(hazard.left, hazard.forward - NoseCamera.ahead)) < NoseCamera.halfView else { continue }
            let sector = Int((atan2(hazard.left, hazard.forward) / FloorScan.sector).rounded(.down))
            if hazard.range < nearest[sector]?.range ?? .infinity { nearest[sector] = hazard }
        }
        return FloorScan(hazards: nearest.keys.sorted().map { nearest[$0]! }, floor: true, nearEdge: Self.nearEdge)
    }

    /// Walk for a while with the stick held: a view every 0.12 s that arrives 0.1 s late, a command every 0.15 s.
    mutating func run(seconds: Double, until done: (Walk) -> Bool = { _ in false }) {
        var sent = (drive: 0.0, turn: 0.0)
        var pending: (scan: FloorScan, taken: Double)?
        let step = 0.01
        for tick in 0..<Int(seconds / step) {
            let now = Double(tick) * step
            if let ready = pending, now >= ready.taken + 0.1 {
                pilot.ingest(ready.scan, at: ready.taken + 0.02)
                pending = nil
            }
            if tick % 12 == 0, pending == nil { pending = (view(), now) }
            if tick % 15 == 0, tick > 0 {
                sent = pilot.command(drive: stick.drive, turn: stick.turn, at: now)
                courses.append(pilot.course)
            }
            let speed = sent.drive > 0 ? (0.02 + sent.drive * 0.23) * speedScale : 0
            let rate = sent.turn * 0.6 * turnScale
            heading += rate * step
            turned += abs(rate) * step
            x += speed * cos(heading) * step
            y += speed * sin(heading) * step
            for point in obstacles { closest = min(closest, hypot(point.x - x, point.y - y)) }
            if done(self) { return }
        }
    }
}

@main
struct ObstacleAvoidanceTests {
    static func check(_ condition: Bool, _ message: @autoclosure () -> String, line: Int = #line) {
        if !condition {
            print("FAILED line \(line): \(message())")
            exit(1)
        }
    }

    static func overlap(_ scan: FloorScan, _ truth: [Bool]) -> Double {
        guard scan.mask.count == truth.count else { return 0 }
        var both = 0, either = 0
        for index in truth.indices {
            let found = scan.mask[index] != 0
            if found && truth[index] { both += 1 }
            if found || truth[index] { either += 1 }
        }
        return either == 0 ? 1 : Double(both) / Double(either)
    }

    static func area(_ points: [CGPoint]) -> Double {
        var sum = 0.0
        for (index, point) in points.enumerated() {
            let next = points[(index + 1) % points.count]
            sum += Double(point.x * next.y - next.x * point.y)
        }
        return abs(sum) / 2
    }

    static func scans() {
        // An open floor has nothing on it, whatever the model's scale and offset, the roll or the head's angle.
        for (pitch, roll, scale, offset) in [(NoseCamera.lookPitch, 0.0, 0.31, -0.22), (NoseCamera.mountPitch, 0.05, 0.9, -0.8),
                                             (0.36, -0.09, 0.2, -0.05), (0.52, 0.07, 0.5, 0.1)] {
            let (scan, _) = Scene(pitch: pitch, roll: roll, scale: scale, offset: offset).scan()
            check(scan.floor && scan.outlines.isEmpty && scan.hazards.isEmpty, "open floor at \(pitch), \(roll): \(scan.outlines.count) objects")
            check(abs(scan.roll - roll) < 0.02, "roll \(scan.roll) for \(roll)")
        }

        // A box straight ahead: found as one object in the path, at its distance, with its outline round it.
        var scene = Scene(boxes: [(0.6...0.8, -0.15...0.15, 0.25)])
        var (scan, truth) = scene.scan()
        check(scan.floor && scan.outlines.count == 1, "box ahead: \(scan.outlines.count) objects")
        check(overlap(scan, truth) > 0.9, "box ahead overlap \(overlap(scan, truth))")
        let outline = scan.outlines[0]
        check(outline.inPath, "the box ahead is in the path")
        check(abs(outline.range - 0.6) < 0.04, "box ahead at \(outline.range) m")
        let nearest = scan.hazards.map(\.range).min() ?? 9
        check(abs(nearest - (0.6 + NoseCamera.ahead)) < 0.04, "nearest point \(nearest) m from the torso")
        check(scan.hazards.allSatisfy { abs($0.left) < 0.19 }, "points left and right of the box: \(scan.hazards)")
        let pixels = Double(scan.mask.filter { $0 != 0 }.count) / Double(scan.mask.count)
        check(abs(area(outline.points) - pixels) < 0.06 * pixels, "outline area \(area(outline.points)) for \(pixels) of the picture")
        check(outline.points.count >= 4 && outline.points.count < 60, "outline of \(outline.points.count) points")
        check(outline.points.allSatisfy { outline.box.insetBy(dx: -0.01, dy: -0.01).contains($0) }, "outline inside its box")
        check(scan.mask.allSatisfy { $0 == 0 || $0 == 2 }, "pixels of an object in the path are marked so")
        check(scan.tint(beside: (0, 255, 0), inPath: (255, 0, 0))?.width == Scene.width, "tint picture")

        // The same with the camera rolled and the pitch 3 degrees off: still found, a little nearer or further.
        scene.roll = 0.08
        (scan, truth) = scene.scan(pitchError: 0.05)
        check(scan.outlines.count == 1 && overlap(scan, truth) > 0.8, "rolled box overlap \(overlap(scan, truth))")
        check(abs(scan.outlines[0].range - 0.6) < 0.15, "rolled box at \(scan.outlines[0].range) m")

        // A box beside the path is outlined and not in the path; its points are on its side.
        (scan, truth) = Scene(boxes: [(0.9...1.1, 0.3...0.6, 0.3)]).scan()
        check(scan.outlines.count == 1 && !scan.outlines[0].inPath, "box on the left: \(scan.outlines)")
        check(scan.hazards.allSatisfy { $0.left > 0.25 }, "box on the left: \(scan.hazards)")
        check(scan.mask.allSatisfy { $0 == 0 || $0 == 1 }, "pixels of an object beside the path are marked so")

        // Two boxes are two objects, nearest sizes first by area.
        (scan, truth) = Scene(boxes: [(0.7...0.9, -0.45 ... -0.2, 0.2), (1.2...1.4, 0.2...0.5, 0.3)]).scan()
        check(scan.outlines.count == 2 && overlap(scan, truth) > 0.85, "two boxes: \(scan.outlines.count), \(overlap(scan, truth))")
        check(Set(scan.outlines.map(\.id)).count == 2, "outline ids")

        // A cable cover 2 cm high is walked over; a 7 cm kerb is not.
        (scan, _) = Scene(boxes: [(0.6...0.7, -0.6...0.6, 0.02)], noise: 0.0005).scan()
        check(scan.outlines.isEmpty, "a 2 cm strip counted as an obstacle")
        (scan, _) = Scene(boxes: [(0.6...0.7, -0.6...0.6, 0.07)], noise: 0.0005).scan()
        check(!scan.hazards.isEmpty, "a 7 cm kerb missed")

        // A table top above the head is walked under.
        (scan, _) = Scene(boxes: [(0.5...1.5, -0.6...0.6, 0.0)]).scan()
        check(scan.outlines.isEmpty, "the floor itself")

        // A wall filling the picture leaves no floor to stand the measure on: reported as no floor.
        (scan, _) = Scene(boxes: [(0.25...0.3, -2...2, 2)]).scan()
        check(!scan.floor && scan.hazards.isEmpty, "a wall at the toes read as floor")
        // A wall further off leaves floor below it.
        (scan, truth) = Scene(boxes: [(0.9...1.0, -2...2, 2)]).scan()
        check(scan.floor && scan.outlines.first?.inPath == true, "wall ahead")
        check(abs((scan.hazards.map(\.forward).min() ?? 9) - (0.9 + NoseCamera.ahead)) < 0.06, "wall at \(scan.hazards.map(\.forward).min() ?? 9)")

        // Nonsense in, nothing out.
        check(!FloorScan.scan(DepthMap(width: 259, height: 196, values: [Float](repeating: 0.4, count: 259 * 196)),
                              pitch: NoseCamera.lookPitch).floor, "a flat picture read as floor")
        check(!FloorScan.scan(DepthMap(width: 4, height: 4, values: [Float](repeating: 0, count: 16)), pitch: 0.5).floor, "tiny picture")
    }

    static func walks() {
        // Open floor: the stick passes through, capped; the driver's own turn is kept.
        var walk = Walk()
        walk.stick = (1, 0.3)
        walk.run(seconds: 3)
        check(walk.courses.allSatisfy { $0 == .clear }, "open floor: \(walk.courses)")
        check(abs(walk.turned - 0.3 * 0.6 * 2.85) < 0.05, "the driver's turn on open floor: \(walk.turned) rad")

        // A box in the way, for a robot that walks and turns as reckoned, slower and faster: round it, never touching.
        for (speed, turn) in [(1.0, 1.0), (0.7, 0.6), (1.2, 1.4), (0.6, 1.3)] {
            for offset in [0.0, 0.08, -0.12] {
                var walk = Walk(speedScale: speed, turnScale: turn)
                walk.box(x: 1.0...1.3, y: (offset - 0.15)...(offset + 0.15))
                walk.run(seconds: 40) { hypot($0.x, $0.y) > 2.2 }
                check(walk.closest > Walk.body, "box at \(offset), scales \(speed), \(turn): came within \(walk.closest) m")
                check(hypot(walk.x, walk.y) > 2.2, "box at \(offset), scales \(speed), \(turn): stopped at \(walk.x), \(walk.y)")
                check(!walk.courses.contains(.blocked), "box at \(offset): gave up")
                check(walk.turned < 3, "box at \(offset), scales \(speed), \(turn): turned \(walk.turned) rad")
                // Off-centre boxes are passed on their short side.
                if offset != 0 { check((walk.y > 0) == (offset < 0), "box at \(offset) passed at y \(walk.y)") }
            }
        }

        // Something beside the path changes nothing.
        walk = Walk()
        walk.box(x: 0.8...1.1, y: 0.4...0.7)
        walk.run(seconds: 12)
        check(walk.courses.allSatisfy { $0 == .clear } && abs(walk.y) < 0.02, "box beside the path: \(walk.y)")

        // A wall with a doorway to the left: through the doorway.
        walk = Walk()
        walk.box(x: 1.2...1.25, y: -2.0...0.3)
        walk.box(x: 1.2...1.25, y: 1.0...2.5)
        walk.run(seconds: 60) { $0.x > 1.8 }
        check(walk.closest > Walk.body && walk.x > 1.8, "doorway: at \(walk.x), \(walk.y), within \(walk.closest) m")
        check(walk.y > 0.3 && walk.y < 1.0, "doorway passed at y \(walk.y)")

        // The driver's stick chooses the side when both are open.
        for side in [1.0, -1.0] {
            var walk = Walk()
            walk.stick = (1, 0.6 * side)
            walk.box(x: 1.0...1.3, y: -0.15...0.15)
            walk.run(seconds: 6)
            walk.stick = (1, 0)
            walk.run(seconds: 30) { $0.x > 1.6 }
            check(walk.closest > Walk.body && walk.y * side > 0.2, "driver steering \(side): passed at y \(walk.y)")
        }

        // A dead end: turn on the spot, touch nothing, and either walk back out or give up and say so.
        walk = Walk()
        walk.box(x: 0.9...0.95, y: -0.5...0.5)
        walk.box(x: -0.4...0.9, y: 0.5...0.55)
        walk.box(x: -0.4...0.9, y: -0.55 ... -0.5)
        walk.run(seconds: 90) { $0.x < -0.8 || $0.pilot.course == .blocked }
        check(walk.closest > Walk.body, "dead end: came within \(walk.closest) m")
        check(walk.x < -0.8 || walk.pilot.course == .blocked, "dead end: left at \(walk.x), \(walk.y), \(walk.pilot.course)")
        check(walk.courses.contains { if case .turning = $0 { return true } else { return false } }, "dead end without a turn on the spot")

        // Boxed in all round: give up after most of a turn, stand still, and start afresh on the next push.
        walk = Walk()
        walk.box(x: -0.6...0.6, y: -0.6...0.6)
        walk.run(seconds: 60) { $0.pilot.course == .blocked }
        check(walk.pilot.course == .blocked && walk.closest > Walk.body, "boxed in: \(walk.pilot.course), within \(walk.closest) m")
        check(walk.turned > 4 && walk.turned < 6.5, "boxed in: turned \(walk.turned) rad")
        let held = walk.pilot.command(drive: 1, turn: 0, at: 100)
        check(held.drive == 0 && held.turn == 0, "blocked and still moving")
        walk.pilot.release()
        check(walk.pilot.course == .clear, "release clears a blocked course")

        // No floor in view (a wall at the toes, or the camera covered): turn on the spot, never forward.
        var pilot = ObstaclePilot()
        pilot.ingest(FloorScan(), at: 0)
        _ = pilot.command(drive: 1, turn: 0, at: 0.1)
        let blind = pilot.command(drive: 1, turn: 0, at: 0.25)
        check(blind.drive == 0 && abs(blind.turn) >= 0.5, "no floor in view: \(blind)")

        // What left the picture at the near edge is remembered while the robot passes it.
        pilot = ObstaclePilot()
        pilot.ingest(FloorScan(hazards: [Hazard(forward: 0.5, left: 0.0)], floor: true, nearEdge: 0.33), at: 0)
        check(abs(pilot.ahead - 0.5) < 1e-9, "one point ahead: \(pilot.ahead)")
        pilot.ingest(FloorScan(hazards: [], floor: true, nearEdge: 0.6), at: 0.1)
        check(abs(pilot.ahead - 0.5) < 1e-9, "a point below the picture forgotten: \(pilot.ahead)")
        pilot.ingest(FloorScan(hazards: [], floor: true, nearEdge: 0.33), at: 0.2)
        check(pilot.ahead > 5, "a point the picture shows gone is still remembered: \(pilot.ahead)")
    }

    /// A grid with one block of cells labelled `label`, its lowest row `bottom`, over columns `columns`.
    static func block(_ labels: inout [Int32], label: Int32, rows: ClosedRange<Int>, columns: ClosedRange<Int>) {
        for j in rows { for i in columns { labels[j * ObjectFinder.width + i] = label } }
    }

    /// The picture row whose lower edge sees the floor `distance` m ahead of the lens's point on the floor.
    static func row(for distance: Double, pitch: Double, height: Double = NoseCamera.height) -> Int {
        let y = (height * cos(pitch) - distance * sin(pitch)) / (distance * cos(pitch) + height * sin(pitch))
        return Int(((y * NoseCamera.focalY + 0.5) * Double(ObjectFinder.height)).rounded()) - 1
    }

    /// The object view without Vision: merging people and objects, and distances from where they meet the floor.
    static func objects() {
        let w = ObjectFinder.width, h = ObjectFinder.height, pitch = NoseCamera.lookPitch
        // Distances from the lowest row: within a row's step (about 3 cm at 1 m, 7 at 1.5 m).
        for distance in [0.5, 0.8, 1.2, 1.6] {
            var labels = [Int32](repeating: 0, count: w * h)
            let bottom = row(for: distance, pitch: pitch)
            block(&labels, label: 1, rows: max(0, bottom - 12)...bottom, columns: 90...101)
            let scan = ObjectFinder.scan(labels: labels, people: 0, pitch: pitch)
            let range = scan.objects.first?.range ?? 0
            check(scan.objects.count == 1 && !scan.objects[0].person && abs(range - distance) < 0.04 * distance,
                  "object at \(distance) m read at \(range) m")
            check(scan.objects[0].outlines.count == 1 && scan.objects[0].outlines[0].count == 4, "a block's outline")
        }
        // Standing below the picture: no distance of its own, and the near edge as the nearest.
        var labels = [Int32](repeating: 0, count: w * h)
        block(&labels, label: 1, rows: 100...(h - 1), columns: 10...40)
        block(&labels, label: 2, rows: 20...row(for: 1.0, pitch: pitch), columns: 120...140)
        var scan = ObjectFinder.scan(labels: labels, people: 1, pitch: pitch)
        let edge = scan.nearEdge ?? 0
        check(scan.objects.count == 2 && scan.objects[0].person && scan.objects[0].belowView && scan.objects[0].range == nil,
              "a person below the picture: \(scan.objects)")
        check(abs(edge - 0.27) < 0.02 && scan.nearest?.below == true && scan.nearest?.range == edge, "near edge \(edge) m")
        check(scan.mask.filter { $0 == 2 }.count == 31 * 44 && scan.mask.filter { $0 == 1 }.count == 21 * (row(for: 1.0, pitch: pitch) - 19),
              "mask kinds")
        // Without a pitch (All fours): outlines but no distances.
        scan = ObjectFinder.scan(labels: labels, people: 1, pitch: nil)
        check(scan.objects.count == 2 && scan.objects.allSatisfy { $0.range == nil } && scan.nearEdge == nil, "no pitch")
        // Two pieces of one object: two outlines, one box.
        labels = [Int32](repeating: 0, count: w * h)
        block(&labels, label: 1, rows: 50...80, columns: 20...30)
        block(&labels, label: 1, rows: 50...80, columns: 60...70)
        scan = ObjectFinder.scan(labels: labels, people: 0, pitch: pitch)
        check(scan.objects.count == 1 && scan.objects[0].outlines.count == 2 && abs(scan.objects[0].box.width - 51.0 / Double(w)) < 1e-9,
              "two pieces: \(scan.objects)")
        // A stray patch of a person under a fifth of its main piece (the wall patch of a robot camera frame) is dropped.
        labels = [Int32](repeating: 0, count: w * h)
        block(&labels, label: 1, rows: 30...110, columns: 100...140)  // 81 x 41 cells
        block(&labels, label: 1, rows: 60...80, columns: 10...42)     // 21 x 33: 21 % of it, kept
        block(&labels, label: 1, rows: 60...80, columns: 60...75)     // 21 x 16: 10 % of it, dropped
        scan = ObjectFinder.scan(labels: labels, people: 1, pitch: pitch)
        check(scan.objects.count == 1 && scan.objects[0].outlines.count == 2 && scan.mask.filter { $0 == 2 }.count == 81 * 41 + 21 * 33,
              "stray patch: \(scan.objects)")

        // Merging Vision's masks: people first; an object that is mostly a person, one that fills the picture, one from
        // edge to edge (a wall, a floor) and a speck are dropped.
        var people = [UInt8](repeating: 0, count: w * h), things = people
        func fill(_ mask: inout [UInt8], _ value: UInt8, _ rows: ClosedRange<Int>, _ columns: ClosedRange<Int>) {
            for j in rows { for i in columns { mask[j * w + i] = value } }
        }
        fill(&people, 1, 0...(h - 1), 0...(w - 1))  // a person filling the view is still a person
        var merged = ObjectFinder.merge(people: people, objects: nil)
        check(merged.people == 1 && merged.labels.allSatisfy { $0 == 1 }, "a person filling the view")
        people = [UInt8](repeating: 0, count: w * h)
        fill(&people, 1, 30...100, 20...50)
        fill(&things, 1, 32...98, 22...48)         // the same person, lifted as an object too
        fill(&things, 2, 60...100, 100...130)      // a chair
        fill(&things, 3, 0...40, 0...(w - 1))      // a wall from edge to edge
        fill(&things, 4, 110...112, 150...152)     // a speck
        merged = ObjectFinder.merge(people: people, objects: things)
        scan = ObjectFinder.scan(labels: merged.labels, people: merged.people, pitch: pitch)
        check(merged.people == 1 && scan.objects.count == 2 && scan.objects[0].person && !scan.objects[1].person,
              "merged: \(scan.objects.map(\.person))")
        things = [UInt8](repeating: 1, count: w * h)
        fill(&things, 0, 0...(h - 1), 0...3)       // most of the picture, but not edge to edge
        check(ObjectFinder.merge(people: nil, objects: things).labels.allSatisfy { $0 == 0 }, "the whole picture as an object")
        print("objects ok")
    }

    @MainActor
    static func remote() {
        let avoidance = ObstacleAvoidance()
        check(avoidance.status == nil && !avoidance.alert, "off: \(avoidance.status ?? "")")
        avoidance.use()
        avoidance.setEnabled(true)
        check(avoidance.status == "No view" && !avoidance.alert, "no view status \(avoidance.status ?? "")")
        // A person below the picture and an object 1 m off: two objects, people not counted apart.
        var labels = [Int32](repeating: 0, count: ObjectFinder.width * ObjectFinder.height)
        block(&labels, label: 1, rows: 100...(ObjectFinder.height - 1), columns: 10...40)
        block(&labels, label: 2, rows: 20...row(for: 1.0, pitch: NoseCamera.lookPitch), columns: 120...140)
        avoidance.update(ObjectFinder.scan(labels: labels, people: 1, pitch: NoseCamera.lookPitch), at: .now)
        check(avoidance.status == "2 objects, under " + ObstacleAvoidance.metres(0.27), "status: \(avoidance.status ?? "")")
        avoidance.update(ObjectFinder.scan(labels: labels.map { $0 == 1 ? 0 : $0 }, people: 0, pitch: NoseCamera.lookPitch), at: .now)
        check(avoidance.status == "1 object, nearest " + ObstacleAvoidance.metres(1), "status: \(avoidance.status ?? "")")
        avoidance.update(ObjectScan(), at: .now)
        check(avoidance.status == "Nothing outlined", "status: \(avoidance.status ?? "")")
        // The Pi's pitch reports are matched to the frame's time; without one the mount's angle stands in.
        check(abs(avoidance.pitch(for: .now) - NoseCamera.mountPitch) < 1e-9, "pitch without telemetry")
        avoidance.raised = true
        check(abs(avoidance.pitch(for: .now) - NoseCamera.lookPitch) < 1e-9, "raised pitch without telemetry")
        let now = ContinuousClock.now
        avoidance.view(pitchDegrees: 20, at: now - .milliseconds(300))
        avoidance.view(pitchDegrees: 30, at: now - .milliseconds(120))
        avoidance.view(pitchDegrees: 40, at: now)
        check(abs(avoidance.pitch(for: now) - 30 * .pi / 180) < 1e-9, "pitch for a frame: \(avoidance.pitch(for: now))")
        // A view that changes is dropped; turning off clears the status.
        avoidance.invalidate(settle: .milliseconds(500))
        check(avoidance.scan == nil && avoidance.status == "No view", "invalidate keeps the view")
        avoidance.setEnabled(false)
        check(avoidance.status == nil, "off again: \(avoidance.status ?? "")")
    }

    /// Vision on the pictures rendered from the robot's MuJoCo model (Tests/views): what it outlines, and how far.
    static func objectPictures() {
        let tests = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
        // name, lens height (m), camera pitch (degrees), objects, nearest point from the lens's floor point (m):
        // the rendered nearest point from the torso less the lens's 0.062 m ahead of it.
        let views: [(String, Double, Double, Int, Double?)] = [
            ("open_wood", 0.2932, 25.37, 0, nil), ("box_centre", 0.2932, 25.37, 1, 0.65 - NoseCamera.ahead),
            ("chair", 0.2932, 25.37, 4, 0.63 - NoseCamera.ahead),
        ]
        for (name, height, pitch, count, nearest) in views {
            guard let jpeg = try? Data(contentsOf: tests.appendingPathComponent("views/\(name).jpg")) else {
                check(false, "\(name): no picture")
                return
            }
            let started = ContinuousClock.now
            guard let scan = try? ObjectFinder.find(jpeg: jpeg, pitch: pitch * .pi / 180, lensHeight: height) else {
                print("object pictures skipped: Vision's requests do not run here")
                return
            }
            let found = scan.nearest?.range
            print("  \(name): \(scan.objects.count) outlined, nearest \(found.map { String(format: "%.3f", $0) } ?? "-") m, \(ContinuousClock.now - started)")
            check(scan.objects.count == count, "\(name): \(scan.objects.count) objects")
            if let nearest { check(abs((found ?? 9) - nearest) < 0.06, "\(name): nearest \(found ?? -1) m, rendered at \(nearest) m") }
        }
        print("object pictures ok")
    }

    /// The whole reading on pictures rendered from the robot's MuJoCo model with its camera (Tests/views; README.md,
    /// "Tests without hardware").
    static func pictures() {
        let tests = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
        let package = tests.deletingLastPathComponent().appendingPathComponent("Harambot/\(DepthEstimator.name).mlpackage")
        guard FileManager.default.fileExists(atPath: package.path) else {
            print("pictures skipped: no depth model at \(package.path)")
            return
        }
        guard let compiled = try? MLModel.compileModel(at: package), let estimator = try? DepthEstimator(contentsOf: compiled) else {
            check(false, "the depth model does not load")
            return
        }
        // name, lens height (m), camera pitch (degrees), objects, nearest point from the torso (m)
        let views: [(String, Double, Double, Int, Double?)] = [
            ("open_wood", 0.2932, 25.37, 0, nil), ("box_centre", 0.2932, 25.37, 1, 0.65), ("chair", 0.2932, 25.37, 4, 0.63),
        ]
        for (name, height, pitch, objects, nearest) in views {
            guard let jpeg = try? Data(contentsOf: tests.appendingPathComponent("views/\(name).jpg")),
                  let depth = estimator.depth(jpeg: jpeg) else {
                check(false, "\(name): no depth")
                return
            }
            let scan = FloorScan.scan(depth, pitch: pitch * .pi / 180, lensHeight: height)
            check(scan.floor && scan.outlines.count == objects, "\(name): \(scan.outlines.count) objects")
            if let nearest {
                let found = scan.hazards.map(\.range).min() ?? 9
                check(abs(found - nearest) < 0.08, "\(name): nearest \(found) m, rendered at \(nearest) m")
                check(scan.outlines.allSatisfy(\.inPath), "\(name): in the path")
            }
        }
        print("pictures ok")
    }

    static func main() async {
        scans()
        walks()
        objects()
        await MainActor.run { remote() }
        pictures()
        objectPictures()
        print("ok")
    }
}
