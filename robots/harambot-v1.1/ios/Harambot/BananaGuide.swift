import SwiftUI

/// Frame numbers refer to the square, 30 fps edit. The individual shots also
/// carry their original simulated timestamps so a human can follow the action.
enum BananaShot: Int, CaseIterable {
    case edit, walk, look, fruit, eyes, detail, dash, bites

    static let cuts = [0, 90, 120, 147, 164, 176, 271, 342]
    static let lead = 2.0

    var frames: Range<Int> {
        if self == .edit { return 0..<Self.cuts[7] }
        return Self.cuts[rawValue-1]..<Self.cuts[rawValue]
    }

    var title: String {
        switch self {
        case .edit: "Full edit · 11.4 s"
        case .walk: "Walk and turn"
        case .look: "The look"
        case .fruit: "Banana"
        case .eyes: "Eyes"
        case .detail: "Banana detail"
        case .dash: "Drop and dash"
        case .bites: "Three bites"
        }
    }

    var label: String { self == .edit ? title : "\(rawValue)/7 · \(title)" }

    var hint: String {
        switch self {
        case .edit: "7 shots · square crop"
        case .walk: "Lens 24–26 cm high"
        case .look: "Lens 25 cm high"
        case .fruit: "Lens 18–21 cm high"
        case .eyes: "Lens 24 cm high"
        case .detail: "Lens 11 cm high"
        case .dash: "Lens 17–24 cm high"
        case .bites: "Lock camera · lens 29 cm high"
        }
    }

    static func cue(frame: Int) -> String {
        switch frame {
        case ..<69: "Start mid-stride"
        case ..<78: "Pause"
        case ..<90: "Head left · screen right"
        case ..<120: "Finish the turn · push in"
        case ..<147: "Stalk right · push in"
        case ..<164: "Tight on eyes · dip the head"
        case ..<176: "Low angle · fill the square"
        case ..<191: "Drop to all fours"
        case ..<240: "Track left to right"
        case ..<271: "Keep the banana in frame"
        case ..<278: "Hold · whole banana"
        case ..<288: "Open the peel"
        case ..<297: "First bite"
        case ..<306: "Second bite"
        default: "Last bite · hold on the peel"
        }
    }
}

struct BananaGuide: View {
    private struct Trace: Decodable {
        let ms: Int
        let body, face, peel, pulp: [[Int]]
    }

    private struct Film: Decodable {
        let fps: Int
        let cuts: [Int]
        let frames: [Trace]
    }

    private struct Pose {
        let time: Double
        let robot, face, peel, pulp: Path

        init(_ trace: Trace) {
            time = Double(trace.ms) / 1000
            robot = Self.path(trace.body)
            face = Self.path(trace.face)
            peel = Self.path(trace.peel)
            pulp = Self.path(trace.pulp)
        }

        private static func path(_ rings: [[Int]]) -> Path {
            var result = Path()
            for ring in rings where ring.count >= 6 && ring.count.isMultiple(of: 2) {
                var previous = CGPoint(x: ring[ring.count-2], y: ring[ring.count-1])
                result.move(to: previous)
                for i in stride(from: 0, to: ring.count, by: 2) {
                    let next = CGPoint(x: ring[i], y: ring[i+1])
                    // A close-up may leave the crop. Don't draw a line along the frame edge.
                    if (previous.x == next.x && (next.x == 0 || next.x == 1079)) ||
                       (previous.y == next.y && (next.y == 0 || next.y == 1079)) {
                        result.move(to: next)
                    } else {
                        result.addLine(to: next)
                    }
                    previous = next
                }
            }
            return result
        }
    }

    private static let poses: [Pose] = {
        guard let url = Bundle.main.url(forResource: "BananaContours", withExtension: "json"),
              let data = try? Data(contentsOf: url),
              let film = try? JSONDecoder().decode(Film.self, from: data),
              film.fps == 30, film.cuts == Array(BananaShot.cuts.dropLast()),
              film.frames.count == BananaShot.edit.frames.count,
              film.frames.allSatisfy({ !$0.body.isEmpty || !$0.peel.isEmpty }) else { return [] }
        return film.frames.map(Pose.init)
    }()

    static var available: Bool { !poses.isEmpty }

    static func duration(_ shot: BananaShot) -> Double {
        guard available, shot != .edit else { return Double(shot.frames.count) / 30 }
        return poses[shot.frames.upperBound - 1].time + 1.0 / 30
    }

    static func frame(_ shot: BananaShot, elapsed: Double) -> Int {
        let t = max(0, elapsed - BananaShot.lead)
        if shot == .edit { return min(shot.frames.upperBound-1, Int(t * 30)) }
        guard available else { return shot.frames.lowerBound }
        return shot.frames.last { poses[$0].time <= t } ?? shot.frames.lowerBound
    }

    let frame: Int

    var body: some View {
        if Self.poses.indices.contains(frame) {
            let pose = Self.poses[frame]
            Canvas { context, size in
                // The movie uses a centre square of the 9:16 image. These are final
                // camera pixels, so applying another lens correction would change the crop.
                let side = min(size.width, size.height)
                let x = (size.width - side) / 2, y = (size.height - side) / 2
                let square = CGRect(x: x, y: y, width: side, height: side)
                var shade = Path(CGRect(origin: .zero, size: size))
                shade.addRect(square)
                context.fill(shade, with: .color(.black.opacity(0.32)), style: .init(eoFill: true))
                context.stroke(Path(square.insetBy(dx: 0.5, dy: 0.5)), with: .color(.white.opacity(0.48)), lineWidth: 1)
                context.clip(to: Path(square))
                let scale = side / 1080
                let transform = CGAffineTransform(a: scale, b: 0, c: 0, d: scale, tx: x, ty: y)
                func stroke(_ path: Path, _ ink: Color, _ width: CGFloat) {
                    let p = path.applying(transform)
                    for (color, weight) in [(Color.black.opacity(0.65), width+1.7), (ink, width)] {
                        context.stroke(p, with: .color(color),
                                       style: .init(lineWidth: weight, lineCap: .round, lineJoin: .round))
                    }
                }
                stroke(pose.robot, .live, 1.9)
                stroke(pose.face, .white, 1.25)
                stroke(pose.peel, .gold, 2)
                stroke(pose.pulp, .white, 1.7)
            }
            .allowsHitTesting(false)
            .accessibilityElement(children: .ignore)
            .accessibilityIdentifier("bananaGuide")
            .accessibilityLabel("Banana framing guide")
            .accessibilityValue("Frame \(frame)")
        } else {
            Text("Guide unavailable")
        }
    }
}
