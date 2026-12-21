import SwiftUI

/// The 50 Hz simulated walk starts on tick 50. The portal edit starts on tick
/// 121 (camera frame 678). Include the approach so the operator sees the lead-in.
enum PortalTiming {
    static let lead = 2.0
    static let forward = 0.19
    static let duration = 3.4
    static let release = lead + duration
    static let push = 6.0
    static let hold = 8.4
    static let frameCount = 132
    static let walkFrames = 102

    static func index(at seconds: Double) -> Int {
        if seconds < lead { return 0 }
        if seconds < push { return min(walkFrames - 1, Int((seconds - lead) * 30)) }
        let fraction = min(1, (seconds - push) / (hold - push))
        return walkFrames - 1 + Int((fraction * Double(frameCount - walkFrames)).rounded())
    }
}

enum MonkeyTiming {
    // The first two seconds of the replay approach the angle of the storyboard shot.
    static let duration = 4.8
    static let frames = 145
    static let drive = 0.52

    static func index(at seconds: Double) -> Int {
        min(frames - 1, Int(max(0, seconds - PortalTiming.lead) * 30))
    }
}

enum RollTiming {
    static let lead = 2.0
    static let salute = 2.6
    static let duration = 5.0
    static let frameCount = 151

    static func index(at seconds: Double, combined: Bool = false) -> Int {
        let last = combined ? 228 : frameCount - 1
        return min(last, Int(max(0, seconds - lead) * 30))
    }
}

/// Visible edges from the 3D robot, projected onto the portrait camera preview.
struct FilmGuide: View {
    private struct Trace: Decodable {
        let outline: [[Int]]
        let eyes: [[Int]]
        let nose: [Int]
    }

    private struct Pose {
        let body, eyes: Path
        let nose: CGPoint
        let radius: CGFloat

        init(_ trace: Trace) {
            func contours(_ rings: [[Int]]) -> Path {
                var outline = Path()
                for ring in rings where ring.count >= 6 && ring.count.isMultiple(of: 2) {
                    let points = stride(from: 0, to: ring.count, by: 2).map {
                        CGPoint(x: ring[$0], y: ring[$0+1])
                    }
                    outline.move(to: points.last!)
                    for point in points {
                        // Do not outline the frame where a hand or shoulder leaves the crop.
                        let edge = point.x == 0 || point.x == 1080 || point.y == 1920
                        if edge { outline.move(to: point) }
                        else { outline.addLine(to: point) }
                    }
                }
                return outline
            }
            body = contours(trace.outline)
            eyes = contours(trace.eyes)
            nose = CGPoint(x: trace.nose[0], y: trace.nose[1])
            radius = CGFloat(trace.nose[2])
        }
    }

    private static func load(_ resource: String, count: Int) -> [Pose] {
        guard let url = Bundle.main.url(forResource: resource, withExtension: "json"),
              let data = try? Data(contentsOf: url),
              let all = try? JSONDecoder().decode([Trace].self, from: data),
              all.count == count,
              all.allSatisfy({ !$0.outline.isEmpty && $0.nose.count == 3 }) else { return [] }
        return all.map(Pose.init)
    }

    private static let monkey = load("MonkeyWalkContours", count: MonkeyTiming.frames)
    static var monkeyAvailable: Bool { !monkey.isEmpty }
    private static let portal = load("PortalContours", count: PortalTiming.frameCount)
    private static let roll = load("BackwardRollContours", count: RollTiming.frameCount)
    private static let combo = load("SaluteRollContours", count: 229)
    static var comboAvailable: Bool { !combo.isEmpty }
    static var portalAvailable: Bool { !portal.isEmpty }
    static var rollAvailable: Bool { !roll.isEmpty }
    // Overscan preserves the outer edges of the robot on wide lenses. The closer
    // camera path is already baked into these contours. Only the guide changes size.
    private static let referenceFOV = 76.0
    static let defaultFOV = 65.0
    static func projectionScale(_ degrees: Double) -> Double {
        let fov = degrees.isFinite && (1..<180).contains(degrees) ? degrees : defaultFOV
        return tan(referenceFOV * .pi / 360) / tan(fov * .pi / 360)
    }
    let shot: FilmShot
    let elapsed: Double
    let verticalFOV: Double

    private var sequence: (poses: [Pose], index: Int) {
        switch shot {
        case .monkey: (Self.monkey, MonkeyTiming.index(at: elapsed))
        case .combo: (Self.combo, RollTiming.index(at: elapsed, combined: true))
        case .backward: (Self.roll, RollTiming.index(at: elapsed))
        case .portal: (Self.portal, PortalTiming.index(at: elapsed))
        case .chair, .banana, .plate, .free: ([], 0)
        }
    }

    var body: some View {
        let rolling = shot == .backward || shot == .combo
        let (poses, index) = sequence
        if let landing = poses.last {
            let frame = poses[index]
            Canvas { context, size in
                // Leave a margin for the full travel even on a narrower lens.
                let projection = Self.projectionScale(verticalFOV)
                let scale = size.width / 1080 * (shot == .portal ? projection : min(1.34, projection))
                let transform = CGAffineTransform(a: scale, b: 0, c: 0, d: scale,
                                                  tx: size.width / 2 - 540 * scale,
                                                  ty: size.height / 2 - 960 * scale)
                func line(_ path: Path, _ color: Color, _ width: CGFloat) {
                    let scaled = path.applying(transform)
                    context.stroke(scaled, with: .color(.black.opacity(0.6)),
                                   style: .init(lineWidth: width + 1.6, lineCap: .round, lineJoin: .round))
                    context.stroke(scaled, with: .color(color),
                                   style: .init(lineWidth: width, lineCap: .round, lineJoin: .round))
                }
                if rolling && elapsed <= RollTiming.lead {
                    let end = landing.body.applying(transform)
                    context.stroke(end, with: .color(.black.opacity(0.55)),
                                   style: .init(lineWidth: 3, dash: [5, 4]))
                    context.stroke(end, with: .color(.gold),
                                   style: .init(lineWidth: 1.5, dash: [5, 4]))
                    let box = end.boundingRect
                    let label = Text("Landing").font(.caption.bold()).foregroundColor(.gold)
                    let center = CGPoint(x: box.midX, y: box.maxY + 19)
                    let rect = CGRect(x: center.x-35, y: center.y-11, width: 70, height: 22)
                    context.fill(Path(roundedRect: rect, cornerRadius: 11), with: .color(.black.opacity(0.68)))
                    context.draw(label, at: center)
                }
                line(frame.body, .live, 1.8)
                line(frame.eyes, .white.opacity(0.87), 1.2)
                guard shot == .portal else { return }
                let r = frame.radius + 3 / scale
                var target = Path(ellipseIn: CGRect(x: frame.nose.x-r, y: frame.nose.y-r, width: 2*r, height: 2*r))
                for sign in [-1.0,1.0] {
                    let dx = sign * r
                    target.move(to: CGPoint(x: frame.nose.x+dx, y: frame.nose.y))
                    target.addLine(to: CGPoint(x: frame.nose.x+dx+sign*5/scale, y: frame.nose.y))
                }
                line(target, .gold, 2)
            }
            .allowsHitTesting(false)
        } else {
            Text("Guide unavailable")
        }
    }
}
