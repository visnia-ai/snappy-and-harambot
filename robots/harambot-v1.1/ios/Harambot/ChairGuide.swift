import SwiftUI

/// Recorded from a 50 Hz walk_lift2m_sym_20261203 simulation, sampled at 24 fps.
/// These are timed joystick requests, not measurements of the physical chair.
enum ChairRoute {
    static let duration = 17.4
    static let frames = 433   // Includes 0.6 s for the feet to settle.
    static let turnRate = 0.44

    static func command(at t: Double) -> (speed: Double, yaw: Double) {
        switch t {
        case 0.8..<2.8, 14.8..<16.6: (0.15, -turnRate)
        case 5.6..<7.6: (0.15, turnRate)
        case 10.2..<12: (0.15, 0.41)
        case 0..<duration: (0.19, 0)
        default: (0, 0)
        }
    }
}

struct ChairGuide: View {
    let elapsed: Double
    let verticalFOV: Double

    private struct Trace: Decodable {
        let chair: [[Int]]
        let trail: [Int]
        let poses: [[[Int]]]
    }

    private struct Drawing {
        let chair, trail: Path
        let poses: [Path]
        init?() {
            guard let url = Bundle.main.url(forResource: "ChairContours", withExtension: "json"),
                  let data = try? Data(contentsOf: url),
                  let trace = try? JSONDecoder().decode(Trace.self, from: data),
                  trace.poses.count == ChairRoute.frames else { return nil }

            func path(_ rings: [[Int]], closed: Bool = true) -> Path {
                var p = Path()
                for ring in rings where ring.count >= 4 && ring.count.isMultiple(of: 2) {
                    p.move(to: CGPoint(x: ring[0], y: ring[1]))
                    for i in stride(from: 2, to: ring.count, by: 2) {
                        p.addLine(to: CGPoint(x: ring[i], y: ring[i+1]))
                    }
                    if closed { p.closeSubpath() }
                }
                return p
            }
            chair = path(trace.chair)
            trail = path([trace.trail], closed: false)
            poses = trace.poses.map { path($0) }
            guard !chair.isEmpty, !trail.isEmpty, poses.allSatisfy({ !$0.isEmpty }) else { return nil }
        }
    }
    private static let drawing = Drawing()
    static var available: Bool { drawing != nil }

    var body: some View {
        if let drawing = Self.drawing {
            let time = max(0, elapsed - PortalTiming.lead)
            let index = min(ChairRoute.frames - 1, Int(time * 24))
            Canvas { context, size in
                let scale = size.width / 1080 * min(1.23, FilmGuide.projectionScale(verticalFOV))
                let transform = CGAffineTransform(a: scale, b: 0, c: 0, d: scale,
                                                  tx: size.width / 2 - 540 * scale,
                                                  ty: size.height / 2 - 960 * scale)
                func edge(_ path: Path, _ color: Color, _ width: CGFloat, dash: [CGFloat] = []) {
                    for (ink, weight) in [(Color.black.opacity(0.65), width+1.6), (color, width)] {
                        context.stroke(path, with: .color(ink), style: .init(lineWidth: weight,
                            lineCap: .round, lineJoin: .round, dash: dash))
                    }
                }
                let chair = drawing.chair.applying(transform)
                let trail = drawing.trail.applying(transform)
                let robot = drawing.poses[index].applying(transform)
                context.fill(chair, with: .color(Color.gold.opacity(0.09)), style: .init(eoFill: true))
                edge(chair, .gold, 1.5, dash: [6, 4])
                edge(trail, .live.opacity(0.8), 1.6, dash: [3, 6])
                context.fill(robot, with: .color(Color.live.opacity(0.12)), style: .init(eoFill: true))
                edge(robot, .live, 2)
                if time == 0 {
                    func tag(_ text: String, _ center: CGPoint, _ color: Color) {
                        let rect = CGRect(x: center.x-31, y: center.y-11, width: 62, height: 22)
                        context.fill(Path(roundedRect: rect, cornerRadius: 11), with: .color(.black.opacity(0.76)))
                        context.draw(Text(text).font(.caption.bold()).foregroundColor(color), at: center)
                    }
                    let box = robot.boundingRect
                    tag("Start", CGPoint(x: box.maxX+38, y: box.midY), .live)
                    tag("Chair", CGPoint(x: chair.boundingRect.midX, y: chair.boundingRect.midY), .gold)
                }
            }.allowsHitTesting(false)
        } else {
            Text("Chair guide unavailable")
        }
    }
}
