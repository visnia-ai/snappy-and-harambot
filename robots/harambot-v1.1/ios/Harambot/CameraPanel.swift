import SwiftUI

struct CameraPanel: View {
    let robot: Remote

    var body: some View {
        let camera = robot.camera
        ZStack {
            if let frame = camera.frame {
                Color.black
                Image(uiImage: frame).resizable().scaledToFit()
                    .accessibilityLabel("Live camera feed")
                    .overlay {
                        // Over the picture itself, so the outlines stay on their objects whatever the panel's shape.
                        if camera.avoidance.enabled, let scan = camera.avoidance.scan { ObstacleOverlay(scan: scan) }
                    }
            } else if camera.running {
                viewfinder
                ProgressView("Starting camera…").font(.footnote.weight(.medium))
            } else if robot.connected && robot.phase != .shutdown {
                Button {
                    if let pairing = robot.paired { camera.start(pairing) }
                } label: {
                    ZStack {
                        viewfinder
                        VStack(spacing: 8) {
                            Label("Start camera", systemImage: "video.fill")
                                .font(.subheadline.bold()).padding(.horizontal, 18).frame(height: 46)
                                .foregroundStyle(Color.gold)
                                .background(Color.gold.opacity(0.13), in: Capsule())
                            if let error = camera.error {
                                Text(error).font(.footnote).foregroundStyle(Color.muted).multilineTextAlignment(.center)
                            }
                        }
                    }
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .accessibilityIdentifier("cameraStart")
            } else {
                viewfinder
                BotMark().stroke(Color.muted.opacity(0.5), lineWidth: 2)
                    .aspectRatio(1, contentMode: .fit).frame(maxWidth: 94, maxHeight: 94)
                    .padding(.vertical, 16)
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .overlay(alignment: .topTrailing) {
            if camera.running {
                Button { robot.endAI(); camera.stop() } label: {
                    Image(systemName: "video.slash.fill").foregroundStyle(.white)
                        .frame(width: 44, height: 44).background(.black.opacity(0.6), in: Circle())
                }
                .padding(8)
                .accessibilityLabel("Stop camera")
            }
        }
        .clipShape(RoundedRectangle(cornerRadius: 22))
        .overlay {
            RoundedRectangle(cornerRadius: 22).stroke(.white.opacity(0.09)).allowsHitTesting(false)
        }
    }

    private var viewfinder: some View {
        Canvas { context, size in
            var grid = Path()
            let w = size.width, h = size.height
            for x in stride(from: w / 2, to: w, by: 28) {
                for column in [x, w - x] {
                    grid.move(to: CGPoint(x: column, y: 0))
                    grid.addLine(to: CGPoint(x: column, y: h))
                }
            }
            for y in stride(from: h / 2, to: h, by: 28) {
                for row in [y, h - y] {
                    grid.move(to: CGPoint(x: 0, y: row))
                    grid.addLine(to: CGPoint(x: w, y: row))
                }
            }
            context.stroke(grid, with: .color(.white.opacity(0.05)), lineWidth: 0.7)
        }
        .background(RadialGradient(colors: [Color.surface, .black.opacity(0.65)], center: .center,
                                   startRadius: 0, endRadius: 270))
    }
}

/// What the obstacle view sees, drawn over the camera picture: each object (people included, not marked apart since
/// 2026-12-15, the user) tinted and outlined in mint, corner marks round it and its distance above. It only shows:
/// nothing here steers.
struct ObstacleOverlay: View {
    let scan: ObjectScan

    private static let object = (red: 0.37, green: 0.95, blue: 0.82)
    private static let ink = Color(red: 0.03, green: 0.09, blue: 0.16)

    private static func bytes(_ colour: (red: Double, green: Double, blue: Double)) -> (UInt8, UInt8, UInt8) {
        (UInt8(colour.red * 255), UInt8(colour.green * 255), UInt8(colour.blue * 255))
    }

    var body: some View {
        Canvas { context, size in
            if let tint = scan.tint(object: Self.bytes(Self.object), person: Self.bytes(Self.object)) {
                context.opacity = 0.3
                context.draw(Image(decorative: tint, scale: 1), in: CGRect(origin: .zero, size: size))
                context.opacity = 1
            }
            // Furthest first, so the nearest object's marks and label are on top.
            for object in scan.objects.sorted(by: { ($0.belowView ? 0 : $0.range ?? 9) > ($1.belowView ? 0 : $1.range ?? 9) }) {
                let colour = Color(red: Self.object.red, green: Self.object.green, blue: Self.object.blue)
                var edge = Path()
                for line in object.outlines {
                    edge.addLines(line.map { CGPoint(x: $0.x * size.width, y: $0.y * size.height) })
                    edge.closeSubpath()
                }
                context.stroke(edge, with: .color(colour), style: StrokeStyle(lineWidth: 1.5, lineJoin: .round))

                let box = CGRect(x: object.box.minX * size.width, y: object.box.minY * size.height,
                                 width: object.box.width * size.width, height: object.box.height * size.height)
                    .insetBy(dx: -4, dy: -4).intersection(CGRect(origin: .zero, size: size).insetBy(dx: 1.5, dy: 1.5))
                let arm = max(5, min(14, min(box.width, box.height) * 0.28))
                var corners = Path()
                for (x, dx) in [(box.minX, arm), (box.maxX, -arm)] {
                    for (y, dy) in [(box.minY, arm), (box.maxY, -arm)] {
                        corners.move(to: CGPoint(x: x + dx, y: y))
                        corners.addLine(to: CGPoint(x: x, y: y))
                        corners.addLine(to: CGPoint(x: x, y: y + dy))
                    }
                }
                context.stroke(corners, with: .color(colour), style: StrokeStyle(lineWidth: 2.5, lineCap: .square))

                // "0.8 m", or "under 0.3 m" for one standing below the picture; small ones get no label.
                var label: String?
                if object.belowView, let near = scan.nearEdge {
                    label = "under " + ObstacleAvoidance.metres(near)
                } else if let range = object.range {
                    label = ObstacleAvoidance.metres(range)
                }
                guard let label, box.width >= 26 else { continue }
                let text = context.resolve(Text(label)
                    .font(.system(size: 10, weight: .heavy, design: .rounded)).foregroundColor(Self.ink))
                let measure = text.measure(in: size)
                let pill = CGSize(width: measure.width + 10, height: measure.height + 4)
                // Above the box; inside its top where the box reaches the picture's edge.
                let y = box.minY - pill.height - 3 >= 2 ? box.minY - pill.height - 3 : box.minY + 3
                let x = min(max(2, box.minX), size.width - pill.width - 2)
                let plate = CGRect(origin: CGPoint(x: x, y: y), size: pill)
                context.fill(Path(roundedRect: plate, cornerRadius: 4), with: .color(colour))
                context.draw(text, at: CGPoint(x: plate.midX, y: plate.midY))
            }
        }
        .allowsHitTesting(false)
        .accessibilityElement()
        .accessibilityIdentifier("obstacleOutlines")
        .accessibilityLabel("Detected objects")
        .accessibilityValue("\(scan.objects.count) outlined")
    }
}
