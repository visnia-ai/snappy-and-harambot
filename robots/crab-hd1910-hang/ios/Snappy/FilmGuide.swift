import SwiftUI

/// A viewfinder accessory only. No robot, capture session or shared take timer.
enum V7Angle: String, CaseIterable {
    case front = "A", low = "B", high = "C", top = "D"
    var title: String {
        switch self {
        case .front: "Front master"
        case .low: "Low angle"
        case .high: "High diagonal"
        case .top: "Overhead"
        }
    }
    var duetSetup: String {
        switch self {
        case .front: "103 cm front · centred · 18 cm high"
        case .low: "100 cm front · 33 cm left · 9 cm high"
        case .high: "90 cm front · 48 cm left · 68 cm high"
        case .top: "20 cm behind · 1 cm left · 129 cm high"
        }
    }
    var setup: String {
        switch self {
        case .front: "93 cm front · 5 cm left · 17 cm high"
        case .low: "83 cm front · 33 cm left · 8 cm high"
        case .high: "46 cm front · 55 cm right · 48 cm high"
        case .top: "3 cm behind · 5 cm left · 102 cm high"
        }
    }
}

struct V7Framing {
    var duet = false
    var angle: V7Angle?
    var hidden = false
}

extension V7Framing: RawRepresentable {
    init?(rawValue: String) {
        if rawValue.isEmpty { self.init(); return }
        let parts = rawValue.split(separator: "-")
        guard parts.count == 3, let angle = V7Angle(rawValue: String(parts[1])) else { return nil }
        self.init(duet: parts[0] == "duet", angle: angle, hidden: parts[2] == "hidden")
    }

    var rawValue: String {
        guard let angle else { return "" }
        return [duet ? "duet" : "solo", angle.rawValue, hidden ? "hidden" : "shown"].joined(separator: "-")
    }
}

struct V7Guide: View {
    @Binding var framing: V7Framing
    @State private var choosing = false
    @State private var playing = false
    @State private var index: Int?
    private var angle: V7Angle? { framing.angle }
    private var duet: Bool { framing.duet }
    private var hidden: Bool { framing.hidden }
    @Environment(\.scenePhase) private var phase

    private var frameInterval: Int { duet ? 160 : 120 }

    private func reset() {
        playing = false
        index = nil
    }

    var body: some View {
        GeometryReader { proxy in
            if let angle, !hidden {
                let w = min(proxy.size.width, proxy.size.height * 9/16)
                let h = w * 16/9
                V7Outline(angle: angle, index: index, duet: duet)
                    .frame(width: w, height: h)
                    .frame(width: proxy.size.width, height: proxy.size.height)
                    .allowsHitTesting(false).accessibilityHidden(true)
            }
            VStack(spacing:4) {
                HStack(spacing:6) {
                    Button { choosing.toggle() } label: {
                        Label(angle.map { (duet ? "Duet · " : "V7 · ") + $0.rawValue + " " + $0.title } ?? "V7 guides",
                              systemImage:"viewfinder")
                            .lineLimit(1).minimumScaleFactor(0.7)
                            .frame(minHeight:40).padding(.horizontal,10)
                    }.accessibilityIdentifier("v7Guides")
                    if angle != nil {
                        Spacer(minLength:0)
                        if !hidden {
                            Button {
                                if playing { reset() }
                                else { index = 0; playing = true }
                            } label: {
                                Text(playing ? "Stop guide" : "Preview")
                                    .foregroundStyle(Color.live).frame(minHeight:44)
                            }.accessibilityIdentifier("v7Preview")
                        }
                        Button {
                            reset()
                            framing.hidden.toggle()
                        } label: {
                            Image(systemName:hidden ? "eye.slash" : "eye").frame(width:42,height:44)
                        }.accessibilityLabel(hidden ? "Show guide" : "Hide guide")
                    }
                }
                if choosing {
                    angleOptions(duet: true)
                    angleOptions(duet: false)
                    Button("Guides off") {
                        reset()
                        framing = V7Framing()
                        choosing = false
                    }.frame(minHeight: 36)
                }
                if let angle, !hidden {
                    if let index {
                        Text(String(format:"Guide only · %.2f / 61.44 s",Double(index) * Double(frameInterval) / 1000))
                            .monospacedDigit().foregroundStyle(Color.live)
                            .accessibilityIdentifier("v7Clock")
                        Text("No recording or motion · Keep phone still")
                    } else {
                        Text(duet ? angle.duetSetup : angle.setup).foregroundStyle(Color.live)
                        Text(duet ? "From Snappy · 1× portrait · DJ prepared" : "Face Snappy · Mint = Hold · Gold = travel")
                    }
                }
            }
            .font(.caption.bold()).lineLimit(1).minimumScaleFactor(0.74)
            .padding(.horizontal,8).padding(.bottom,angle != nil && !hidden ? 8 : 0)
            .foregroundStyle(.white).background(.black.opacity(0.72),in:RoundedRectangle(cornerRadius:16))
            .padding(.horizontal,12).padding(.top,66)
        }
        .onChange(of:phase) { if phase != .active { reset() } }
        .onDisappear { reset() }
        .task(id:playing) {
            guard playing else { return }
            let start = ContinuousClock.now
            let interval = frameInterval
            for i in 0..<(61_440 / interval) {
                guard !Task.isCancelled else { return }
                index = i
                do { try await Task.sleep(until:start.advanced(by:.milliseconds((i+1)*interval)),clock:.continuous) }
                catch { return }
            }
            if !Task.isCancelled { reset() }
        }
    }

    private func angleOptions(duet: Bool) -> some View {
        HStack(spacing: 4) {
            Text(duet ? "Duet" : "Snappy")
                .frame(width: 60, alignment: .leading)
            ForEach(V7Angle.allCases, id: \.self) { item in
                Button {
                    reset()
                    framing = V7Framing(duet: duet, angle: item)
                    choosing = false
                } label: {
                    Text(item.rawValue)
                        .frame(maxWidth: .infinity, minHeight: 44)
                        .background(framing.angle == item && framing.duet == duet ? Color.surface : .clear,
                                    in: Capsule())
                }
                .accessibilityLabel((duet ? "Duet " : "") + item.rawValue + " · " + item.title)
                .accessibilityIdentifier((duet ? "duetGuide" : "guide") + item.rawValue)
            }
        }
    }

}

/// Keep the camera and overlay in the same portrait rectangle. Read each sheet
/// once when crossing an eight-count boundary and show one tile at a time.
private struct V7Outline: UIViewRepresentable {
    let angle: V7Angle
    let index: Int?
    let duet: Bool

    func makeUIView(context: Context) -> UIView {
        let view = UIView()
        view.backgroundColor = .clear
        view.isUserInteractionEnabled = false
        view.clipsToBounds = true
        view.layer.contentsGravity = .resize
        return view
    }

    func updateUIView(_ view: UIView, context: Context) {
        let name = duet ?
            "Duet" + angle.rawValue + (index.map { "Motion" + String($0 / 32) } ?? "") :
            "V7" + angle.rawValue + (index.map { String($0 / 32) } ?? "Hold")
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        defer { CATransaction.commit() }
        if view.accessibilityIdentifier != name || view.layer.contents == nil {
            guard let file = Bundle.main.url(forResource: name, withExtension: "png"),
                  let image = UIImage(contentsOfFile: file.path)?.cgImage else {
                view.layer.contents = nil
                assertionFailure("V7 guide missing " + name)
                return
            }
            view.layer.contents = image
            view.accessibilityIdentifier = name
        }
        if let index {
            view.layer.contentsRect = CGRect(x: CGFloat(index % 8) / 8,
                y: CGFloat((index % 32) / 8) / 4, width: 0.125, height: 0.25)
        } else {
            view.layer.contentsRect = CGRect(x: 0, y: 0, width: 1, height: 1)
        }
    }
}

/// Portrait 1× rehearsal silhouettes use the same rectangle as the clean camera feed.
struct PerformanceGuide: View {
    let shot: PartyShot
    private var setup: (String, String) {
        switch shot {
        case .stunts: ("PerformanceStunts", "Face the lens · leave room on the right")
        case .solo: ("PerformanceSolo", "Claws down · centre the shell")
        default: ("PerformanceProp", "Soft prop in grip · match front feet at left")
        }
    }

    var body: some View {
        GeometryReader { proxy in
            let w = min(proxy.size.width,proxy.size.height * 9/16)
            ZStack {
                Image(setup.0).resizable().frame(width:w,height:w*16/9)
                Text("1×  ·  " + setup.1).font(.caption.bold())
                    .multilineTextAlignment(.center).foregroundStyle(.white)
                    .padding(9).background(.black.opacity(0.7),in:Capsule())
                    .offset(y: -w * 0.43)
            }.frame(width:proxy.size.width,height:proxy.size.height)
        }.allowsHitTesting(false)
    }
}
