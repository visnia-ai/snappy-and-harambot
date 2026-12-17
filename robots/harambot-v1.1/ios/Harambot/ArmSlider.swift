import SwiftUI

/// Slide-to-confirm control, like answering a call: the knob must travel nearly the full track and be released there.
struct ArmSlider: View {
    let title: String
    let action: () -> Void
    var height: CGFloat = 66

    @State private var offset: CGFloat = 0
    @State private var dragging = false
    @State private var done = false
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    private let inset: CGFloat = 5
    private let threshold = 0.9

    var body: some View {
        GeometryReader { proxy in
            let knob = height - inset * 2
            let travel = max(1, proxy.size.width - knob - inset * 2)
            let progress = min(1, offset / travel)
            ZStack(alignment: .leading) {
                Capsule().fill(Color.surface)
                Capsule().fill(Color.gold.opacity(0.12 + 0.18 * progress))
                    .frame(width: knob + inset * 2 + offset)
                label
                    .frame(maxWidth: .infinity)
                    .padding(.leading, knob + inset)
                    .padding(.trailing, inset * 3)
                    .opacity(max(0, 1 - progress * 1.6))
                Circle()
                    .fill(Color.gold.gradient)
                    .overlay {
                        Image(systemName: progress >= threshold ? "checkmark" : "bolt.fill")
                            .font(.system(size: knob * 0.4, weight: .bold))
                            .foregroundStyle(Color.base)
                    }
                    .shadow(color: .black.opacity(0.4), radius: 5, y: 3)
                    .frame(width: knob, height: knob)
                    .scaleEffect(dragging ? 1.05 : 1)
                    .offset(x: inset + offset)
            }
            .contentShape(Capsule())
            .gesture(
                DragGesture(minimumDistance: 4)
                    .onChanged { value in
                        guard !done else { return }
                        dragging = true
                        offset = min(travel, max(0, value.translation.width))
                    }
                    .onEnded { value in
                        guard !done else { return }
                        dragging = false
                        // A quick swipe can end before onChanged reports its last position.
                        offset = min(travel, max(0, value.translation.width))
                        if offset / travel >= threshold {
                            done = true
                            offset = travel
                            action()
                        } else {
                            withAnimation(.spring(duration: 0.35, bounce: 0.3)) { offset = 0 }
                        }
                    }
            )
            .animation(.spring(duration: 0.15), value: dragging)
        }
        .frame(height: height)
        .sensoryFeedback(.impact(weight: .medium), trigger: done) { _, new in new }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(title)
        .accessibilityHint("Slide right to confirm. With VoiceOver, double-tap.")
        .accessibilityAddTraits(.isButton)
        .accessibilityAction {
            guard !done else { return }
            done = true
            action()
        }
    }

    /// The prompt, with a light sweeping across it unless Reduce Motion is on.
    private var label: some View {
        let text = Text(title).font(.headline).lineLimit(1).minimumScaleFactor(0.7)
        return text.foregroundStyle(Color.muted)
            .overlay {
                TimelineView(.animation(minimumInterval: 1 / 30, paused: reduceMotion || dragging)) { context in
                    let period = 2.6
                    let t = context.date.timeIntervalSinceReferenceDate.truncatingRemainder(dividingBy: period) / period
                    let x = t * 3 - 1.5
                    text.foregroundStyle(LinearGradient(colors: [.clear, .white.opacity(0.9), .clear],
                                                        startPoint: UnitPoint(x: x, y: 0.5),
                                                        endPoint: UnitPoint(x: x + 0.5, y: 0.5)))
                }
                .opacity(reduceMotion ? 0 : 1)
            }
    }
}
