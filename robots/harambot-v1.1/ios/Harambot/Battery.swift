import SwiftUI

struct BatteryReading: Equatable {
    let volts: Double
    let percent: Int?

    var voltageLabel: String { String(format: "%.1f V", volts) }

    init?(_ volts: Double?, estimateCharge: Bool) {
        guard let volts, volts.isFinite, volts > 0 else { return nil }
        self.volts = volts
        percent = estimateCharge && volts <= 8.6 ? Self.estimate(volts) : nil
    }

    // Same 2S idle-voltage curve and 5% steps as Studio's harambotBattery.ts.
    private static let curve: [(Double, Double)] = [
        (6.60, 0), (6.81, 10), (7.02, 20), (7.14, 30), (7.39, 50),
        (7.75, 70), (7.91, 80), (8.11, 90), (8.40, 100)
    ]

    private static func estimate(_ volts: Double) -> Int {
        for ((low, start), (high, end)) in zip(curve, curve.dropFirst()) where volts <= high {
            let fraction = max(0, (volts - low) / (high - low))
            return Int(((start + fraction * (end - start)) / 5).rounded()) * 5
        }
        return 100
    }
}

struct BatteryGauge: View {
    let percent: Int

    private var tint: Color {
        percent <= 10 ? .red : percent <= 20 ? .orange : .green
    }

    var body: some View {
        // Tint the case too at low charge, so even an empty battery is visibly red.
        let outline = percent <= 20 ? tint : Color.white.opacity(0.72)
        HStack(spacing: 1.5) {
            RoundedRectangle(cornerRadius: 4.5, style: .continuous)
                .strokeBorder(outline, lineWidth: 1.5)
                .frame(width: 34, height: 17)
                .overlay(alignment: .leading) {
                    RoundedRectangle(cornerRadius: 2, style: .continuous)
                        .fill(tint)
                        .frame(width: 28 * CGFloat(percent) / 100, height: 11)
                        .padding(.leading, 3)
                }
            UnevenRoundedRectangle(bottomTrailingRadius: 2, topTrailingRadius: 2)
                .fill(outline)
                .frame(width: 2.5, height: 7)
        }
        .accessibilityHidden(true)
    }
}

struct BatteryIndicator: View {
    let percent: Int?
    let voltage: String?

    var body: some View {
        VStack(spacing: 3) {
            if let percent {
                BatteryGauge(percent: percent)
            } else {
                Image(systemName: "bolt.fill").foregroundStyle(Color.muted)
            }
            if let voltage {
                Text(voltage).font(.caption.weight(.semibold)).monospacedDigit()
                    .lineLimit(1).minimumScaleFactor(0.75)
            }
        }
        .frame(width: 44, height: 44)
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("Harambot battery")
        .accessibilityValue([percent.map { "Idle estimate \($0)%" }, voltage].compactMap { $0 }.joined(separator: ", "))
        .accessibilityIdentifier("robotBattery")
    }
}
