import SwiftUI

struct DJFramingTimer: View {
    let dj: DJRemote
    var canExtend = true

    var body: some View {
        if dj.stage == "ready" {
            TimelineView(.periodic(from: .now, by: 0.25)) { _ in
                if let seconds = dj.framingSeconds {
                    Text("DJ framing · \(seconds) s left").monospacedDigit()
                        .accessibilityIdentifier("djFramingTime")
                }
            }
            if canExtend && dj.canExtend {
                Button("Add 15 s") { dj.extend() }.accessibilityIdentifier("djExtend")
            }
        }
    }
}

struct DJSetup: View {
    let dj: DJRemote
    let hasClock: Bool
    let mayPrepare: Bool
    var race = false
    let stop: () -> Void
    @State private var host = "harambot.local"
    @State private var code = ""
    @State private var error = ""
    @State private var changingPair = false
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            Form {
                Section("Harambot") {
                    Text(dj.status)
                    if !dj.connected {
                        if let saved = dj.savedPairing, !changingPair || dj.powered {
                            Button("Reconnect Harambot") { dj.connect(saved) }
                            if !dj.powered {
                                Button("Change pairing") { host = saved.host; changingPair = true }
                            }
                        } else {
                            TextField("Host", text: $host).textInputAutocapitalization(.never).autocorrectionDisabled()
                            SecureField("Pairing code", text: $code)
                            Button("Pair Harambot") {
                                guard let pair = DJPairing(host: host, code: code) else {
                                    error = "Enter the Harambot pairing code."; return
                                }
                                error = ""
                                code = ""
                                changingPair = false
                                dj.connect(pair)
                            }
                            if !error.isEmpty { Text(error) }
                        }
                    }
                    if dj.idle && mayPrepare {
                        ArmSlider(title: "Slide for Harambot Stand") { dj.arm() }.frame(height: 66)
                    }
                    if !race && dj.current && dj.stage == "stand" && mayPrepare {
                        Button("Prepare DJ") { dj.prepare() }.disabled(!hasClock)
                        if !hasClock { Text("Connect Snappy with the Seven timing runtime to prepare DJ.") }
                    } else if dj.current && ["preparing", "ready", "playing", "tail"].contains(dj.stage) {
                        Button("Return DJ") { dj.withdraw() }.disabled(!mayPrepare)
                    }
                    DJFramingTimer(dj: dj, canExtend: mayPrepare)
                    if dj.canStop {
                        Text("Support Harambot before releasing torque.").foregroundStyle(.orange)
                        Button("Stop Harambot · release torque", role: .destructive) { stop() }
                    }
                    if dj.enabled && !dj.powered { Button("Disconnect DJ · solo") { dj.disconnect() } }
                }
            }
            .navigationTitle("Harambot DJ")
            .toolbar { Button("Done") { dismiss() } }
        }
    }
}
