import SwiftUI
import VisionKit

struct MacPairingSheet: View {
    @Bindable var robot: Remote
    @Environment(\.dismiss) private var dismiss
    @State private var address = ""
    @State private var code = ""
    @State private var scanning = false
    @State private var error = ""

    var body: some View {
        NavigationStack {
            Form {
                Section {
                    TextField("Mac hostname or IP address", text: $address)
                        .keyboardType(.URL).accessibilityIdentifier("macHost")
                    if DataScannerViewController.isSupported && DataScannerViewController.isAvailable {
                        Button { scanning = true } label: { Label("Scan Mac code", systemImage: "qrcode.viewfinder") }
                    }
                    if Pairing(host: address, code: code) == nil {
                        TextField("Paste Mac code", text: $code)
                            .textContentType(.oneTimeCode).keyboardType(.asciiCapable)
                            .privacySensitive().accessibilityIdentifier("macCode")
                    } else {
                        Label("Mac code added", systemImage: "checkmark.circle.fill")
                    }
                    Button("Pair Mac") {
                        guard let mac = Pairing(host: address, code: code) else { return }
                        guard mac.pin != robot.paired?.pin else { error = "Use the Mac code, not the Pi code."; return }
                        guard mac.save(.mac) else { error = "Couldn’t save the Mac pairing."; return }
                        robot.mac = mac
                        dismiss()
                    }
                    .disabled(Pairing(host: address, code: code) == nil)
                    .accessibilityIdentifier("pairMac")
                } header: {
                    Text("Run ai_bridge.py --pair on your Mac")
                } footer: {
                    Text("AI mode streams your iPhone microphone and selected Harambot camera frames through this Mac to OpenAI. Keep the bridge running on trusted Wi-Fi.")
                }
                .textInputAutocapitalization(.never).autocorrectionDisabled()
                if !error.isEmpty { Text(error).foregroundStyle(Color.gold) }
                if let mac = robot.mac {
                    Section {
                        LabeledContent("Paired Mac", value: mac.host)
                        Button("Forget Mac", role: .destructive) {
                            guard Pairing.forget(.mac) else { error = "Couldn’t forget this Mac."; return }
                            robot.mac = nil
                            dismiss()
                        }
                    }
                }
            }
            .navigationTitle("AI mode").navigationBarTitleDisplayMode(.inline)
            .toolbar { Button("Done") { dismiss() } }
            .onAppear { address = robot.mac?.host ?? "" }
            .sheet(isPresented: $scanning) {
                NavigationStack {
                    PairingScanner { result in
                        scanning = false
                        if let result, Pairing(host: "mac", code: result) != nil { code = result }
                        else { error = "Couldn’t read this code." }
                    }
                    .toolbar { Button("Cancel") { scanning = false } }
                }
            }
        }
    }
}

struct AIPanel: View {
    let ai: AIMode
    let robot: Remote
    @State private var showMap = false
    @State private var expanded: String?

    var body: some View {
        VStack(spacing: 10) {
            HStack {
                Label("AI mode", systemImage: ai.live ? "mic.fill" : "waveform")
                    .font(.headline).foregroundStyle(ai.live ? Color.live : Color.gold)
                Spacer()
                Button { showMap.toggle() } label: {
                    Label(showMap ? "Voice" : "Views (\(ai.map.count))", systemImage: showMap ? "waveform" : "map")
                        .font(.subheadline.bold()).frame(minHeight: 44)
                }
                .disabled(ai.map.isEmpty)
                .accessibilityIdentifier("showMap")
                Button("End AI") { robot.endAI() }
                    .font(.subheadline.bold()).foregroundStyle(.white)
                    .padding(.horizontal, 12).frame(height: 44)
                    .background(Color.surface, in: Capsule())
                    .accessibilityIdentifier("endAI")
            }
            ScrollView {
                VStack(alignment: .leading, spacing: 9) {
                    if showMap {
                        ForEach(ai.map) { place in
                            Button {
                                expanded = expanded == place.id ? nil : place.id
                            } label: {
                                VStack(alignment: .leading, spacing: 6) {
                                    HStack {
                                        if let image = place.image, expanded != place.id {
                                            Image(uiImage: image).resizable().scaledToFit().frame(width: 64)
                                                .clipShape(RoundedRectangle(cornerRadius: 7))
                                        }
                                        VStack(alignment: .leading, spacing: 3) {
                                            Text(place.found ? "Found · " + place.id.capitalized : place.id.capitalized)
                                                .foregroundStyle(place.found ? Color.live : Color.gold)
                                            Text(place.label)
                                        }
                                    }
                                    if let image = place.image, expanded == place.id {
                                        Image(uiImage: image).resizable().scaledToFit()
                                    }
                                }
                                .font(.subheadline.weight(.medium))
                            }
                            .buttonStyle(.plain)
                            .accessibilityLabel(place.label)
                            .accessibilityValue(place.id)
                            .accessibilityIdentifier("view-\(place.id)")
                        }
                    } else {
                        Text(ai.status).font(.headline).foregroundStyle(Color.gold).accessibilityIdentifier("aiStatus")
                        if !ai.heard.isEmpty { Text(ai.heard).foregroundStyle(Color.muted) }
                        if !ai.speech.isEmpty { Text(ai.speech) }
                        if ai.live && ai.heard.isEmpty && ai.speech.isEmpty {
                            Text(robot.motion ? "Try “Find my red mug” or “Wave”." : "Try “What can you see?”")
                                .foregroundStyle(Color.muted)
                        }
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(14)
            }
            .background(Color.surface, in: RoundedRectangle(cornerRadius: 16))
            if let proposal = ai.proposal {
                HStack {
                    Button("Decline") { ai.confirm(false) }.foregroundStyle(Color.muted)
                    Spacer()
                    Button("Run \(policyName(proposal))") { ai.confirm(true) }
                        .buttonStyle(.borderedProminent).foregroundStyle(Color.base)
                        .accessibilityIdentifier("confirmAI")
                }
                .font(.headline).frame(minHeight: 44)
            }
        }
    }
}
