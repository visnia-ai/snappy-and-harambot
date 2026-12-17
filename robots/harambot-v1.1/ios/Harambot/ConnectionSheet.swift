import SwiftUI
import VisionKit

struct ConnectionSheet: View {
    @Bindable var robot: Remote
    @Binding var newPairing: Pairing?
    @Environment(\.dismiss) private var dismiss
    @State private var address = "harambot.local"
    @State private var code = ""
    @State private var scanning = false
    @State private var scannerError = false
    @State private var macSettings = false

    var body: some View {
        NavigationStack {
            Form {
                if robot.connected {
                    Section {
                        LabeledContent("Connected", value: robot.paired?.host ?? "")
                        Button("Disconnect", role: .destructive) {
                            robot.disconnect()
                            dismiss()
                        }
                    }
                    Section {
                        Picker("Power source", selection: $robot.benchSupply) {
                            Text("Battery").tag(false)
                            Text("Bench supply").tag(true)
                        }
                        .accessibilityIdentifier("powerSource")
                        LabeledContent("Voltage", value: robot.battery?.voltageLabel ?? "Unavailable")
                        if let start = robot.initialCharge, let current = robot.battery?.percent {
                            LabeledContent("Since connecting") {
                                HStack(spacing: 8) {
                                    BatteryGauge(percent: start)
                                    Image(systemName: "arrow.right").font(.caption.bold())
                                    BatteryGauge(percent: current)
                                }
                            }
                            .accessibilityElement(children: .ignore)
                            .accessibilityLabel("Battery since connecting")
                            .accessibilityValue("From \(start)% to \(current)%")
                            .accessibilityIdentifier("chargeUsed")
                        }
                    } footer: {
                        if !robot.benchSupply {
                            Text("The battery icon shows the last idle estimate. During motion, live voltage appears below it.")
                        }
                    }
                } else {
                    Section {
                        TextField("Pi hostname or IP address", text: $address)
                            .textContentType(.URL).keyboardType(.URL).accessibilityIdentifier("host")
                        if DataScannerViewController.isSupported && DataScannerViewController.isAvailable {
                            Button { scanning = true } label: {
                                Label("Scan pairing QR code", systemImage: "qrcode.viewfinder")
                            }
                        }
                        if Pairing(host: address, code: code) != nil {
                            HStack {
                                Label("Pairing code added", systemImage: "checkmark.circle.fill")
                                Spacer()
                                Button("Clear") { code = "" }
                            }
                        } else {
                            // A pairing code isn't an account password. Avoid the system's Save Password overlay.
                            TextField("Paste pairing code", text: $code)
                                .textContentType(.oneTimeCode)
                                .keyboardType(.asciiCapable)
                                .privacySensitive()
                                .accessibilityIdentifier("code")
                        }
                    } header: {
                        Text("Raspberry Pi")
                    } footer: {
                        Text("Use the code from Harambot’s phone setup on your Mac. Connect both devices to the same Wi-Fi.")
                    }
                    .textInputAutocapitalization(.never).autocorrectionDisabled()
                    Section {
                        Button("Pair and connect") {
                            guard let pairing = Pairing(host: address, code: code) else { return }
                            // Dismissing re-enables search before onDismiss installs the replacement.
                            robot.stopSearching()
                            newPairing = pairing
                            dismiss()
                        }
                        .disabled(Pairing(host: address, code: code) == nil || robot.phase == .connecting)
                        .accessibilityIdentifier("pair")
                    }
                    if let paired = robot.paired {
                        Section("Saved pairing") {
                            LabeledContent("Harambot", value: paired.host)
                            Button("Forget this pairing", role: .destructive) {
                                robot.forgetPairing()
                                dismiss()
                            }
                        }
                    }
                }
                Section("AI mode") {
                    Button(robot.mac?.host ?? "Pair Mac") { macSettings = true }
                        .accessibilityIdentifier("macSettings")
                }
            }
            .sheet(isPresented: $macSettings) { MacPairingSheet(robot: robot) }
            .navigationTitle("Connection")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar { Button("Done") { dismiss() } }
            .onAppear { address = robot.paired?.host ?? "harambot.local" }
            .sheet(isPresented: $scanning) {
                NavigationStack {
                    PairingScanner { result in
                        scanning = false
                        if let result, Pairing(host: address, code: result) != nil { code = result }
                        else { scannerError = true }
                    }
                    .navigationTitle("Scan pairing code")
                    .navigationBarTitleDisplayMode(.inline)
                    .toolbar { Button("Cancel") { scanning = false } }
                }
            }
            .alert("Couldn’t read a pairing code. Try pasting it instead.", isPresented: $scannerError) {}
        }
    }
}

struct PairingScanner: UIViewControllerRepresentable {
    let result: (String?) -> Void

    final class Coordinator: NSObject, DataScannerViewControllerDelegate {
        let result: (String?) -> Void
        init(_ result: @escaping (String?) -> Void) { self.result = result }

        func dataScanner(_ scanner: DataScannerViewController, didAdd items: [RecognizedItem],
                         allItems: [RecognizedItem]) {
            if case let .barcode(code) = items.first {
                scanner.stopScanning()
                result(code.payloadStringValue)
            }
        }

        func dataScanner(_ scanner: DataScannerViewController,
                         becameUnavailableWithError error: DataScannerViewController.ScanningUnavailable) {
            result(nil)
        }
    }

    func makeCoordinator() -> Coordinator { Coordinator(result) }

    func makeUIViewController(context: Context) -> DataScannerViewController {
        let scanner = DataScannerViewController(recognizedDataTypes: [.barcode(symbologies: [.qr])],
                                                isHighlightingEnabled: true)
        scanner.delegate = context.coordinator
        Task { @MainActor in
            do { try scanner.startScanning() } catch { result(nil) }
        }
        return scanner
    }

    func updateUIViewController(_ controller: DataScannerViewController, context: Context) {}
}
