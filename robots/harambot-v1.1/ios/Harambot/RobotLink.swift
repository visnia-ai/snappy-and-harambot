import CryptoKit
import Foundation
import Network
import Security

struct Pairing: Codable, Equatable {
    let host: String
    let pin: Data
    let token: String

    init?(host: String, code: String) {
        let address = host.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !address.isEmpty, let data = Data(base64Encoded: code.filter { !$0.isWhitespace }),
              data.count == 64 else { return nil }
        self.host = address
        pin = data.prefix(32)
        token = data.suffix(32).base64EncodedString()
    }

    enum Device: String { case robot = "paired-robot", mac = "paired-ai-mac" }

    private static func key(_ device: Device) -> [String: Any] { [
        kSecClass as String: kSecClassGenericPassword,
        kSecAttrService as String: "Harambot",
        kSecAttrAccount as String: device.rawValue
    ] }

    static func load(_ device: Device = .robot) -> Self? {
        var query = key(device)
        query[kSecReturnData as String] = true
        var item: CFTypeRef?
        guard SecItemCopyMatching(query as CFDictionary, &item) == errSecSuccess,
              let data = item as? Data else { return nil }
        return try? JSONDecoder().decode(Self.self, from: data)
    }

    func save(_ device: Device = .robot) -> Bool {
        guard let data = try? JSONEncoder().encode(self) else { return false }
        let values: [String: Any] = [
            kSecValueData as String: data,
            kSecAttrAccessible as String: kSecAttrAccessibleWhenUnlockedThisDeviceOnly
        ]
        let key = Self.key(device)
        let result = SecItemUpdate(key as CFDictionary, values as CFDictionary)
        if result == errSecItemNotFound {
            let item = key.merging(values) { _, new in new }
            return SecItemAdd(item as CFDictionary, nil) == errSecSuccess
        }
        return result == errSecSuccess
    }

    static func forget(_ device: Device = .robot) -> Bool {
        let result = SecItemDelete(key(device) as CFDictionary)
        return result == errSecSuccess || result == errSecItemNotFound
    }
}

/// Pin the peer's certificate before sending its own pairing secret.
/// Camera and AI traffic have separate connections so neither can queue ahead of Stop.
@MainActor
final class RobotLink {
    static let connectionClosed = "Connection closed."
    static let untrusted = "Couldn’t verify Harambot. Check the pairing code."
    private let connection: NWConnection
    private var closed = false
    private let receive: (Data) -> Void
    private let failed: (String) -> Void

    /// `extra` joins the first message (the token) on the Mac's channel: the run, or a run notice.
    init(_ pairing: Pairing, channel: String, extra: [String: Any] = [:], receive: @escaping (Data) -> Void,
         failed: @escaping (String) -> Void) {
        self.receive = receive
        self.failed = failed
        let tls = NWProtocolTLS.Options()
        sec_protocol_options_set_verify_block(tls.securityProtocolOptions, { _, trust, verify in
            let trustRef = sec_trust_copy_ref(trust).takeRetainedValue()
            let chain = SecTrustCopyCertificateChain(trustRef) as? [SecCertificate]
            guard let certificate = chain?.first else { verify(false); return }
            let digest = SHA256.hash(data: SecCertificateCopyData(certificate) as Data)
            verify(Data(digest) == pairing.pin)
        }, .main)
        let tcp = NWProtocolTCP.Options()
        tcp.noDelay = true
        let mac = channel == "ai"
        connection = NWConnection(host: NWEndpoint.Host(pairing.host), port: mac ? 8771 : 8770,
                                  using: NWParameters(tls: tls, tcp: tcp))
        connection.stateUpdateHandler = { [weak self] state in
            MainActor.assumeIsolated {
                guard let self, !self.closed else { return }
                switch state {
                case .ready:
                    self.send(extra.merging(["type": channel, "token": pairing.token]) { _, own in own })
                    self.read(4, header: true)
                case .waiting(.tls):
                    self.fail(mac ? "Couldn’t verify the Mac. Pair it again." : RobotLink.untrusted)
                case .failed(let error):
                    if case .tls = error {
                        self.fail(mac ? "Couldn’t verify the Mac. Pair it again." : RobotLink.untrusted)
                    } else {
                        self.fail(mac ? "Can’t reach the AI bridge on your Mac." : "Can’t reach Harambot. Check Wi-Fi and the Pi service.")
                    }
                default:
                    break
                }
            }
        }
        connection.start(queue: .main)
    }

    func send(_ message: [String: Any]) {
        guard !closed, var data = try? JSONSerialization.data(withJSONObject: message) else { return }
        data.append(10)
        connection.send(content: data, completion: .contentProcessed { [weak self] error in
            if error != nil { MainActor.assumeIsolated { self?.fail("Connection lost.") } }
        })
    }

    private func read(_ count: Int, header: Bool) {
        guard !closed else { return }
        connection.receive(minimumIncompleteLength: count, maximumLength: count) { [weak self] data, _, _, _ in
            MainActor.assumeIsolated {
                guard let self, !self.closed else { return }
                guard let data, data.count == count else { self.fail(Self.connectionClosed); return }
                if header {
                    let length = data.reduce(0) { ($0 << 8) | Int($1) }
                    guard (1...(4 << 20)).contains(length) else { self.fail("Invalid frame size."); return }
                    self.read(length, header: false)
                } else {
                    self.receive(data)
                    self.read(4, header: true)
                }
            }
        }
    }

    private func fail(_ message: String) {
        guard !closed else { return }
        close()
        failed(message)
    }

    func close() {
        closed = true
        connection.cancel()
    }
}
