import Foundation
import CryptoKit
import Security

/// The phone signs only a fresh shutdown request. The Mac pairs the exported PUBLIC key over USB.
struct ShutdownKey {
    private let key: P256.Signing.PrivateKey
    var identity: String { key.publicKey.derRepresentation.base64EncodedString() }
    var pem: String { key.publicKey.pemRepresentation }

    init?() {
        #if os(iOS) && !targetEnvironment(simulator)
        let query: [String:Any] = [
            kSecClass as String:kSecClassGenericPassword,
            kSecAttrService as String:"Snappy.shutdown.v1",
            kSecAttrAccount as String:"phone"
        ]
        var result: CFTypeRef?
        var read = query
        read[kSecReturnData as String] = true
        switch SecItemCopyMatching(read as CFDictionary,&result) {
        case errSecSuccess:
            guard let data = result as? Data,
                  let stored = try? P256.Signing.PrivateKey(rawRepresentation:data) else { return nil }
            key = stored
        case errSecItemNotFound:
            let created = P256.Signing.PrivateKey()
            var add = query
            add[kSecValueData as String] = created.rawRepresentation
            add[kSecAttrAccessible as String] = kSecAttrAccessibleWhenUnlockedThisDeviceOnly
            guard SecItemAdd(add as CFDictionary,nil) == errSecSuccess else { return nil }
            key = created
        default: return nil
        }
        let url = URL.documentsDirectory.appendingPathComponent("snappy-shutdown.pub")
        try? pem.write(to:url, atomically:true, encoding:.utf8)
        #else
        // Ephemeral key for the loopback integration tests.
        key = P256.Signing.PrivateKey()
        #endif
    }

    func sign(_ challenge:String) -> String? {
        guard challenge.utf8.count == 64, challenge.allSatisfy({ $0.isHexDigit }) else { return nil }
        let data = Data("snappy-shutdown-v1/\(challenge)".utf8)
        return try? key.signature(for:data).derRepresentation.base64EncodedString()
    }
}
