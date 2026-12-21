import Foundation
import OSLog

@MainActor
enum FilmDiagnostics {
    static let url = URL.documentsDirectory.appendingPathComponent("Snappy-Film.log")
    private static let logger = Logger(subsystem: "com.visnia.Snappy", category: "Film")
    private static let formatter: ISO8601DateFormatter = {
        let formatter = ISO8601DateFormatter()
        formatter.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        return formatter
    }()
    private static let limit: UInt64 = 128 * 1024

    /// Call with app-defined state labels. Keep transport payloads and pairing fields out of this log.
    static func record(_ event: String) {
        logger.info("\(event, privacy: .public)")
        let data = Data("\(formatter.string(from: Date())) \(event)\n".utf8)
        do {
            if !FileManager.default.fileExists(atPath: url.path) { try data.write(to: url, options: .atomic); return }
            let file = try FileHandle(forWritingTo: url)
            defer { try? file.close() }
            if try file.seekToEnd() < limit {
                try file.write(contentsOf: data)
            } else {
                let previous = try Data(contentsOf: url)
                let suffix = previous.suffix(Int(limit / 2))
                let start = suffix.firstIndex(of: 10).map { suffix.index(after: $0) } ?? suffix.startIndex
                try (Data(suffix[start...]) + data).write(to: url, options: .atomic)
            }
        } catch { logger.error("Couldn’t write Film diagnostic log") }
    }
}
