import Foundation

struct PowerTrace: Encodable, Sendable {
    enum Loss: String, Encodable, Sendable {
        case telemetryTimeout, commandTimeout, receiveError, sendError, invalidMessage
    }

    struct Sample: Encodable, Sendable {
        let receivedAt: Date
        let uptimeS: Double
        let frame: Int
        let mode: String
        let policy: String?
        let bootID: String?
        let piUndervoltage: Bool?
        let railMedianV, railAgeS, servoMinimumV: Double?
        let limbs: [String:LimbVoltage]?
        let missing: [String]
        let torqueLimit: Int

        init(_ snapshot: Snapshot, uptime: Double) {
            let power = snapshot.power
            receivedAt = Date()
            uptimeS = uptime
            frame = snapshot.frames
            mode = snapshot.mode
            policy = snapshot.policy
            bootID = power?.boot_id
            piUndervoltage = power?.pi_undervolt_now
            railMedianV = power?.rail_v
            railAgeS = power?.rail_age_s
            servoMinimumV = snapshot.minimumServoVoltage
            limbs = power?.limb_voltage
            missing = snapshot.missing
            torqueLimit = snapshot.torque_limit
        }
    }

    let version = 1
    let observedAt: Date
    let reason: Loss
    let lastAdvancingFrameAgeS: Double
    let samples: [Sample]

    struct Archive: Sendable {
        struct Entry: Identifiable, Sendable {
            let url: URL
            let savedAt: Date
            var id: URL { url }
        }

        static let defaultURL = URL.applicationSupportDirectory.appending(path: "Snappy-power-interruption.json")
        private let limit = 8
        let legacyURL: URL

        private var folder: URL {
            legacyURL.deletingPathExtension().appendingPathExtension("history")
        }

        func entries() -> [Entry] {
            Array(allEntries().prefix(limit))
        }

        private func allEntries() -> [Entry] {
            let manager = FileManager.default
            let keys: Set<URLResourceKey> = [.contentModificationDateKey, .isRegularFileKey]
            let files = (try? manager.contentsOfDirectory(at: folder, includingPropertiesForKeys: Array(keys),
                                                          options: .skipsHiddenFiles)) ?? []
            return (files.filter { $0.lastPathComponent.hasPrefix("Snappy-power-") && $0.pathExtension == "json" }
                    + [legacyURL]).compactMap { url -> Entry? in
                guard let info = try? url.resourceValues(forKeys: keys),
                      info.isRegularFile == true, let savedAt = info.contentModificationDate else { return nil }
                return Entry(url: url, savedAt: savedAt)
            }.sorted {
                if $0.savedAt == $1.savedAt { return $0.url.lastPathComponent > $1.url.lastPathComponent }
                return $0.savedAt > $1.savedAt
            }
        }

        func save(_ trace: PowerTrace) throws -> [Entry] {
            let manager = FileManager.default
            try manager.createDirectory(at: folder, withIntermediateDirectories: true)
            let stamp = Int64(trace.observedAt.timeIntervalSince1970 * 1000)
            let file = folder.appending(path: "Snappy-power-\(stamp)-\(UUID().uuidString).json")
            let encoder = JSONEncoder()
            encoder.dateEncodingStrategy = .millisecondsSince1970
            try encoder.encode(trace).write(to: file, options: .atomic)
            for entry in allEntries().dropFirst(limit) {
                try? manager.removeItem(at: entry.url)
            }
            return entries()
        }
    }

    struct Buffer {
        private let capacity = 320
        private var samples: [Sample] = []
        private var start = 0
        private var firstFrameAt: Double?
        private var archived: Bool

        init(archived: Bool = false) { self.archived = archived }

        mutating func record(_ sample: Sample) {
            if firstFrameAt == nil { firstFrameAt = sample.uptimeS }
            if samples.count == capacity {
                samples[start] = sample
                start = (start + 1) % capacity
            } else {
                samples.append(sample)
            }
        }

        mutating func finish(_ loss: Loss?, now: Double, lastFrame: Double) -> PowerTrace? {
            defer {
                samples.removeAll(keepingCapacity: true)
                start = 0
                firstFrameAt = nil
            }
            guard let loss, let firstFrameAt, let last = samples.last else { return nil }
            let latest = start == 0 ? last : samples[start - 1]
            // Brief reconnects with stale telemetry should preserve the original interruption.
            guard !archived || lastFrame - firstFrameAt >= 5 else { return nil }
            archived = true
            let ordered = samples[start...] + samples[..<start]
            let recent = ordered.drop(while: { latest.uptimeS - $0.uptimeS > 30 })
            return PowerTrace(observedAt: Date(), reason: loss,
                              lastAdvancingFrameAgeS: max(0, now - lastFrame), samples: Array(recent))
        }
    }
}
