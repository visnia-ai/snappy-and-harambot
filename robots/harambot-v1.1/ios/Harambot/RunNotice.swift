import Foundation

/// Tells the paired Mac's AI bridge that torque just came on, so it clears the last run's temporary notes at once.
/// Best effort, closed after the bridge's reply or 5 s: each AI call carries the run as well, and the bridge clears
/// them then if this notice never arrived (the Mac asleep, Studio closed).
@MainActor
enum RunNotice {
    private static var link: RobotLink?

    static func send(_ run: String, to mac: Pairing) {
        link?.close()
        var current: RobotLink?
        current = RobotLink(mac, channel: "ai", extra: ["run": run, "notice": true]) { _ in
            finish(current)
        } failed: { _ in
            finish(current)
        }
        link = current
        Task { [current] in
            try? await Task.sleep(for: .seconds(5))
            finish(current)
        }
    }

    private static func finish(_ done: RobotLink?) {
        guard let done, done === link else { return }
        done.close()
        link = nil
    }
}
