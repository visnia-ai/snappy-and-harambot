#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export CLANG_MODULE_CACHE_PATH="$tmp/modules"
cat Snappy/Remote.swift > "$tmp/Remote.swift"
cat >> "$tmp/Remote.swift" <<'SWIFT'

extension Remote {
    func replayFrame(_ data: [String:Any], accept: Routine?, acceptedID: String? = nil) throws {
        if let accept {
            precondition(pending == "policy")
            pending = ""
            message = "policy: to policy:" + (acceptedID ?? accept.id)
        }
        update(try JSONDecoder().decode(Snapshot.self, from: JSONSerialization.data(withJSONObject: data)))
    }

    func replayHold(_ url: URL, pose: String? = "down", owned: Bool = true) throws {
        var data = try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as! [String: Any]
        data["neutral_pose"] = pose
        data["frames"] = (state?.frames ?? 10) + 1
        pending = ""
        foreground = true
        owns = owned
        uncertain = false
        selected = .rave
        update(try JSONDecoder().decode(Snapshot.self, from: JSONSerialization.data(withJSONObject: data)))
    }

    func replayPolicy(_ url: URL) throws {
        var data = try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as! [String: Any]
        data["neutral_pose"] = nil
        data["mode"] = "policy"
        data["policy"] = Routine.rave.playbackID
        data["frames"] = (state?.frames ?? 10) + 1
        pending = ""
        message = "policy: to policy:" + Routine.rave.id
        update(try JSONDecoder().decode(Snapshot.self, from: JSONSerialization.data(withJSONObject: data)))
    }

    func replayOffline() throws {
        state = nil
        owns = false
        pending = ""
    }
}
SWIFT
cat Snappy/FilmTake.swift > "$tmp/FilmTake.swift"
cat >> "$tmp/FilmTake.swift" <<'SWIFT'

extension FilmTake {
    func replayTime(_ time: Double) {
        clock?.cancel()
        advance(time)
    }
}
SWIFT
mkdir "$tmp/documents"
swiftc -target "$(uname -m)-apple-macosx14.0" Snappy/{Protocol,ShutdownKey,PowerTrace,DJLink,DJRemote,FilmPlan}.swift \
    "$tmp/Remote.swift" "$tmp/FilmTake.swift" Tests/FilmReplay.swift Tests/Performances.swift -o "$tmp/replay"
"$tmp/replay" "$tmp/documents" ../../../out/snappy-sustain/duet/incident15/hold.json
