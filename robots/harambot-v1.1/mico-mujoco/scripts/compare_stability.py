"""Compare two JSONL outputs of eval_stability.py without rewarding short or failed motions."""
import argparse
import json
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mico.stability import within_budget


def index(rows):
    results = {}
    for row in rows:
        key = tuple(row[k] for k in ("task", "terrain", "delay_ms", "seed", "push", "duration"))
        if row["task"] == "run":
            key += (row.get("run_speed", .55),)
        if key in results:
            raise ValueError(f"Duplicate trial {key}")
        results[key] = row
    if not results:
        raise ValueError("Empty trial set")
    return results


def compare(baseline, candidate):
    old, new = index(baseline), index(candidate)
    if old.keys() != new.keys():
        raise ValueError("Expected identical tasks, seeds, terrain, delays, disturbances and durations")
    summary = {}
    for task in sorted({k[0] for k in old}):
        keys = [k for k in old if k[0] == task]
        common = [k for k in keys if all(data[k]["completed"] and not data[k]["fall"]
                                        for data in (old, new))]
        def metrics(data):
            rows = [data[k] for k in keys]
            # Electrical failures still count when the robot fell or stopped early.
            result = dict(trials=len(rows), falls=sum(bool(r["fall"]) for r in rows),
                          worst_attempt_a=max(r["demand"]["peak_a"] for r in rows),
                          over_budget=sum(not within_budget(r["demand"]["peak_a"], r.get("posture_amps"))
                                          for r in rows),
                          collisions=sum(r.get("collision_s") is not None for r in rows),
                          completed=sum(r["completed"] for r in rows),
                          settled=sum(r["completed"] and r["quiet"] for r in rows),
                          passed=sum(r["passed"] for r in rows),
                          joint_jitter=sum(r["motion"]["failed"] for r in rows),
                          command_jitter=sum(r["command"]["failed"] for r in rows))
            if common:
                result.update({k: median(data[i]["demand"][k] for i in common)
                               for k in ("energy_j", "peak_a", "peak_20ms_a")})
                result["worst_peak_a"] = max(data[i]["demand"]["peak_a"] for i in common)
                result["joint_deg"] = median(data[i]["motion"]["peak_deg"] for i in common)
                result["command_deg"] = median(data[i]["command"]["peak_deg"] for i in common)
                if all(data[i].get("stop_m") is not None for i in common):
                    result["stop_m"] = median(data[i]["stop_m"] for i in common)
            return result
        a, b = metrics(old), metrics(new)
        regressions = [k for k in ("falls", "collisions", "joint_jitter", "command_jitter", "over_budget")
                       if b[k] > a[k]]
        regressions.extend(k for k in ("completed", "settled", "passed") if b[k] < a[k])
        if common:
            regressions.extend(k for k in ("energy_j", "peak_a", "peak_20ms_a", "joint_deg", "command_deg")
                               if b[k] > a[k])
            if "stop_m" in a and "stop_m" in b and b["stop_m"] > a["stop_m"]:
                regressions.append("stop_m")
        else:
            regressions.append("no paired completions")
        new_falls = [k[1:] for k in keys if new[k]["fall"] and not old[k]["fall"]]
        lost = [k[1:] for k in keys if old[k]["completed"] and not new[k]["completed"]]
        summary[task] = dict(original=a, candidate=b, matched_completions=len(common),
                             regressions=regressions, new_falls=new_falls, lost_completions=lost)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline", type=Path)
    p.add_argument("candidate", type=Path)
    args = p.parse_args()
    print(json.dumps(compare(*(map(json.loads, path.read_text().splitlines())
                               for path in (args.baseline, args.candidate))), indent=2))
