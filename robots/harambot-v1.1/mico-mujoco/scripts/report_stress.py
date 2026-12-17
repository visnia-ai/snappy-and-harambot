"""Summarise stress campaigns written by scripts/eval_stress.py.

python scripts/report_stress.py runs/a.jsonl                     one campaign, per family and level
python scripts/report_stress.py runs/before.jsonl runs/after.jsonl --labels before after
                                                                 the trials every file ran, side by side
python scripts/report_stress.py runs/a.jsonl --factors           outcome rates by third of each drawn factor
python scripts/report_stress.py runs/a.jsonl --json out.json     the numbers as JSON

Balance, recovery, skills, tracking, jitter and the supply are separate columns: none hides another.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mico.stress import FAMILIES, LEVELS

GENTLE = ("light", "medium")


def load(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    return {(r["family"], r["seed"], r["level"]): r for r in rows}


def rate(hits, total):
    return None if not total else hits / total


def measures(rows):
    """Every score of a group of trials: (value, count it is over). Rates are fractions, 1 is best unless named."""
    n = len(rows)
    minutes = sum(r["seconds"] for r in rows) / 60.
    out = {"trials": (n, n), "passed": (rate(sum(r["passed"] for r in rows), n), n)}
    out["no fall"] = (rate(sum(not r["falls"] for r in rows), n), n)
    out["falls per minute"] = (sum(len(r["falls"]) for r in rows) / minutes if minutes else None, n)
    out["quiet stand at the end"] = (rate(sum(r["quiet"] for r in rows), n), n)
    pushes = [p for r in rows for p in r["pushes"]]
    for name, kinds in (("light and medium", GENTLE), ("intermediate", ("intermediate",)), ("big", ("big",))):
        chosen = [p for p in pushes if p["kind"] in kinds]
        out[f"{name} pushes recovered"] = (rate(sum(p["recovered"] for p in chosen), len(chosen)), len(chosen))
    bursts = [b for r in rows for b in r.get("bursts", ()) if b["standing"]]  # a series that met a standing robot
    if bursts:
        out["push series recovered"] = (rate(sum(b["recovered"] for b in bursts), len(bursts)), len(bursts))
        quick = [b for b in bursts if b["gap_s"] < .4]
        out["  pushes under 0.4 s apart"] = (rate(sum(b["recovered"] for b in quick), len(quick)), len(quick))
        out["  series answered with steps"] = (rate(sum(b["stepped"] for b in bursts), len(bursts)), len(bursts))
    skills = [s for r in rows for s in r["skills"]]
    out["skills completed"] = (rate(sum(s["completed"] for s in skills), len(skills)), len(skills))
    for name in sorted({s["name"] for s in skills}):
        chosen = [s for s in skills if s["name"] == name]
        out[f"  {name}"] = (rate(sum(s["completed"] for s in chosen), len(chosen)), len(chosen))
    if any(r.get("declined") for r in rows):
        # A request the controller refused on a low battery stays in the counts above as not completed.
        out["skills declined on a low battery"] = (rate(sum(s.get("declined", False) for s in skills), len(skills)),
                                                   len(skills))
        out["trials with a low-battery refusal"] = (rate(sum(bool(r.get("declined")) for r in rows), n), n)
        accepted = [s for s in skills if not s.get("declined", False)]
        out["accepted skills completed"] = (rate(sum(s["completed"] for s in accepted), len(accepted)), len(accepted))
    runs = [s["speed_ratio"] for s in skills if s["name"] == "run" and s["completed"] and "speed_ratio" in s]
    if runs:
        out["run speed, share of the command"] = (float(np.mean(runs)), len(runs))
    segments = [s for r in rows for s in r["tracking"]]
    if segments:
        error = np.array([[s["forward"] - s["command"][0], s["yaw"] - s["command"][2]] for s in segments])
        out["forward speed error (m/s, mean abs)"] = (float(np.abs(error[:, 0]).mean()), len(segments))
        out["turn rate error (rad/s, mean abs)"] = (float(np.abs(error[:, 1]).mean()), len(segments))
    for key, label in (("motion", "joint"), ("command", "command")):
        out[f"no {label} jitter"] = (rate(sum(not r[key]["failed"] for r in rows), n), n)
        out[f"{label} jitter s per minute"] = (sum(r[key]["seconds"] for r in rows) / minutes if minutes else None, n)
    peaks = np.array([r["supply"]["peak_a"] for r in rows]) if rows else np.zeros(1)
    out["under 20 A"] = (rate(sum(r["supply"]["current_ok"] for r in rows), n), n)
    out["peak A (median)"] = (float(np.median(peaks)), n)
    out["peak A (max)"] = (float(peaks.max()), n)
    sagging = [r for r in rows if "min_v" in r["supply"]]
    if sagging:
        out["no low-voltage stop"] = (rate(sum(r["supply"]["voltage_stop_s"] is None for r in sagging), len(sagging)),
                                      len(sagging))
        out["no BMS trip"] = (rate(sum(r["supply"].get("bms_trip_s") is None for r in sagging), len(sagging)),
                              len(sagging))
        bench = [r for r in sagging if r["supply"].get("source") == "bench"]
        if bench:
            out["bench: s per minute at its 10 A limit"] = (
                sum(r["supply"]["current_limited_s"] for r in bench) / (sum(r["seconds"] for r in bench) / 60.),
                len(bench))
        out["lowest rail V (median)"] = (float(np.median([r["supply"]["min_v"] for r in sagging])), len(sagging))
    out["settled before the script"] = (rate(sum(r["ready"] for r in rows), n), n)
    out["stayed on the field"] = (rate(sum(not r["left_field"] for r in rows), n), n)
    return out


def jitter_states(rows, key):
    total = defaultdict(float)
    for r in rows:
        for state, seconds in r[key].get("by_state_s", {}).items():
            total[state] += seconds
    return dict(sorted(total.items(), key=lambda kv: -kv[1]))


def fmt(value):
    if value is None or value[0] is None:
        return "-"
    v, count = value
    return f"{v:.2f}/{count}" if isinstance(v, float) else str(v)


def table(title, columns):
    """columns: {heading: measures}. Rows that are empty everywhere are left out."""
    keys = []
    for m in columns.values():
        keys += [k for k in m if k not in keys and m[k][0] is not None]
    width = max(len(k) for k in keys) + 1
    print(f"\n{title}")
    print(" " * width + "".join(f"{h:>13s}" for h in columns))
    for k in keys:
        print(f"{k:<{width}s}" + "".join(f"{fmt(m.get(k)):>13s}" for m in columns.values()))


def factors(rows):
    """Outcome rates by third of each numeric factor. Looks for what breaks the robot; not a causal fit."""
    names = sorted({k for r in rows for k, v in r["factors"].items() if isinstance(v, (int, float))})
    outcomes = {"fall": lambda r: bool(r["falls"]),
                "supply stop": lambda r: (r["supply"].get("voltage_stop_s") is not None
                                          or r["supply"].get("bms_trip_s") is not None),
                "joint jitter": lambda r: r["motion"]["failed"], "not passed": lambda r: not r["passed"]}
    print(f"\n{'factor':<20s}{'outcome':<18s}{'low third':>12s}{'middle':>12s}{'high third':>12s}{'range':>24s}")
    for name in names:
        have = [r for r in rows if name in r["factors"]]
        if len(have) < 30:
            continue
        x = np.array([r["factors"][name] for r in have], float)
        lo, hi = np.quantile(x, [1 / 3, 2 / 3])
        if lo == hi:
            continue
        groups = [x <= lo, (x > lo) & (x <= hi), x > hi]
        for label, test in outcomes.items():
            y = np.array([test(r) for r in have])
            rates = [y[g].mean() if g.any() else float("nan") for g in groups]
            if max(rates) - min(rates) >= .08:
                print(f"{name:<20s}{label:<18s}" + "".join(f"{v:>12.2f}" for v in rates)
                      + f"{f'{x.min():.3g} .. {x.max():.3g}':>24s}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--labels", nargs="+", help="a short column name per file")
    parser.add_argument("--families", nargs="+", choices=FAMILIES, default=FAMILIES)
    parser.add_argument("--factors", action="store_true")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    labels = args.labels or ([""] if len(args.files) == 1 else [f.stem[-6:] for f in args.files])
    if len(labels) != len(args.files):
        parser.error("One label per file")
    data = [load(f) for f in args.files]
    keys = set(data[0])
    for d in data[1:]:
        keys &= set(d)
    if len(data) > 1:
        print(f"{len(keys)} trials in every file ({', '.join(str(len(d)) for d in data)} in each)")
    print("Each cell: value/number of trials, pushes, skills or segments it is over.")
    record = {}
    for family in args.families:
        columns, notes = {}, []
        for level in LEVELS:
            chosen = sorted(k for k in keys if k[0] == family and k[2] == level)
            if not chosen:
                continue
            for label, d in zip(labels, data):
                rows = [d[k] for k in chosen]
                heading = f"{level[:6]} {label}".strip()
                columns[heading] = measures(rows)
                for key in ("motion", "command"):
                    states = jitter_states(rows, key)
                    if states:
                        notes.append(f"  {heading}: {key} jitter s by state: "
                                     + ", ".join(f"{name} {v:.1f}" for name, v in list(states.items())[:5]))
            if args.factors and level != "fitted":
                notes.append((level, [data[0][k] for k in chosen]))
        if not columns:
            continue
        table(family, columns)
        for note in notes:
            if isinstance(note, str):
                print(note)
            else:
                print(f"  {note[0]}: outcome rates by third of each factor (first file)")
                factors(note[1])
        record[family] = {h: {k: v[0] for k, v in m.items()} for h, m in columns.items()}
    if args.json:
        args.json.write_text(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()
