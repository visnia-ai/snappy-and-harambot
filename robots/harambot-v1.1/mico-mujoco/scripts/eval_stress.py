"""Stress campaign for the Studio controller (mico/stress.py): random scripts, floors and robots, no resets.

python scripts/eval_stress.py --split dev --output runs/stress-dev.jsonl
python scripts/eval_stress.py --split heldout --levels stress --families shove run --trials 200 --output runs/x.jsonl

--split dev and dev2 are for changing controllers. A held-out split judges them: tune nothing on it. "heldout"
was read on 2026-12-13 and is development data since; "heldout2" judges later changes. The robots of dev2 and
heldout2 also have a lead to each servo (mico/stress.py: LEAD_SPLITS).
Levels: fitted (the fitted model), mild, stress (mico/plant.py). The same seed gives the same script and floor
at every level. Summarise with scripts/report_stress.py.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mico.stress import FAMILIES, LEVELS, SPLITS, seed_of, trial


def evaluate(job):
    return trial(*job)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, default=ROOT / "runs/studio_policies.json")
    parser.add_argument("--split", choices=tuple(SPLITS), required=True)
    parser.add_argument("--families", nargs="+", choices=FAMILIES, default=FAMILIES)
    parser.add_argument("--levels", nargs="+", choices=LEVELS, default=LEVELS)
    parser.add_argument("--trials", type=int, default=60, help="per family and level")
    parser.add_argument("--first", type=int, default=0, help="index of the first trial in the split")
    parser.add_argument("--workers", type=int, default=8, help="more than 8 was slower when measured")
    parser.add_argument("--voltage", type=float, help="open-circuit supply voltage for every trial "
                        "(at level fitted: a stiff rail at this voltage)")
    parser.add_argument("--set", nargs="+", default=[], metavar="NAME=VALUE", dest="options",
                        help="TaskConfig overrides, to compare controller settings (values read as JSON)")
    parser.add_argument("--tuned", action="store_true", help="start from mico.env.stress_tuned(); --set overrides it")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true", help="add the trials missing from --output (same options)")
    args = parser.parse_args()
    if args.trials < 1 or args.first < 0 or args.first + args.trials > 10_000 or args.workers < 1:
        parser.error("Use 1 to 10,000 trials per family within the split, and at least one worker")
    paths = {k: str((args.manifest.parent / v).resolve()) for k, v in json.loads(args.manifest.read_text()).items()}
    chosen = {}
    if args.tuned:
        from mico.env import stress_tuned
        chosen = stress_tuned()
    chosen.update((name, json.loads(value)) for name, _, value in (o.partition("=") for o in args.options))
    options = tuple(chosen.items())
    jobs = [(paths, family, seed_of(args.split, family, args.first + i), level, args.voltage, options)
            for family in args.families for level in args.levels for i in range(args.trials)]
    args.output.parent.mkdir(exist_ok=True, parents=True)
    done = set()
    if args.resume and args.output.exists():
        done = {(row["family"], row["level"], row["seed"]) for row in map(json.loads, args.output.open())}
    key = lambda job: (job[1], job[3], job[2])  # noqa: E731
    pending, crashes = [job for job in jobs if key(job) not in done], 0
    with args.output.open("a" if args.resume else "x") as out:
        while pending:
            # MuJoCo's model compiler has crashed a worker (a segfault in its mesh cache, 2026-12-13, once in about
            # 2,500 trials). The pool is then lost: start another with the trials not yet written.
            written = 0
            try:
                with ProcessPoolExecutor(args.workers) as pool:
                    for row in pool.map(evaluate, pending, chunksize=2):
                        print(json.dumps(row, allow_nan=False), file=out, flush=True)
                        print(row["family"], row["level"], row["seed"], row["floor"],
                              "pass" if row["passed"] else "FAIL", len(row["falls"]), row["supply"]["peak_a"], flush=True)
                        written += 1
            except BrokenProcessPool:
                crashes = 0 if written else crashes + 1
                if crashes == 3:
                    raise
                print("a worker crashed: restarting with", len(pending) - written, "trials left", flush=True)
            pending = pending[written:]


if __name__ == "__main__":
    main()
