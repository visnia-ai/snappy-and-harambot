"""Write runtime/robot.json from the gym's model of Snappy (run on the Mac after a build; the Pi has no MJCF):
the joints in the policies' order, their limits, the standing pose (home) and the model's hash.

    .venv/bin/python robots/crab-hd1910-hang/runtime/make_robot_json.py
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "gym"))

if __name__ == "__main__":
    from robogym.robot import load_robot
    r = load_robot("crab-hd1910-hang", n_variants=1)
    out = dict(robot=r.name, model_hash=r.model_hash, joints=list(r.joints),
               limits=[[round(float(a), 4), round(float(b), 4)] for a, b in r.limits],
               home=[round(float(v), 5) for v in r.home], control_hz=round(1 / r.dt))
    (HERE / "robot.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"robot.json: {len(out['joints'])} joints, model {out['model_hash']}")
