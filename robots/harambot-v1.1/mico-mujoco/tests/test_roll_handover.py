"""After the backward roll the skill controller hands a landed robot to standing, not to the getup policy.

2026-11-20: the roll policy keeps twitching past its reference (base 0.13-0.25 m/s), the controller waited for a still
robot, timed out and gave the standing robot to the getup policy, which pulled it down."""
import json
from pathlib import Path

import pytest


def test_backward_roll_ends_standing():
    from mico.skills import SkillController, load_policy, make_sim
    runs = Path(__file__).resolve().parents[1] / "runs"
    try:
        defaults = json.loads((runs / "default_policies.json").read_text())
        policies = {k: load_policy(runs / defaults[k]) for k in ("walk", "getup", "reverse_somersault")}
    except (FileNotFoundError, KeyError, ValueError) as e:
        pytest.skip(f"no policies here: {e}")
    env = make_sim(seed=0, randomize=True)
    sc = SkillController(env, policies, randomize=True)
    for _ in range(100):
        sc.step()
    sc.reverse_somersault()
    assert sc.state == "reverse_somersault"
    t0, ups = sc.time, []
    while sc.time < t0 + env.ref_duration + 3.0:
        ups.append(sc.step()["up"])
    states = [s for t, s in sc.log if t >= t0]
    assert "getup" not in states, sc.log
    assert sc.state == "stand" and min(ups[-100:]) > 0.95
