"""Fit current-aware output layers for the local Studio policies.

Run from mico-mujoco with a directory of saved, unmodified 50 Hz rollouts.
The archive is separate from PPO weights. Use a new output file, then run
the closed-loop stability, skating, Walk and Stand sweeps before promotion.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mico.current_policy import (ACTION_THRESHOLD_A, SKATE_ROLES, action_features, hidden,
                                 motor_amps, motor_features)
from mico.env import ACT_JOINTS, TASKS, robot_like
from mico.servo import BUS_BUDGET_A, ERROR_GAIN, HD1910_M6, MAX_PWM, MICO_KP, SUPPLY_VOLTAGE

# Fitted forecast set points in amperes. Leave greater headroom for contact
# transients in the Walk / Stand catches and on one skate. All trials use the
# same separate, strict 20 A criterion on the actual substep torques.
SETPOINTS = dict(walk=16.25, posture=18., getup=17., recovery=18., run=17.5, knuckle_walk=18.55,
                 pushup=18., somersault=17.8, reverse_somersault=17.8, dance=18., kick=18.,
                 chest_beat=18., rollerblade_normal=17., rollerblade_arc=17.2,
                 rollerblade_fast=17.6, rollerblade_brake=17.6)


def samples(folder):
    roles = json.loads((folder / "roles.json").read_text())
    if sorted(roles) != sorted((*TASKS, *SKATE_ROLES)):
        raise ValueError("Expected the complete Studio policy catalog")
    traces = []
    delays = [set() for _ in roles]
    for path in sorted((folder / "samples").glob("*.npz")):
        with np.load(path, allow_pickle=False) as trace:
            traces.append((trace["x"], trace["role"], trace["peak"]))
            for index in np.unique(trace["role"]):
                delays[index].add(int(trace["delay"]))
    if any(d != {8, 10, 12, 14, 16} for d in delays):
        raise ValueError("Missing skill or delay in training data")
    x, role, peak = (np.concatenate(group) for group in zip(*traces))
    if (x.shape != (len(role), 7, len(ACT_JOINTS)) or peak.shape != role.shape
            or not np.isfinite(x).all() or not np.isfinite(peak).all()):
        raise ValueError("Invalid motor traces")
    return roles, x, role.astype(np.int64), peak


def network(size, first, second):
    return nn.Sequential(nn.Linear(size, first), nn.SiLU(), nn.Linear(first, second), nn.SiLU())


def fit_motors(roles, x, ids, peak):
    """Fit joint motion up to transmission. Supervise both motion and electrical load."""
    torch.manual_seed(42183)
    previous, speed, older, old_speed, target, shift, velocity = torch.from_numpy(x).unbind(1)
    role = torch.from_numpy(ids)
    skate = torch.tensor([name in SKATE_ROLES for name in roles])[role, None]
    cfg = robot_like()
    gain = torch.where(skate, float(MICO_KP), cfg["servo_kp"]) * ERROR_GAIN * HD1910_M6["error_gain_ratio"]
    kd = torch.where(skate, 0., cfg["servo_kd"])
    duty = (gain * previous - kd * speed).clamp(-MAX_PWM, MAX_PWM)
    prior = (gain * older - kd * speed).clamp(-MAX_PWM, MAX_PWM)
    motion = (speed.abs() + old_speed.abs()).mean(1, keepdim=True) / 10.
    lag = (older * duty).sum(1, keepdim=True) / (.01 + duty.square().sum(1, keepdim=True))
    inputs = torch.stack((previous.clamp(-.5, .5) * 3, speed * .1, older.clamp(-.5, .5) * 3,
                          old_speed * .1, duty, prior, (lag.clamp(-.3, .3) * 6).expand_as(speed),
                          motion.expand_as(speed)), dim=-1)
    labels = torch.stack([shift * 10, velocity * .1], -1)
    net = network(8, 32, 24)
    head = nn.Parameter(torch.randn(len(roles), 24, 2) * .05)
    shared = nn.Linear(24, 2, bias=False)

    def estimate(i):
        z = inputs[i]
        forward, reverse = net(torch.cat([z, -z], dim=1)).chunk(2, dim=1)
        h = forward - reverse
        return shared(h) + torch.bmm(h, head[role[i]])

    def amps(t, out, i):
        v = out[:, :, 1] * 10
        pwm = ((t - out[:, :, 0] * .1) * gain[i] - kd[i] * v).clamp(-MAX_PWM, MAX_PWM)
        return torch.relu((SUPPLY_VOLTAGE * pwm - HD1910_M6["kt"] * v) * pwm / HD1910_M6["R"]).sum(1)

    weights = (.4 + torch.from_numpy(peak) * .15).clamp(max=4)
    opt = torch.optim.Adam([*net.parameters(), *shared.parameters(), head], lr=.006)
    train = torch.nonzero(torch.arange(len(x)) % 11 != 0).ravel()
    for epoch in range(34):
        if epoch in (18, 27, 32):
            opt.param_groups[0]["lr"] *= .35
        for i in train[torch.randperm(len(train))].split(768):
            z = estimate(i)
            t = target[i]
            alternate = t + (torch.rand(len(i), len(ACT_JOINTS)) - .5) * .32
            motion_loss = (z - labels[i]).square().mean((1, 2))
            error = amps(t, z, i) - amps(t, labels[i], i)
            other = amps(alternate, z, i) - amps(alternate, labels[i], i)
            loss = ((motion_loss + .006 * (error.square() + .35 * other.square())) * weights[i]).mean()
            loss = loss + .0005 * head.square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return dict(**{k: v.detach().numpy() for k, v in net.state_dict().items()},
                head=(head + shared.weight.T).detach().numpy())


def teacher(target, shift, velocity, gain, kd, change):
    """Find the smallest correction using the *observed* state at transmission."""
    def draw(t):
        pwm = ((t - shift) * gain - kd * velocity).clip(-MAX_PWM, MAX_PWM)
        return motor_amps(pwm, velocity, SUPPLY_VOLTAGE).sum(1)

    goal = BUS_BUDGET_A - 1.7
    lo, hi = np.zeros(len(target)), np.ones(len(target))
    for _ in range(12):
        mid = (lo + hi) * .5
        command = target - np.clip(change, -.3 * mid[:, None], .3 * mid[:, None])
        high = draw(command) > goal
        lo, hi = np.where(high, mid, lo), np.where(high, hi, mid)
    actual = draw(target)
    return actual, np.where(actual <= goal, 0., .3 * hi)


def action_labels(roles, x, ids, peak, motors):
    """Augment recorded steps with overloads, including on normally quiet skills."""
    rng = np.random.default_rng(945)
    selected = np.r_[np.flatnonzero(peak > 5), rng.choice(len(x), 34000),
                     rng.choice(np.flatnonzero(peak > 10), 30000, replace=True)]
    role = ids[selected]
    previous, speed, older, old_speed, target, shift, velocity = x[selected].astype(float).transpose(1, 0, 2)
    skate = np.isin(np.array(roles)[role, None], SKATE_ROLES)
    cfg = robot_like()
    gain = np.where(skate, float(MICO_KP), cfg["servo_kp"]) * ERROR_GAIN * HD1910_M6["error_gain_ratio"]
    kd = np.where(skate, 0., cfg["servo_kd"])
    history = previous, speed, older, old_speed
    inputs = motor_features(*history, gain, kd)
    z = (hidden(inputs, motors) - hidden(-inputs, motors)) @ motors["head"][role]
    predicted, rates = z[:, :, 0] * .1, z[:, :, 1] * 10

    u = rng.uniform(size=(len(role), 1))
    noise = (target - previous) * rng.uniform(-.25, .25, size=u.shape)
    noise += rng.normal(size=target.shape) * np.where(u < .5, .025, .165)
    target[-64000:] += noise[-64000:]
    features = action_features(*history, target, predicted, rates, gain, kd, SUPPLY_VOLTAGE)
    center = predicted + rates * (kd / gain)
    change = target - np.clip(center, np.minimum(previous, target), np.maximum(previous, target))
    pwm = ((target - center) * gain).clip(-MAX_PWM, MAX_PWM)
    estimate = motor_amps(pwm, rates, SUPPLY_VOLTAGE).sum(1)
    actual, correction = teacher(target, shift, velocity, gain, kd, change)
    keep = (estimate > ACTION_THRESHOLD_A) | (actual > ACTION_THRESHOLD_A)
    labels = np.stack((actual - estimate, correction * 100), axis=1)
    return features[keep], labels[keep], actual[keep], role[keep], selected[keep]


def fit_actions(roles, x, ids, peak, motors):
    """Learn task-specific action corrections and the residual error in total draw."""
    torch.manual_seed(225119)
    features, labels, actual, role, selected = action_labels(roles, x, ids, peak, motors)
    inputs, role = torch.tensor(features), torch.tensor(role)
    actions = torch.tensor(labels, dtype=torch.float32)
    weights = torch.tensor(.2 + np.clip((actual - 12) / 4., 0, 1.3), dtype=torch.float32)
    net = network(inputs.shape[1], 80, 48)
    head = nn.Parameter(torch.randn(len(roles), 48, 2) * .01)
    shared = nn.Linear(48, 2)
    opt = torch.optim.AdamW([*net.parameters(), *shared.parameters(), head], lr=.003)
    train = torch.from_numpy(np.flatnonzero(selected % 9 != 0))
    counts = torch.bincount(role[train], minlength=len(roles))
    if not counts.all():
        raise ValueError("Every policy needs high-load training examples")
    print("Action samples per role", dict(zip(roles, counts.tolist())), flush=True)
    for _ in range(10):
        for i in train[torch.randperm(len(train))].split(512):
            z = net(inputs[i])
            output = shared(z) + torch.bmm(z[:, None, :], head[role[i]]).squeeze(1)
            diff = output - actions[i]
            motion = nn.functional.smooth_l1_loss(diff[:, 1], torch.zeros_like(diff[:, 1]), reduction="none")
            loss = (weights[i] * (diff[:, 0].square() + .04 * motion)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return dict(**{"act_" + k: v.detach().numpy() for k, v in net.state_dict().items()},
                act_head=(head + shared.weight.T).detach().numpy(), act_bias=shared.bias.detach().numpy())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    data = samples(args.folder)
    roles = data[0]
    print("Motor samples", len(data[1]), flush=True)
    motors = fit_motors(*data)
    actions = fit_actions(*data, motors)
    with args.output.open("xb") as out:
        np.savez(out, joints=np.array(ACT_JOINTS), roles=np.array(roles),
                 limits=np.array([SETPOINTS[r] for r in roles]), **motors, **actions)


if __name__ == "__main__":
    main()
