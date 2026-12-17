"""Fit the two Walk recovery heads from a saved MuJoCo campaign.

The base Walk actor, its normalizer and the actuator model are frozen. Training
data contains four-frame sensor histories, injected impulse labels, and the
outcome of trying candidate recovery motions from the same walking state.
The output is a new archive. Activating a candidate is a separate step.
"""
import argparse
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mico.env import ACT_JOINTS


def load_samples(files, keys):
    rows = []
    for path in files:
        with np.load(path, allow_pickle=False) as data:
            rows.append(tuple(data[k] for k in keys))
    if not rows:
        raise ValueError(f"No training samples for {keys}")
    return tuple(np.concatenate(group) for group in zip(*rows))


def network(inputs, hidden, outputs):
    first, second = hidden
    return nn.Sequential(nn.Linear(inputs, first), nn.SiLU(), nn.Linear(first, second),
                         nn.SiLU(), nn.Linear(second, outputs))


def save_parameters(model, mean, std):
    return dict(mean=mean, std=std, **{k: v.detach().numpy().copy() for k, v in model.state_dict().items()})


def features(history):
    sensors = history[:, :, :-5]
    return np.concatenate([sensors[:, 1], np.diff(sensors, axis=1).reshape(len(history), -1),
                           history[:, -1, -5:]], axis=1)


def fit_detector(folder):
    torch.manual_seed(110)
    files = sorted(folder.glob("sense*.npz")) + sorted(folder.glob("steer*.npz"))
    history, impulse, labels = load_samples(files, ("x", "y", "r"))
    # Split by start, keeping all pushes from a single trajectory together.
    train = labels[:, 0] % 6 != 4
    z = features(history)
    mean, std = z[train].mean(axis=0), z[train].std(axis=0).clip(.0005)
    x = torch.from_numpy(((z - mean) / std).clip(-5, 5))
    y = torch.from_numpy(impulse)
    y[labels[:, 6] == 1] = 0.  # wait for two samples to distinguish a shove from a foot strike
    model = network(x.shape[1], (128, 64), 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01)
    for strength, epochs in ((.4, 20), (.95, 15), (1.5, 65)):
        ids = torch.from_numpy(np.flatnonzero(train & (labels[:, 5] <= strength)))
        for _ in range(epochs):
            for batch in ids[torch.randperm(len(ids))].split(512):
                error = model(x[batch]) - y[batch]
                loss = (error.abs() + .65 * error.square()).mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        with torch.no_grad():
            held = ~train & (labels[:, 5] <= strength)
            mae = (model(x[held]) - y[held]).abs().mean().item()
            print(f"Pushes through {strength} m/s, held-out mean absolute error {mae:.4f}", flush=True)
    return save_parameters(model, mean, std)


def policy_inputs(history, detector, include_strength):
    # Use the detector's estimate at inference time, never the injected direction.
    z = ((features(history) - detector["mean"]) / detector["std"]).clip(-5, 5)
    for layer in ("0", "2", "4"):
        z = z @ detector[layer + ".weight"].T + detector[layer + ".bias"]
        if layer != "4":
            z = z / (1 + np.exp(-z))
    direction = np.arctan2(z[:, 1], z[:, 0])
    start = history[:, 1]
    phase = np.arctan2(start[:, -2], start[:, -1])
    harmonics = [fn(angle * k) for angle, freqs in ((direction, (1, 2, 4, 8)), (phase, (1, 2)))
                 for k in freqs for fn in (np.cos, np.sin)]
    inputs = [*harmonics, start[:, :5], start[:, -5:-2]]
    if include_strength:
        inputs.append(np.linalg.norm(z, axis=1))
    return np.column_stack(inputs).astype(np.float32)


def mirror_index(keys):
    def swap(name):
        if name.startswith("s"):
            return "s" + str(-int(name[1:]))
        group, side, index = name.split("/")
        return f"{group}/{-int(side)}/{index}"

    lookup = {name: i for i, name in enumerate(keys)}
    return [lookup.get(swap(name), i) for i, name in enumerate(keys)]


def fit_selector(folder, keys, detector, *, intermediate=False):
    torch.manual_seed(43023)
    prefix = "midact" if intermediate else "newact"
    files = sorted(folder.glob(prefix + "*.npz"), key=lambda f: int(f.stem[len(prefix):]))
    if len(files) < 3:
        raise ValueError("Need at least one training start and two validation starts")
    history, value = load_samples(files, ("x", "v"))
    with np.load(files[-1]) as last, np.load(files[-2]) as previous:
        n = len(history) - len(last["x"]) - len(previous["x"])
    z = policy_inputs(history, detector, intermediate)
    mirrored = z[:n].copy()
    # Direction sines, half-stride shift, roll/yaw rate, lateral gravity and steering.
    mirrored[:, [1, 3, 5, 7, 8, 9, 13, 14, 15, 18, 19]] *= -1
    z = np.concatenate((mirrored, z))
    value = np.concatenate((value[:n, mirror_index(keys)], value))
    n *= 2
    mean, std = z[:n].mean(axis=0), z[:n].std(axis=0).clip(.05)
    x = torch.from_numpy(((z - mean) / std).clip(-4, 4))
    y = torch.from_numpy((value > .25) * .35 + value * .70).float().clip(0, 1)
    model = network(x.shape[1], (96, 96), len(keys))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.004, weight_decay=.025)
    best, params = -np.inf, None
    for epoch in range(90):
        for batch in torch.randperm(n).split(256):
            loss = nn.functional.binary_cross_entropy_with_logits(model(x[batch]), y[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if (epoch + 1) % 10 == 0:
            with torch.no_grad():
                chosen = model(x).argmax(dim=1).numpy()
            held = value[np.arange(len(value)), chosen][n:]
            score = (held > .25).mean() + .20 * held.mean()
            if score > best:
                best = score
                params = save_parameters(model, mean, std)
                print(f"{prefix} epoch {epoch + 1}, validation score {score:.4f}", flush=True)
    return params


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file")
    torch.set_num_threads(3)
    with np.load(args.campaign / "catalog2.npz", allow_pickle=False) as bank:
        data = dict(joints=np.array(ACT_JOINTS), targets=bank["targets"].astype(np.float32),
                    ticks=bank["times"].astype(np.int32))
        detector = fit_detector(args.campaign)
        selector = fit_selector(args.campaign, bank["idx"], detector)
        intermediate = fit_selector(args.campaign, bank["idx"], detector, intermediate=True)
    for name, weights in (("sense", detector), ("policy", selector), ("intermediate", intermediate)):
        data.update({name + "_" + k: v for k, v in weights.items()})
    with args.output.open("xb") as out:
        np.savez_compressed(out, **data)


if __name__ == "__main__":
    main()
