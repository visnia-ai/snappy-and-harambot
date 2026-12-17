"""Re-stamp crab-hd1910-hang's reference motions for a rebuilt model whose joints did not change (2026-10-22: the print
change made the hip bosses and the yokes' bosses rings of their own; bodies, joints and their order are the same, the
masses within ~1%). A reference is qpos at the control rate, stamped with the hash of the model it was recorded on;
robogym refuses one whose stamp differs from the model. Here each reference of the live manifest is checked against
the frozen bundle's model it was recorded on (gym/bundles/crab-hd1910-hang): the same joints in the same order, the
same qpos layout, the same control step. Only then is it stamped with the live model's hash, the old one kept as
recorded_on. A changed joint layout stops it: such a reference must be made again (its manifest's make).

A reference recorded on an earlier live model (EARLIER) counts as recorded on the bundle's layout: each was checked
against the bundle as above while it was the live model. 2026-10-22, the hip yaw bearings (the legs 4.85 mm lower, the
J1 origins 0.9 mm out, the standing arm re-solved by up to 0.05 rad, 1164 g): re-stamped, not remade, so the
references keep the old body height and arm pose (each starts 4.85 mm low and within 0.05 rad of the new standing
arm); their policies were trained on the bundle's model in any case.

    .venv/bin/python robots/crab-hd1910-hang/analysis/restamp_references.py [--bundle]
        (--bundle: the bundle's copies of references made on the live model, stamped for the bundle's model)
"""
import sys
import tomllib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[1]
EARLIER = {"60aa16b9adc779fd": "the live model after the 2026-10-22 print change (the rings), checked against the bundle"}


def to_bundle():
    """The other way: a reference made on the live model (its bundle copy stamped with the live hash) stamped for the
    frozen bundle's model, after the same check of the joints and the layout."""
    sys.path.insert(0, str(REPO / "gym"))
    from robogym.robot import load_robot
    live = load_robot(str(REPO / "gym" / "robots" / "crab-hd1910-hang.toml"), n_variants=1)
    bm = REPO / "gym" / "bundles" / "crab-hd1910-hang" / "crab-hd1910-hang.toml"
    frozen = load_robot(str(bm), n_variants=1)
    if not (live.joints == frozen.joints and live.model.nq == frozen.model.nq and list(live.qpos_adr) == list(frozen.qpos_adr)):
        raise SystemExit("the live model's joints or layout differ from the bundle's")
    for name, spec in tomllib.loads(bm.read_text()).get("references", {}).items():
        path = (bm.parent / spec["file"]).resolve()
        if not path.exists():
            continue
        with np.load(path) as z:
            fields = {k: z[k] for k in z.files}
        stamp = str(fields.get("mjcf_sha256", ""))
        if stamp == frozen.model_hash:
            continue
        if stamp != live.model_hash:
            print(f"bundle {name}: stamped {stamp}, neither model's: skipped")
            continue
        fields["recorded_on"], fields["mjcf_sha256"] = np.array(stamp), np.array(frozen.model_hash)
        np.savez(path, **fields)
        print(f"bundle {name}: {stamp} -> {frozen.model_hash} (recorded on the live model)")


def main():
    sys.path.insert(0, str(REPO / "gym"))
    from robogym.robot import load_robot
    live_m = REPO / "gym" / "robots" / "crab-hd1910-hang.toml"
    live = load_robot(str(live_m), n_variants=1)
    frozen = load_robot(str(REPO / "gym" / "bundles" / "crab-hd1910-hang" / "crab-hd1910-hang.toml"), n_variants=1)
    same = (live.joints == frozen.joints and live.model.nq == frozen.model.nq and abs(live.dt - frozen.dt) < 1e-12
            and list(live.qpos_adr) == list(frozen.qpos_adr) and live.base_qpos == frozen.base_qpos)
    if not same:
        raise SystemExit("the live model's joints or layout differ from the bundle's: remake the references instead")
    refs = tomllib.loads(live_m.read_text()).get("references", {})
    for name, spec in refs.items():
        path = (live_m.parent / spec["file"]).resolve()
        if not path.exists():
            print(f"{name}: {path} missing, skipped")
            continue
        with np.load(path) as z:
            fields = {k: z[k] for k in z.files}
        stamp = str(fields.get("mjcf_sha256", ""))
        if stamp == live.model_hash:
            print(f"{name}: already stamped {stamp}")
            continue
        recorded = str(fields.get("recorded_on", stamp))
        if recorded != frozen.model_hash and recorded not in EARLIER:
            print(f"{name}: recorded on {recorded}, not the bundle's {frozen.model_hash}: skipped (remake it)")
            continue
        fields["recorded_on"] = np.array(recorded)
        fields["mjcf_sha256"] = np.array(live.model_hash)
        np.savez(path, **fields)
        print(f"{name}: {stamp} -> {live.model_hash} (recorded on {fields['recorded_on']})")


if __name__ == "__main__":
    to_bundle() if "--bundle" in sys.argv else main()
