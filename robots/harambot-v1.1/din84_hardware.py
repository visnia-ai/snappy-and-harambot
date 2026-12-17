"""DIN 84 M2 hardware, generated locally with bd_warehouse's cheese-head builder.

DIN 84 M2: dk=3.8, k=1.3, slot=0.5 x >=0.6 mm, pitch=0.4 mm.
https://www.accu.co.uk/slotted-cheese-head-screws/201953-SFE-M2-6-BR
The library's ISO 1207 M2 row has a different head/slot; override those catalogue
parameters explicitly rather than labelling its unmodified ISO part DIN 84.
STEP bridges the repository's OCP 8 catalogue runtime and this robot's OCP 7 CAD.
"""
from pathlib import Path
import hashlib
import os
import subprocess
import sys

LENGTHS = (4, 6, 10, 12)  # M2x4 only for the nose camera's shell posts, where an M2x6 would reach the outer face
M2 = {"d": 2.0, "pitch": 0.4, "dk": 3.8, "k": 1.3, "slot": 0.5, "slot_depth": 0.6, "clear": 2.4}
SOURCE = "bd_warehouse CheeseHeadScrew with DIN 84 M2 catalogue parameters"


def models():
    here = Path(__file__).resolve().parent
    key = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    out = here / ".cache" / "din84_hardware" / key
    names = tuple(f"screw_{length}" for length in LENGTHS) + ("washer", "nut")
    paths = {name: out / f"{name}.step" for name in names}
    if not all(path.exists() for path in paths.values()):
        subprocess.run([str(here.parents[1] / ".venv/bin/python"), str(Path(__file__).resolve()),
                        "--export", str(out)], check=True)
    return {name: str(path) for name, path in paths.items()}


def export(out):
    from copy import deepcopy
    from bd_warehouse.fastener import CheeseHeadScrew, PlainWasher, HexNut
    from build123d import Rot, export_step

    class DIN84M2(CheeseHeadScrew):
        fastener_data = deepcopy(CheeseHeadScrew.fastener_data)

    DIN84M2.fastener_data["M2-0.4"].update({
        f"iso1207:{key}": str(value) for key, value in
        (("dk", M2["dk"]), ("k", M2["k"]), ("n", M2["slot"]), ("t", M2["slot_depth"]))
    })
    out.mkdir(parents=True, exist_ok=True)
    # Screw head underside z=0, shank +z; washer underside z=0.
    parts = {f"screw_{length}": Rot(180, 0, 0) * DIN84M2(
        size="M2-0.4", length=length, fastener_type="iso1207") for length in LENGTHS}
    parts.update(washer=PlainWasher(size="M2", fastener_type="iso7089"),
                 nut=HexNut(size="M2-0.4", fastener_type="iso4032"))
    for name, part in parts.items():
        tmp = out / f"{name}.{os.getpid()}.step"
        export_step(part, str(tmp))
        os.replace(tmp, out / f"{name}.step")


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] != "--export":
        raise SystemExit("usage: din84_hardware.py --export OUTPUT_DIRECTORY")
    export(Path(sys.argv[2]))
