"""Catalogue geometry for the wheel bearings and existing fasteners."""
from hashlib import sha256
from pathlib import Path
import os
import runpy
import subprocess
import sys

from din84_hardware import models as catalogue_models

HERE = Path(__file__).resolve().parent
SPEC = HERE / "mico-mujoco/mico/rollerblade_spec.py"
RACES = {"bearing_outer": "OuterRace", "bearing_inner": "InnerRace"}


def models():
    key = sha256(Path(__file__).read_bytes() + SPEC.read_bytes()).hexdigest()[:16]
    folder = HERE / ".cache" / "rollerblade_hardware" / key
    races = {name: folder / f"{name}.step" for name in RACES}
    if not all(path.exists() for path in races.values()):
        subprocess.run([str(HERE.parents[1] / ".venv/bin/python"), __file__, str(folder)], check=True)
    return {**catalogue_models(), **{name: str(path) for name, path in races.items()}}


def export_races(folder):
    from bd_warehouse.bearing import SingleRowCappedDeepGrooveBallBearing
    from build123d import export_step

    size = runpy.run_path(str(SPEC))["BEARING_SIZE_MM"]
    bearing = SingleRowCappedDeepGrooveBallBearing("M" + "-".join(f"{d:g}" for d in size))
    assert (bearing.bore_diameter, bearing.outer_diameter, bearing.thickness) == size
    # The 604-2Z catalogue row supplies the two races. The simulator needs them
    # as independent solids because one is fixed and the other follows the hub.
    folder.mkdir(parents=True, exist_ok=True)
    for name, label in RACES.items():
        race = next(part.solids()[0] for part in bearing.children if part.label == label)
        temporary = folder / f"{name}.{os.getpid()}.step"
        export_step(race, str(temporary))
        os.replace(temporary, folder / f"{name}.step")


if __name__ == "__main__":
    export_races(Path(sys.argv[1]))
