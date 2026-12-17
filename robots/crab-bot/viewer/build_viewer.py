"""Bundle the crab-bot CAD outputs, BOM and feasibility notes into a self-contained page (viewer/dist/)."""

import base64
import json
import os
from pathlib import Path

VARIANT = os.environ.get("VARIANT", "lite")
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / {"lite": "out_lite", "mini": "out_mini"}.get(VARIANT, "out")
DOCS, DIST = ROOT / "docs", ROOT / "viewer" / ("dist_mini" if VARIANT == "mini" else "dist")
TEXT = {
    "lite": ("Open crab robot · Lite build · 18 servos · parts you can buy",
             "Crab Bot Lite",
             "A lighter, cheaper crab robot: four 3-joint legs, two 3-joint claw arms and an "
             "RK3576 processor, built from Feetech bus servos and printed brackets. Checked for self-collision and "
             "simulated standing in MuJoCo. Prices are for delivery to the EU."),
    "full": ("Open crab robot · 22 joints · parts you can buy", "Crab Bot",
             "A buildable 22-joint crab robot, made from Feetech bus servos, an RK3576 "
             "board, a 3S battery and printed brackets. Checked for self-collision and simulated standing in MuJoCo. "
             "Prices are for delivery to the EU."),
    "mini": ("Open crab robot · 60% size · 22 joints · parts you can buy", "Crab Bot Mini",
             "The 22-joint crab shrunk to about 60% of the full build: four 3-joint legs and two 5-joint claw arms on "
             "20 g metal bus servos. Checked for self-collision joint by joint and simulated standing in MuJoCo. "
             "Prices are for delivery to the EU."),
}
DIST.mkdir(parents=True, exist_ok=True)


def safe(text: str) -> str:
    return text.replace("</script", "<\\/script")


data = {"tree": json.loads((OUT / "tree.json").read_text()), "summary": json.loads((OUT / "summary.json").read_text()),
        "bom": json.loads((OUT / "bom.json").read_text())}
html = (ROOT / "viewer" / "template.html").read_text()
if VARIANT == "mini":                                         # one notes tab, no adhesion tab, camera pulled in
    html = html.replace("Feasibility", "Design and checks")
    html = html.replace("<title>Crab Bot Build Sheet</title>", "<title>Crab Bot Mini</title>")
    html = html.replace('    <button role="tab" id="t-adh" aria-controls="p-adh" aria-selected="false">Adhesion &amp; climbing</button>\n', "")
    html = html.replace("new THREE.Vector3(0.42, 0.3, 0.46)", "new THREE.Vector3(0.33, 0.22, 0.37)")
    html = html.replace("new THREE.Vector3(0, 0.09, 0)", "new THREE.Vector3(0, 0.06, 0)")
    html = html.replace("controls.minDistance = 0.2", "controls.minDistance = 0.12")
    mini_extra = OUT / "mini_checks.json"
    if mini_extra.exists():
        data["checks"] = json.loads(mini_extra.read_text())
html = html.replace("__DATA_JSON__", safe(json.dumps(data)))
html = html.replace("__FEAS_MD__", safe((DOCS / ("mini.md" if VARIANT == "mini" else "feasibility.md")).read_text()))
html = html.replace("__ADH_MD__", "" if VARIANT == "mini" else safe((DOCS / "adhesion.md").read_text()))
k, ti, le = TEXT[VARIANT]
html = html.replace("__KICKER__", k).replace("__TITLE__", ti).replace("__LEDE__", le)

for old in DIST.glob("models_*.js"):
    old.unlink()
names = [l["name"] for l in data["tree"]["links"]]
groups = {"body": ["base_link"], "left": [n for n in names if n.startswith("L")], "right": [n for n in names if n.startswith("R")]}
tags, sizes = [], {}
for g, members in groups.items():
    blob = {n: base64.b64encode((OUT / "glb" / f"{n}.glb").read_bytes()).decode() for n in members}
    fn = f"models_{g}.js"
    (DIST / fn).write_text("(function(){var G=window.CRAB_GLB=window.CRAB_GLB||{};var d=" + json.dumps(blob)
                           + ";for(var k in d)G[k]=d[k];})();\n")
    tags.append(f'<script src="{fn}"></script>')
    sizes[fn] = sum(len(v) for v in blob.values())
html = html.replace("__MODEL_SCRIPTS__", "\n".join(tags))
(DIST / "index.html").write_text(html)
print(sizes, "html bytes", len(html))
