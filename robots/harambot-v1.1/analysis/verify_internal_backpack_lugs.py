"""Focused fit of the two concealed backpack/torso top lugs; no design-check runner."""
import json
import sys
from pathlib import Path
import numpy as np

BASE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE))
import mico_robot as mr
from verify_front_head import overlap


def main():
    robot=mr.build();parts={p["name"]:p for p in robot.parts if not p["body"].deleted}
    shell=parts["Torso shell"]["body"].shape;box=parts["Backpack"]["body"].shape
    assert shell.isValid() and len(shell.Solids)==1
    assert box.isValid() and len(box.Solids)==1
    envelope=mr.torso_envelope().shape;envelope.translate(mr.v(0,0,mr.HIP_YAW_LIFT))
    outside=shell.cut(envelope).Volume
    assert outside<1e-3,("external shell protrusion",outside)
    assert overlap(shell,box)<1e-3,"box/shell overlap"
    rows=[]
    for k in (1,2):
        label=f"backpack top {k}"
        screw=parts[f"Screw {label} (DIN 84 M2x6)"]
        insert=next(p for n,p in parts.items() if n.startswith(f"Insert {label} ("))
        im,sm=insert["meta"],screw["meta"]
        assert im["host"]=="Backpack" and np.allclose(sm["u"],(0,1,0))
        depth=6-np.dot(np.array(im["top_at"])-sm["head_at"],sm["u"])
        assert depth>=3.399 and im["pilot_depth"]-depth>=1.599
        assert overlap(screw["body"].shape,shell)<1e-3
        assert overlap(screw["body"].shape,box)<1e-3
        driver=mr.mk_cyl(mr.v(*sm["head_at"])-mr.v(0,1.31,0),mr.v(*sm["head_at"])-mr.v(0,25,0),1.5).shape
        for name in ("Torso shell","Backpack"):
            assert overlap(driver,parts[name]["body"].shape)<1e-3,("driver",name,k)
        rows.append(dict(index=k,head_mm=sm["head_at"],insert_mm=im["top_at"],engagement_mm=float(depth),
                         pilot_tip_clearance_mm=float(im["pilot_depth"]-depth)))
    report=dict(source_build_key=mr.build_key(),external_protrusion_mm3=float(outside),fixings=rows,
                passed=True,assembly="Shell/backpack removed; fasten internally before fitting the board and battery.")
    out=BASE/"out_front_head"/"torso_lugs.json";out.write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)


if __name__=="__main__":main()
