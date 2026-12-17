"""Focused CAD measurements for the front Pi and real nose camera; no design-check runner.

Measures actual solids, mounting interfaces, a full-width FFC, and the relative
neck sweep. Keeps all servo frames/ranges and every non-head part unchanged.
"""
import argparse
import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
import mico_robot as mr
sys.path.append(str(BASE.parents[1] / ".venv/lib/python3.12/site-packages"))
import fcl

OUT = BASE / "out_front_head"
CORE = ("Compute board Raspberry Pi 3 Model A+",
        "Compute bonnet Adafruit Perma-Proto Bonnet Mini (on the Pi's header)",
        "Pi and bonnet carrier", mr.CAMERA_NAME, "Nose camera carrier")
CABLE = "Cable CSI ribbon (15-pin, 100 mm)"


def overlap(a,b):
    aa,bb=[(s,s.BoundBox) for s in a.Solids],[(s,s.BoundBox) for s in b.Solids]
    return sum(x.common(y).Volume for x,bx in aa for y,by in bb if bx.intersect(by))


def rotation(axis, angle):
    u=np.asarray(axis,float)
    skew=np.array(((0,-u[2],u[1]),(u[2],0,-u[0]),(-u[1],u[0],0)))
    return math.cos(angle)*np.eye(3)+(1-math.cos(angle))*np.outer(u,u)+math.sin(angle)*skew


def verify(skip_cable=False,quick=False):
    robot=mr.build()
    with (OUT/"baseline.pkl").open("rb") as f: before=pickle.load(f)
    parts={p["name"]:p for p in robot.parts if not p["body"].deleted}
    old={p["name"]:p for p in before.parts if not p["body"].deleted}
    shapes={n:p["body"].shape for n,p in parts.items()}
    hc=np.array((0,-12,mr.HEAD_Z+mr.HIP_YAW_LIFT))
    report={"source_build_key":mr.build_key(),"failures":[]}
    def fail(*what): report["failures"].append(what);print("FAIL",what,flush=True)
    for name in ("Head shell","Pi and bonnet carrier","Nose camera carrier","Nose camera surround (black PLA)"):
        s=shapes[name]
        if not s.isValid() or len(s.Solids)!=1 or s.Volume<=0: fail("invalid printed solid",name)
    for sid,servo in robot.servos.items():
        if sid!=52 and not np.allclose(servo["frame"].A,before.servos[sid]["frame"].A,atol=1e-9,rtol=0):fail("unrequested servo moved",sid)
    changed_elsewhere=[]
    for name,p in parts.items():
        if p["group"]=="Head":continue
        if name not in old: changed_elsewhere.append(name);continue
        a,b=shapes[name],old[name]["body"].shape
        if not np.isclose(a.Volume,b.Volume,atol=1e-3,rtol=1e-8) or not np.allclose(tuple(a.CenterOfMass),tuple(b.CenterOfMass),atol=1e-6):
            changed_elsewhere.append(name)
    report["concurrent_non_head_changes"]=changed_elsewhere
    print("Non-head changes since saved baseline:",changed_elsewhere,flush=True)
    objects={}
    pi_socket=mr.mk_box(43.3,46.5,.4,23.4,mr.PI_T,mr.PI_T+5.6)
    mr.transform(pi_socket,mr.front_pi_frame(mr.v(*hc)))
    cam_socket=mr.mk_box(16.8,24.0,1.0,24.0,0,2.7)
    mr.transform(cam_socket,mr.nose_camera_frame(mr.v(*hc)))
    def obj(name):
        if name not in objects:
            vv,ff=shapes[name].tessellate(.25)
            model=fcl.BVHModel();model.beginModel(len(ff),len(vv))
            model.addSubModel(np.array([tuple(v) for v in vv])-hc,np.array(ff,dtype=np.int32));model.endModel()
            objects[name]=fcl.CollisionObject(model)
        return objects[name]
    targets=list(CORE)
    if not skip_cable:targets.append(CABLE)
    # Resting fit against every real part; OCP material intersections settle mesh/contact ambiguities.
    pairs=[]
    for name in targets:
        for other,p in parts.items():
            if name==other or (other in targets and targets.index(other)<targets.index(name)):continue
            if other.startswith("Insert ") and p.get("meta",{}).get("host")==name:continue  # heat-set interference fit
            if skip_cable and other==CABLE:continue
            if not shapes[name].BoundBox.intersect(shapes[other].BoundBox):continue
            if fcl.distance(obj(name),obj(other),fcl.DistanceRequest(),fcl.DistanceResult())>.1:continue
            vol=overlap(shapes[name],shapes[other])
            if name==CABLE or other==CABLE:
                peer=other if name==CABLE else name
                if peer==CORE[0]:vol=overlap(shapes[CABLE].cut(pi_socket.shape),shapes[peer])
                elif peer==mr.CAMERA_NAME:vol=overlap(shapes[CABLE].cut(cam_socket.shape),shapes[peer])
            if vol>1e-3:fail("static overlap",name,other,float(vol))
            pairs.append((name,other,float(vol)))
    report["static_intersections"]=pairs
    print("Static exact queries",len(pairs),flush=True)
    # Short opposed M2 screws: engagement, pilot floor, and overlap with their printed host.
    fixings=[]
    for name,p in parts.items():
        if not name.startswith("Insert ") or not any(t in name for t in ("front Pi ","front bonnet ","front carrier ","nose camera ","camera carrier ","head shell ")):continue
        label=name[len("Insert "):name.index(" (")]
        screw=parts[f"Screw {label} (DIN 84 M2x6)"]
        meta=p["meta"];u=np.array(meta["u"])
        grip=np.dot(np.array(meta["top_at"])-screw["meta"]["head_at"],u)
        depth=6-grip;engagement=min(meta["insert_len"],depth);room=meta["pilot_depth"]-depth
        if engagement<3.35 or room<.35:fail("fixing depth",label,float(engagement),float(room))
        host=shapes[meta["host"]]
        if overlap(shapes[screw["name"]],host)>1e-3:fail("screw in printed material",label)
        fixings.append(dict(label=label,host=meta["host"],engagement_mm=float(engagement),tip_clearance_mm=float(room)))
    report["fixings"]=fixings
    drivers=[]
    for row in fixings:
        label=row["label"]
        if label.startswith(("front Pi ","front bonnet ","nose camera ")):continue  # preassembled to the removed carriers
        screw=parts[f"Screw {label} (DIN 84 M2x6)"]
        seat=mr.v(*screw["meta"]["head_at"]);u=mr.v(*screw["meta"]["u"])
        driver=mr.mk_cyl(seat-u*1.31,seat-u*25,1.5).shape
        skip_neck=label.startswith("head shell ")
        for other,p in parts.items():
            if other==screw["name"] or other.startswith("Insert "):continue
            if p["group"]!="Head":continue  # head-shell subassembly, before installation on the neck
            if skip_neck and other.startswith(("Horn 52","Screw J52 ")):continue
            if label.startswith(("camera carrier ","head shell ")) and (other in CORE[:3] or other.startswith(("Screw front ","Insert front "))):continue
            if skip_neck and (other==mr.CAMERA_NAME or other=="Nose camera carrier" or other==CABLE or other.startswith(("Screw nose camera ","Washer nose camera ","Screw camera carrier "))):continue
            if not driver.BoundBox.intersect(shapes[other].BoundBox):continue
            vol=overlap(driver,shapes[other])
            if vol>1e-3:fail("internal driver blocked",label,other,float(vol))
        drivers.append(dict(label=label,straight_approach_mm=25))
    report["internal_driver_access"]=drivers
    # All new and forehead screw heads stay inside the opaque shell, with blind insert pilots.
    for n,p in parts.items():
        if not n.startswith("Screw ") or not any(t in n for t in ("front ","nose camera ","camera carrier ","head shell ")):continue
        vv,_=shapes[n].tessellate(.2)
        maximum=float(np.linalg.norm(np.array([tuple(v) for v in vv])-hc,axis=1).max())
        if maximum>mr.HEAD_R-.8:fail("exposed head screw",n,maximum)
        if overlap(shapes[n],shapes["Head shell"])>1e-3:fail("screw head or shank in shell material",n)
    print("Internal mount and driver measurements complete",flush=True)
    # Relative neck yaw/roll, with both extremes and combined poses. Pitch moves all of these together.
    oy=np.array((0,0,mr.NECK_YAW_Z-mr.HEAD_Z));ore=np.array((5,mr.NECK_ROLL_Y,25))
    neck=[n for n,p in parts.items() if p["group"] in ("Neck 1","Neck 2")]
    motion_targets=targets+["Head shell","Head frame"]
    minima={n:dict(mm=1e9) for n in motion_targets}
    rolls=np.linspace(*mr.JOINT_LIMITS["neck_roll"],7 if quick else 13)
    yaws=np.linspace(*mr.JOINT_LIMITS["neck_yaw"],9 if quick else 25)
    for yaw in yaws:
        ry=rotation((0,0,1),-float(yaw))
        for roll in rolls:
            rr=rotation((0,-1,0),float(roll))
            for other in neck:
                if parts[other]["group"]=="Neck 1":r=rr@ry;t=rr@(oy-ry@oy-ore)+ore
                else:r=rr;t=ore-rr@ore
                obstacle=obj(other);obstacle.setTransform(fcl.Transform(r,t))
                for name in motion_targets:
                    distance=fcl.distance(obj(name),obstacle,fcl.DistanceRequest(),fcl.DistanceResult())
                    if distance<minima[name]["mm"]:minima[name]=dict(mm=float(distance),part=other,yaw=float(yaw),roll=float(roll))
            for other in neck:obj(other).setTransform(fcl.Transform())
    report["neck_motion"]=dict(poses=len(rolls)*len(yaws),minimum_clearances=minima)
    for name,minimum in minima.items():
        if minimum["mm"]<.5:fail("neck clearance",name,minimum)
    if not skip_cable:
        route=robot.csi_route;s=shapes[CABLE]
        if not s.isValid() or s.Volume<=0 or len(s.Solids)!=1:fail("invalid ribbon solid")
        if route["minimum_radius_mm"]<3:fail("ribbon bend radius",route["minimum_radius_mm"])
        report["ribbon"]=route
    report["optics"]=dict(lens_front_radius_mm=mr.CAMERA_LENS_R,opaque_surround_maximum_radius_mm=mr.HEAD_R,
                          horizontal_fov_deg=102,vertical_fov_deg=67,axis=list(mr.normalize(mr.NOSE_DIR)))
    report["passed"]=not report["failures"]
    (OUT/"measurements.json").write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k not in ("static_intersections","ribbon")},indent=2),flush=True)
    if report["failures"]:raise SystemExit(1)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-cable",action="store_true")
    parser.add_argument("--quick",action="store_true")
    args=parser.parse_args();verify(args.skip_cable,args.quick)
