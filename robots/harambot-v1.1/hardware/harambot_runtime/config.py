"""Apply the assembled robot's measured settings to a policy bundle."""

from __future__ import annotations


def apply_calibration(robot: dict, calibration: dict) -> None:
    directions = {}
    for sid, record in calibration["offsets"].items():
        if "sign" not in record:
            continue
        name, sign = record["joint"].replace(" ", "_"), record["sign"]
        if type(sign) is not int or sign not in (-1, 1) or name in directions:
            raise ValueError(f"Invalid encoder direction for {name}")
        directions[name] = (int(sid), sign)

    if directions:
        joints = robot["joints"]
        unknown = directions.keys() - {j["name"] for j in joints}
        if unknown:
            raise ValueError(f"Calibrated joints are missing from the policy bundle: {sorted(unknown)}")
        active_ids = []
        for joint in joints:
            if joint["name"] in directions:
                joint["id"], joint["sign"] = directions[joint["name"]]
                active_ids.append(joint["id"])
        if len({j["id"] for j in joints}) != len(joints):
            raise ValueError("Calibration assigns a servo ID to more than one joint")
        robot["servo"].update(active_ids=active_ids, sign_confirmed=True,
                              note="The hardware bus uses the verified IDs and individual signs of the active joints.")

    if "imu" in calibration:
        imu = calibration["imu"]
        robot["imu"].update(to_torso=imu["to_torso"], confirmed=imu["confirmed"],
                            note="BNO085 chip axes in the torso frame, measured on the assembled robot.")
