"""Harambot v1.1 on the real robot: the simulator's policies on the Raspberry Pi using NumPy and a native height calculation.

The policies (mico-mujoco/runs/<run>/model.zip) are exported once on the Mac by hardware/export_robot_policies.py
into out_robot/: per skill a .npz with the network, its observation normalisation and every table the simulator
uses to turn an action into servo targets (mico.env.MicoWalkEnv.apply_action / _action_base / style_reference)
and to build the observation (MicoWalkEnv._obs), plus robot.json (joint order, servo IDs, joint limits, IMU frame,
the kinematics for the torso height). The exporter checks this package against the simulator and SB3 step by step,
so the robot computes what the simulation computed.

Modules: policy (the network), task (observation, targets, clocks), kinematics (torso height from the joint angles),
servos (the Feetech bus), imu (the BNO085), controller (the skill state machine, after mico.skills), robot (the
50 Hz loop and its safety stops; `python -m harambot_runtime` is its command line).
"""
