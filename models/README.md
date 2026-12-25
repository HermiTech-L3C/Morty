# Models

MuJoCo models of HermiTech's two bipeds. Everything in this repository that depends on the robot
reads these files: `robots/` parses them into profiles, `sim/` simulates them, `tools/` generates
the FPGA governors and `docs/robots.md` from them, and the tests check all of it against them.

| File | Robot | Source |
|---|---|---|
| `kestrel.xml` | Kestrel: 44 actuators, 73.12 kg, 1.75 m | generated from the 3D Builds CAD model (every part's geometry and mass), as of the smooth-shell revision: RS04 shoulders, front collarbones with shrugs, smooth sculpted shells, double-supported hips and knees, air-driven toes, arms hanging 3° out |
| `morty.xml` | Morty: 18 actuators, 54.2 kg | the Morty model used by .RAV IDE and Tulpa-vane |

Both use one frame (x forward, y left, z up), torque motors in N·m (N for Morty's gripper
slides), a `stand` keyframe, and the same sensor names: `imu_quat`, `imu_gyro`, `imu_accel`,
`<joint>_pos`, `<joint>_vel`, `<joint>_trq`, `<side>_foot_force`, `<side>_toe_touch`,
`<side>_heel_touch` and `<side>_hand_force`. Kestrel keeps Morty's joint names wherever a joint
exists on both robots. The comment at the top of each file describes the robot in detail (Morty's
comment gives its mass as about 51 kg; the compiled model is 54.2 kg).

## Keeping them in step

The same files live in .RAV IDE (`models/` in dotRAV_IDE) and Tulpa-vane (`tests/models/`). When a
model changes there:

1. Copy it here unchanged.
2. Run `python -m tools.gen_fpga_limits` and `python -m tools.robot_table`.
3. Run `python -m pytest`. The simulator tests check that both robots still stand through
   their shoves.

Adding a robot works the same way: drop `<name>.xml` in this folder (torque motors, a `stand`
keyframe, the sensor names above, feet called `left_foot` / `right_foot`, a `pelvis` body) and
add its actuator parts and notes to `robots/__init__.py` and its gains to `sim/balance.py`.
