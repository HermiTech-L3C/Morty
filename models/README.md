# Models

The MuJoCo model of Kestrel. Everything in this repository that depends on the robot reads this
file: `robots/` parses it into a profile, `sim/` simulates it, `tools/` generates the FPGA
governor and `docs/robots.md` from it, and the tests check all of it against it.

| File | Robot | Source |
|---|---|---|
| `kestrel.xml` | Kestrel: 44 actuators, 73.12 kg, 1.75 m | generated from the 3D Builds CAD model (every part's mass and inertia), as of the smooth-shell revision: RS04 shoulders, front collarbones with shrugs, smooth sculpted shells, double-supported hips and knees, air-driven toes, arms hanging 3° out |
| `meshes/kestrel/` | Kestrel's printed parts | 130 STL meshes cut from the same CAD model, about 86,000 triangles |

The meshes are only drawn (`contype="0" conaffinity="0"`). The physics touches the world through
19 simple shapes fitted to the parts (boxes for the pelvis, torso, head and hands, capsules for
the limbs, spheres at the shoulders) and the four foot soles, which keeps each step about a
quarter cheaper than the old detailed shapes. The shapes are drawn invisibly in group 3.

The model uses x forward, y left, z up, torque motors in N·m, a `stand` keyframe, and the sensor
names `imu_quat`, `imu_gyro`, `imu_accel`, `<joint>_pos`, `<joint>_vel`, `<joint>_trq`,
`<side>_foot_force`, `<side>_toe_touch`, `<side>_heel_touch` and `<side>_hand_force`. It keeps
Morty's joint names wherever a joint existed on both robots. Morty's model is archived in
[`archive/morty/models/`](../archive/morty/README.md).

## Keeping it in step

The same file and meshes live in .RAV IDE (`models/` in dotRAV_IDE), Tulpa Field and Tulpa-vane
(`tests/models/`). When the model changes there:

1. Copy `kestrel.xml` and `meshes/kestrel/` here unchanged.
2. Run `python -m tools.gen_fpga_limits` and `python -m tools.robot_table`.
3. Run `python -m pytest`. The simulator tests check that Kestrel still stands through its
   shoves.

Adding a robot works the same way: drop `<name>.xml` in this folder (torque motors, a `stand`
keyframe, the sensor names above, feet called `left_foot` / `right_foot`, a `pelvis` body) and
add its actuator parts and notes to `robots/__init__.py` and its gains to `sim/balance.py`.
