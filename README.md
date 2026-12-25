<h1 align="center">Morty</h1>

<p align="center">
  <strong>HermiTech's humanoid control stack, now for Kestrel</strong><br>
  This repository started as Morty, HermiTech's first biped. It keeps his name, and today it
  holds Kestrel's MuJoCo model, a capture-point balance controller, learned control
  (PINN, Dreamer, RL) and an FPGA torque governor.
</p>

<p align="center">
  <img src="docs/images/kestrel/sim-parts.png" alt="Kestrel's printed parts as the sim draws them, from models/kestrel.xml" width="720">
</p>

---

## Kestrel

Kestrel is designed in 3D Builds and printed in pieces that fit a 220 x 220 x 250 mm bed. The sim
model in [`models/kestrel.xml`](models/kestrel.xml) draws the real printed parts: 130 meshes
cut from the CAD (about 86,000 triangles in all, in [`models/meshes/kestrel/`](models/meshes/kestrel)).
They are only drawn. Underneath, the physics touches the world through 19 simple shapes (boxes,
capsules and spheres fitted to the parts) and the four foot soles, so each step takes about a
quarter less time than with the old detailed shapes. Every body's mass and inertia still come
from the CAD.

| | |
|---|---|
| Height / mass (model) | 1.75 m / 73.1 kg |
| Actuators | 44 torque-controlled |
| Degrees of freedom | 12 leg, 2 toe, 2 waist, 2 neck, 14 arm, 12 hand |
| Actuators by part | RobStride RS03 / RS04 / RS06, Dynamixel (neck, wrists), Actuonix PQ12-R tendon drives, air-driven toes |
| Hands | Five fingers, six tendon drives per forearm |
| Compute | NVIDIA Jetson AGX Thor |
| Observation width | 118 |
| Walking (sim, Tulpa-vane) | 0.3 to 0.45 m/s; stays up through every 100 N shove tested in mid-stride |
| Standing under shoves (sim) | No falls under the full-size shoves, 8.0 cm worst capture-point margin |

<table>
  <tr>
    <td align="center" width="33%"><img src="docs/images/kestrel/cad-front.png" alt="Kestrel CAD model, front view"></td>
    <td align="center" width="33%"><img src="docs/images/kestrel/cad-three-quarter.png" alt="Kestrel CAD model, three-quarter view with the shoulders and collarbones"></td>
    <td align="center" width="33%"><img src="docs/images/kestrel/cad-back-hips.png" alt="Kestrel CAD model, back shell, hip band and hip caps"></td>
  </tr>
  <tr>
    <td align="center"><sub>Front</sub></td>
    <td align="center"><sub>Three-quarter: shoulders and collarbones</sub></td>
    <td align="center"><sub>Back shell, hip band and hip caps</sub></td>
  </tr>
</table>

**Highlights**

- **Legs:** RobStride RS03 hip yaw, RS04 hip roll, hip pitch and knee (crank and push rod),
  and a two-rod parallel ankle driven by two RS03s.
- **Toes:** a hinged toe on each foot, driven by two 20 mm air cylinders from a compressor and
  0.35 L tank in the chest.
- **Torso:** a turning and leaning waist, with collarbone shrugs that lift each whole arm.
- **Arms and hands:** RS04 shoulders, RS06 upper-arm yaw and elbows, two-axis Dynamixel wrists,
  and five-finger hands on six tendon drives per forearm.
- **Head:** a turning and nodding Dynamixel neck.

Every joint, range, torque limit and actuator part is listed in [docs/robots.md](docs/robots.md),
generated from [`models/`](models/README.md).

## Walking

<p align="center">
  <img src="docs/images/kestrel/walking.jpg" alt="Kestrel walking, stepping out of a 160 N shove, and bracing for a 450 N one" width="720">
</p>

Kestrel walks and keeps his balance while he is being pushed. The controller is written in Tulpa
and runs in Tulpa-vane, HermiTech's physics engine, and in Tulpa Field on a phone. Every 4 ms it
works out where his next foot has to land and re-plans the step in flight. When no step can save
him he puts his arms out, softens his knees and keeps his head up. This repository's own Python
simulator still runs the standing controller below.

| Shove, 0.2 s, while walking at 0.3 m/s | 100 N | 120 N | 150 N | 180 N | 210 N |
|---|---|---|---|---|---|
| Stays up (16 directions, 4 moments of the stride) | 100% | 96% | 85% | 51% | 12% |

How the walk's loads compare with the CAD stress tests, and what to change in the body before
trying shoves on hardware, is in [docs/loads.md](docs/loads.md).

## Where Morty went

Morty was the first platform: 16 body joints and two gripper slides on an i.MX 8M + Zynq
mainboard that fit in a cookie tin. Kestrel has replaced him in .RAV IDE, Tulpa Field and this
stack. His model, mainboard design, FPGA wrapper, images and app projects are kept as they were
in [`archive/morty/`](archive/morty/README.md).

<p align="center">
  <img src="archive/morty/images/Mort.jpg" alt="Morty" width="320">
</p>

## How it works

A Physics-Informed Neural Network (PINN), a Dreamer world model and a reinforcement-learning
agent turn sensor readings into joint torques; ROS carries the sensors and commands, and an FPGA
torque governor clamps every command before it reaches a motor. Every width in the stack (118
observations and 44 torques for Kestrel) comes from the robot's model in
[`models/`](models/README.md), so a new robot only needs a new model file.

## Contents

- [Control pipeline](#control-pipeline)
- [Repository layout](#repository-layout)
- [Getting started](#getting-started)
- [Usage](#usage)
  - [Simulate](#simulate)
  - [Check the FPGA governor](#check-the-fpga-governor)
  - [Train](#train)
  - [Run on the robot](#run-on-the-robot)
- [Tests](#tests)
- [Components](#components)
- [Tulpa versions](#tulpa-versions)

## Control pipeline

```
sensors ──ROS──► ros/rosnode.py ──observation frame──► tpu.py ──torques──► FPGA governor ──► motors
 (joints, IMU,    (match joints by name,            (Dreamer goals → CasADi     (clamp, slew limit,
  foot loads)      build the observation)            or RL actor / PINN)          watchdog; MGP over UART)
```

1. `ros/rosnode.py` collects joint states (by name), IMU, foot loads and wrist force, and builds the
   observation vector defined in [`robots/observation.py`](robots/observation.py).
2. `tpu.py` turns it into normalised controls: Dreamer goals refined by CasADi/IPOPT by default,
   or the RL actor or PINN directly, then scales them to each actuator's torque limits.
3. The torques go to the FPGA governor as an MGP packet ([`robots/mgp.py`](robots/mgp.py)); the
   governor clamps each one to its limit, limits how fast it can change and zeroes everything if
   commands stop. Without an FPGA the same governor runs in software, bit for bit.
4. The governed torques go back to ROS on `/control_signals` and `/joint_commands`.

## Repository layout

| Path | What it is |
|---|---|
| `models/kestrel.xml`, `models/meshes/kestrel/` | Kestrel's MuJoCo model (joints, limits, sensors, masses) and its printed-part meshes |
| `robots/` | Robot profiles read from the models, the observation layout, the MGP protocol and links |
| `sim/` | MuJoCo simulator with a capture-point standing balance controller |
| `tpu.py` | PINN, Dreamer, RL agent, CasADi refinement and the control server |
| `ros/rosnode.py` | ROS bridge between the robot and `tpu.py` |
| `main.py` | Bring-up: FPGA checks, systemd services, MicroPython, training, ROS |
| `fpga/` | Verilog: the MGP torque governor, UART, and the original CPU/FPGA/UART demo ([README](fpga/README.md)) |
| `tools/` | Generators (FPGA limits, docs tables, renders) and test stimulus |
| `tests/` | pytest suite: profiles, protocol, ROS bridge, server, simulator, RTL |
| `docs/robots.md` | Generated table of Kestrel's joints and parts |
| `docs/loads.md` | The walk's loads against the stress tests, and the body changes they call for |
| `docs/images/` | Kestrel's CAD views and sim pictures, and the FPGA diagram |
| `archive/morty/` | Morty, kept as he was: model, mainboard, FPGA wrapper, images, app projects |

## Getting started

```sh
pip install -r requirements-dev.txt          # numpy, casadi, pyserial, tensorflow, mujoco, pytest
sudo apt-get install iverilog yosys          # FPGA simulation and synthesis checks
sudo apt-get install ros-noetic-desktop-full # on the robot: ROS 1 for rosnode.py
```

Python 3.8 or newer. TensorFlow is only needed for the learning models; the simulator, the
governor and the tests that don't train run without it.

## Usage

### Simulate

```sh
python -m sim.run --strong                # the full-size shoves; Kestrel also grasps at 9 s
python -m sim.run --hard                  # two shoves past the standing controller's limits
python -m sim.run --governor              # every torque passes through the MGP governor
python -m sim.run --record obs.npy        # save observations for training
```

The controller is a Python port of the Tulpa controllers in .RAV IDE: joint PD round the standing
pose plus gravity compensation, steered by the capture point through the ankles and
hips. It stands. The controller that steps and walks is the Tulpa one under [Walking](#walking).

### Check the FPGA governor

```sh
python main.py --robot kestrel --check-fpga
```

Builds the governor sized for the robot in Icarus Verilog, plays command packets into it over
the UART line and checks every response byte against the Python model, then runs the original
`top_L` demo's testbench.

### Train

```sh
python -m sim.run --robot kestrel --seconds 60 --record obs.npy
python main.py --robot kestrel --train 1000 --data obs.npy --save weights/kestrel
```

### Run on the robot

```sh
python tpu.py --robot kestrel --fpga /dev/ttyUSB0 --weights weights/kestrel
rosrun bipedal_control rosnode.py _robot:=kestrel _tpu_host:=127.0.0.1   # ros/rosnode.py
```

`tpu.py` refuses a ROS node configured for another robot. Leave out `--fpga` to use the
software governor. `main.py --service NAME --micropython SCRIPT --ros` starts systemd services
and a control-interface script before the ROS bridge.

## Tests

```sh
python -m pytest
```

The suite checks that the profiles match MuJoCo's compiled models, that MGP packets and the
governor behave as specified (including archived Morty's limit table from the Tulpa port), that
frames survive split TCP reads, that the ROS bridge matches joints by name, that Kestrel stands
through its shoves (directly and through the governor), that the governor RTL matches the
Python model byte for byte and synthesises in Yosys, and that the generated files are current.
Tests skip what needs TensorFlow, MuJoCo, Icarus Verilog or Yosys when they aren't installed.

When a model changes, run `python -m tools.gen_fpga_limits` and `python -m tools.robot_table`.

## Components

### `robots/`

- **`profile.py`**: reads a MuJoCo model with the standard library: actuators in model order with
  their joints, ranges, torque limits, group (leg, toe, waist, arm, hand) and real actuator part,
  the sensors, and the `stand` keyframe.
- **`observation.py`**: the observation vector: body-joint offsets from the standing pose,
  velocities and torques, foot loads, hand positions, wrist force, roll, pitch, gyro rates and
  the capture-point margin.
- **`mgp.py`**: the MGP packet format and a bit-exact model of the FPGA governor.
- **`link.py`**: checked TCP frames between `rosnode.py` and `tpu.py`, and the governor link
  (serial FPGA or software model; zero torque on any fault).

### `tpu.py`

- **`BipedalHumanoidPINN`**: 512 → 512 → 256 → actuators, tanh output. With PYNQ and
  `$MORTY_BITSTREAM` set (the name is from Morty's days), the middle layer can be offloaded to
  the FPGA by DMA.
- **`DreamerModel`**: a GRU world model producing high-level goals, one per actuator.
- **`RLAgent`**: actor-critic; the actor sees the observation and Dreamer's goals side by side,
  and the critic scores state-action pairs with a one-step stability reward.
- **`physics_informed_loss`**: data loss plus control-effort, smoothness and balance terms.
- **`refine`**: CasADi/IPOPT keeps controls within limits while tracking Dreamer's goals; the
  solver is built once per robot.
- **`ControlServer`**: the loop between the ROS node and the governor.

### `ros/rosnode.py`

Subscribes to `/joint_states`, `/hand_joint_states`, `/imu`, `/left_foot_force`,
`/right_foot_force` (or the original `/foot_force`), `/object_force` and `/cp_margin`; publishes
`/control_signals` and `/joint_commands`. See the module docstring for message types.

### `fpga/`

The MGP torque governor (`governor.v`, one generated wrapper per robot), an 8N1 UART with mid-bit
sampling (`uart_rx.v`, `uart_tx.v`), and the original CPU → UART → FPGA demo (`top_L.v`), whose
UART now runs on the new receiver and transmitter. Details in [fpga/README.md](fpga/README.md).

### `main.py`

Bring-up steps, each run only when asked for; see `python main.py --help`.

## Tulpa versions

Kestrel also runs in Tulpa, HermiTech's own language, inside .RAV IDE (`workspace/kestrel` in
the dotRAV_IDE repository), in Tulpa Field and in Tulpa-vane's physics engine. All of them draw
the same printed-part meshes over the same simple physics shapes. The model in `models/` is the
same file; MGP, the observation layout and the
balance controllers here follow the Tulpa versions, so recordings, packets and gains carry
across. See [models/README.md](models/README.md) for keeping the models in step.
