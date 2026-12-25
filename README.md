<h1 align="center">Kestrel &amp; Morty</h1>

<p align="center">
  <strong>HermiTech's bipedal humanoid control stack</strong><br>
  One codebase for two robots: MuJoCo models, a capture-point balance controller,
  learned control (PINN, Dreamer, RL) and an FPGA torque governor.
</p>

<p align="center">
  <img src="Images/kestrel-and-morty.png" alt="Kestrel (left) and Morty (right) in their standing pose, rendered from models/" width="720">
</p>

---

## Overview

| | **Kestrel** | **Morty** |
|---|---|---|
| Role | Full-size successor (default robot) | The original platform, still fully supported |
| Height / mass (model) | 1.75 m / 73.1 kg | — / 54.2 kg |
| Actuators | 44 torque-controlled | 18 (16 body joints, 2 gripper slides) |
| Degrees of freedom | 12 leg, 2 toe, 2 waist, 2 neck, 14 arm, 12 hand | 10 leg, 6 arm, 2 hand |
| Actuators by part | RobStride RS03 / RS04 / RS06, Dynamixel (neck, wrists), Actuonix PQ12-R tendon drives, air-driven toes | DRV8432 bridges behind the FPGA torque governor |
| Hands | Five fingers, six tendon drives per forearm | One-axis slide grippers |
| Compute | NVIDIA Jetson AGX Thor | NXP i.MX 8M Mini + Xilinx Zynq UltraScale+ + Coral Edge TPU |
| Observation width | 118 | 60 |
| Standing under shoves (sim) | No falls under Morty's full shoves, 8.0 cm worst capture-point margin | No falls, 5.7 cm worst margin |

Every joint, range, torque limit and actuator part is listed in [docs/robots.md](docs/robots.md),
generated from the models in [`models/`](models/README.md).

## Kestrel

Kestrel is designed in 3D Builds and printed in pieces that fit a 220 x 220 x 250 mm bed. Its
smooth, sculpted shells cover the head, chest, back, torso sides, hips, legs and arms; the
sim model in [`models/kestrel.xml`](models/kestrel.xml) takes every part's real geometry and mass
from that CAD model.

<table>
  <tr>
    <td align="center" width="33%"><img src="Images/kestrel-front.png" alt="Kestrel CAD model, front view"></td>
    <td align="center" width="33%"><img src="Images/kestrel-three-quarter.png" alt="Kestrel CAD model, three-quarter view with the shoulders and collarbones"></td>
    <td align="center" width="33%"><img src="Images/kestrel-back-hips.png" alt="Kestrel CAD model, back shell, hip band and hip caps"></td>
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

## Morty

Morty is the original biped: 16 body joints and two gripper slides, run by the i.MX 8M + Zynq
mainboard in [`mother/`](mother/readme.md). It shares the same tests, simulator and FPGA
governor as Kestrel. See [Morty's mainboard](#mortys-mainboard) below.

## How it works

A Physics-Informed Neural Network (PINN), a Dreamer world model and a reinforcement-learning
agent turn sensor readings into joint torques; ROS carries the sensors and commands, and an FPGA
torque governor clamps every command before it reaches a motor. Every width in the stack (60
observations and 18 torques for Morty, 118 and 42 for Kestrel) comes from the robot's model in
[`models/`](models/README.md), so `--robot kestrel` or `--robot morty` is the only switch.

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
- [Morty's mainboard](#mortys-mainboard)

## Control pipeline

```
sensors ──ROS──► rosnode.py ──observation frame──► tpu.py ──torques──► FPGA governor ──► motors
 (joints, IMU,    (match joints by name,            (Dreamer goals → CasADi     (clamp, slew limit,
  foot loads)      build the observation)            or RL actor / PINN)          watchdog; MGP over UART)
```

1. `rosnode.py` collects joint states (by name), IMU, foot loads and wrist force, and builds the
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
| `models/kestrel.xml`, `models/morty.xml` | MuJoCo models of both robots (joints, limits, sensors, masses) |
| `robots/` | Robot profiles read from the models, the observation layout, the MGP protocol and links |
| `sim/` | MuJoCo simulator with a capture-point standing balance controller for both robots |
| `tpu.py` | PINN, Dreamer, RL agent, CasADi refinement and the control server |
| `mother/Software_Firmware/rosnode.py` | ROS bridge between the robot and `tpu.py` |
| `main.py` | Bring-up: FPGA checks, systemd services, MicroPython, training, ROS |
| `fpga/` | Verilog: the MGP torque governor, UART, and the original CPU/FPGA/UART demo ([README](fpga/README.md)) |
| `mother/` | Morty's mainboard: `skidl` netlist, BOM, power budget, OS and boot plans |
| `tools/` | Generators (FPGA limits, docs tables, renders) and test stimulus |
| `tests/` | pytest suite: profiles, protocol, ROS bridge, server, simulator, RTL |
| `docs/robots.md` | Generated tables of both robots |
| `Images/` | Renders, CAD views and board diagrams used in this README |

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
python -m sim.run --robot kestrel --strong        # Morty's full shoves; Kestrel also grasps at 9 s
python -m sim.run --robot morty                   # Morty's shoves
python -m sim.run --robot morty --hard            # two shoves past the standing controller's limits
python -m sim.run --robot kestrel --governor      # every torque passes through the MGP governor
python -m sim.run --robot kestrel --record obs.npy  # save observations for training
```

The controller is a Python port of the Tulpa controllers in .RAV IDE: joint PD round the standing
pose (plus gravity compensation on Kestrel), steered by the capture point through the ankles and
hips. It stands; stepping to catch a larger shove is the next controller.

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
rosrun bipedal_control rosnode.py _robot:=kestrel _tpu_host:=127.0.0.1
```

`tpu.py` refuses a ROS node configured for the other robot. Leave out `--fpga` to use the
software governor. On Morty, `main.py --service NAME --micropython control_interface.py --ros`
starts the mainboard's services and control-interface script before the ROS bridge.

## Tests

```sh
python -m pytest
```

The suite checks that the profiles match MuJoCo's compiled models, that MGP packets and the
governor behave as specified (including Morty's limit table from the Tulpa port), that frames
survive split TCP reads, that the ROS bridge matches joints by name, that both robots stand
through their shoves (directly and through the governor), that the governor RTL matches the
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
  the capture-point margin. Morty's layout is the original 60 inputs.
- **`mgp.py`**: the MGP packet format and a bit-exact model of the FPGA governor.
- **`link.py`**: checked TCP frames between `rosnode.py` and `tpu.py`, and the governor link
  (serial FPGA or software model; zero torque on any fault).

### `tpu.py`

- **`BipedalHumanoidPINN`**: 512 → 512 → 256 → actuators, tanh output. With PYNQ and
  `$MORTY_BITSTREAM` set, the middle layer can be offloaded to the FPGA by DMA.
- **`DreamerModel`**: a GRU world model producing high-level goals, one per actuator.
- **`RLAgent`**: actor-critic; the actor sees the observation and Dreamer's goals side by side,
  and the critic scores state-action pairs with a one-step stability reward.
- **`physics_informed_loss`**: data loss plus control-effort, smoothness and balance terms.
- **`refine`**: CasADi/IPOPT keeps controls within limits while tracking Dreamer's goals; the
  solver is built once per robot.
- **`ControlServer`**: the loop between the ROS node and the governor.

### `rosnode.py`

Subscribes to `/joint_states`, `/hand_joint_states`, `/imu`, `/left_foot_force`,
`/right_foot_force` (or the original `/foot_force`), `/object_force` and `/cp_margin`; publishes
`/control_signals` and `/joint_commands`. See the module docstring for message types.

### `fpga/`

The MGP torque governor (`governor.v`, one generated wrapper per robot), an 8N1 UART with mid-bit
sampling (`uart_rx.v`, `uart_tx.v`), and the original CPU → UART → FPGA demo (`top_L.v`), whose
UART now runs on the new receiver and transmitter. Details in [fpga/README.md](fpga/README.md).

### `main.py`

Bring-up steps, each run only when asked for; see `python main.py --help`.

### `mortymb.py`

Defines Morty's mainboard components and connections with `skidl` and generates the KiCad
project, netlist, BOM and Gerbers. See [mother/readme.md](mother/readme.md).

## Tulpa versions

Both robots also run in Tulpa, HermiTech's own language, inside .RAV IDE
(`workspace/kestrel` and `workspace/morty` in the dotRAV_IDE repository), and in Tulpa-vane's
physics engine. The models in `models/` are the same files; MGP, the observation layout and the
balance controllers here follow the Tulpa versions, so recordings, packets and gains carry
across. See [models/README.md](models/README.md) for keeping the models in step.

## Morty's mainboard

Morty's mainboard fits a 7.5 x 2.5 inch tin: NXP i.MX 8M Mini Quad, Xilinx Zynq UltraScale+
MPSoC, 4 GB LPDDR4, 128 GB eMMC, Bosch BNO080 IMU, Intel 9260NGW Wi-Fi/Bluetooth, Google Coral
Edge TPU, TI DRV8432 motor drivers and a TI TPS65988 / ADP5054 power tree, about 32 W in all.
The netlist, BOM, power budget, decoupling scheme and OS and boot plans are in
[`mother/`](mother/readme.md). Kestrel runs the same control stack on a Jetson AGX Thor, with the
governor's limits generated for its 44 actuators.
