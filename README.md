# Bipedal Humanoid Control System: Kestrel and Morty

___
![Kestrel (left) and Morty (right) in their standing pose, rendered from models/](Images/kestrel-and-morty.png)
___

HermiTech's biped control stack, for two robots that share one codebase:

- **Kestrel**, the full-size successor (default): 1.75 m, 73.1 kg, 44 torque-controlled actuators
  (RobStride RS03 / RS04 / RS06, Dynamixel at the neck and wrists), a leaning waist, collarbone shrugs, five-finger hands on tendon drives and an air-driven toe on
  each foot, made from the 3D Builds CAD model and printed in pieces that fit a 220 x 220 x 250 mm bed.
- **Morty**, the original: 16 body joints and two gripper slides, about 54 kg, run by the
  i.MX 8M + Zynq mainboard in [`mother/`](mother/readme.md). Morty stays a supported robot, with the
  same tests, simulator and FPGA governor as Kestrel.

A Physics-Informed Neural Network (PINN), a Dreamer world model and a reinforcement-learning
agent turn sensor readings into joint torques; ROS carries the sensors and commands, and an FPGA
torque governor clamps every command before it reaches a motor. Every width in the stack (60
observations and 18 torques for Morty, 118 and 42 for Kestrel) comes from the robot's model in
[`models/`](models/README.md), so `--robot kestrel` or `--robot morty` is the only switch.

| | Kestrel | Morty |
|---|---|---|
| Actuators | 44 | 18 |
| Mass (model) | 73.1 kg | 54.2 kg |
| Observation width | 118 | 60 |
| Compute | NVIDIA Jetson AGX Thor | NXP i.MX 8M Mini + Xilinx Zynq UltraScale+ + Coral Edge TPU |
| Hands | five fingers, six tendon drives per forearm | one-axis slide grippers |
| Standing under shoves (sim) | no falls under Morty's full shoves, 7.9 cm worst margin | no falls, 5.7 cm worst margin |

Every joint, range, torque limit and actuator part is listed in [docs/robots.md](docs/robots.md).

## Table of Contents
- [Pipeline](#pipeline)
- [Directory Structure](#directory-structure)
- [Setup](#setup)
- [Usage](#usage)
  - [Simulate](#simulate)
  - [Check the FPGA governor](#check-the-fpga-governor)
  - [Train](#train)
  - [Run on the robot](#run-on-the-robot)
- [Tests](#tests)
- [Detailed Descriptions](#detailed-descriptions)
- [Tulpa versions](#tulpa-versions)
- [Morty's mainboard](#mortys-mainboard)

## Pipeline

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

## Directory Structure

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

## Setup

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

## Detailed Descriptions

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
