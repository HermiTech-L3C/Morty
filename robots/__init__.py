"""HermiTech biped profiles: Kestrel (the full-size successor) and Morty (the original).

    >>> import robots
    >>> k = robots.load("kestrel")
    >>> k.n_actuators, k.title
    (35, 'Kestrel')

Everything in this repository that depends on the robot (the PINN / Dreamer / RL widths,
the ROS bridge, the FPGA governor's limits, the simulator) reads its sizes from here, so a
change to a model in ``models/`` flows through the whole stack.
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Dict, List

from .profile import MODELS_DIR, Actuator, RobotProfile, Sensor, load_profile, mujoco_mass

DEFAULT_ROBOT = "kestrel"

# Actuator parts on the real robots, matched by joint-name fragment (longest match wins).
KESTREL_HARDWARE: Dict[str, str] = {
    "hip_x": "RobStride RS04",
    "hip_y": "RobStride RS04",
    "knee": "RobStride RS04 (crank and push rod, 1:1)",
    "shoulder_y": "RobStride RS04",
    "shoulder_x": "RobStride RS04",
    "hip_z": "RobStride RS03",
    "waist": "RobStride RS03",
    "shrug": "RobStride RS03 (collarbone)",
    "waist_y": "RobStride RS03 (crank and push rod, about 1.8:1)",
    "neck_z": "Dynamixel XM540-W270-T",
    "neck_y": "Dynamixel XM430-W350-T",
    "wrist": "Dynamixel XM430-W350-T",
    "ankle": "2x RobStride RS03 (two-rod parallel linkage)",
    "shoulder_z": "RobStride RS06",
    "elbow": "RobStride RS06",
    "toe": "2x 20 mm air cylinder, one valve",
    "index": "Actuonix PQ12-R tendon drive",
    "middle": "Actuonix PQ12-R tendon drive",
    "ring": "Actuonix PQ12-R tendon drive",
    "little": "Actuonix PQ12-R tendon drive",
    "thumb": "Actuonix PQ12-R tendon drive",
}

MORTY_HARDWARE: Dict[str, str] = {
    "": "motor on a TI DRV8432 driver (mainboard)",
}

_SPECS = {
    "kestrel": dict(
        hardware=KESTREL_HARDWARE,
        summary=("Full-size biped from the 3D Builds CAD model: 1.75 m, 73.1 kg, 44 torque-"
                 "controlled actuators (RobStride RS03/RS04/RS06, Dynamixel at the neck and wrists), "
                 "a leaning waist, collarbone shrugs, five-finger hands on tendon "
                 "drives and an air-driven toe on each foot. Printed in pieces that fit a "
                 "220 x 220 x 250 mm bed."),
        notes={
            "compute": "NVIDIA Jetson AGX Thor",
            "actuator bus": "CAN (RobStride)",
            "hands": "five fingers, six Actuonix PQ12-R tendon drives per forearm",
            "toes": "hinged toe, two 20 mm air cylinders, compressor and 0.35 L tank in the chest",
            "print bed": "220 x 220 x 250 mm (Ender-3 class)",
        }),
    "morty": dict(
        hardware=MORTY_HARDWARE,
        summary=("The original HermiTech biped: 16 body joints (5 per leg, 3 per arm) and two "
                 "gripper slides, about 54 kg, run by the i.MX 8M + Zynq mainboard in mother/."),
        notes={
            "compute": "NXP i.MX 8M Mini + Xilinx Zynq UltraScale+ + Coral Edge TPU (mother/)",
            "actuator bus": "UART to the FPGA torque governor, DRV8432 bridges",
            "hands": "one-axis slide grippers",
        }),
}


def available() -> List[str]:
    """Robots with a model in models/, newest first."""
    names = sorted(f[:-4] for f in os.listdir(MODELS_DIR) if f.endswith(".xml"))
    return sorted(names, key=lambda n: (n != DEFAULT_ROBOT, n))


@lru_cache(maxsize=None)
def load(name: str = DEFAULT_ROBOT) -> RobotProfile:
    name = (name or DEFAULT_ROBOT).lower()
    path = os.path.join(MODELS_DIR, f"{name}.xml")
    if not os.path.exists(path):
        raise KeyError(f"no model for robot {name!r}; have {', '.join(available())}")
    spec = _SPECS.get(name, {})
    return load_profile(path, hardware=spec.get("hardware"), summary=spec.get("summary", ""),
                        notes=spec.get("notes"))


__all__ = ["Actuator", "RobotProfile", "Sensor", "DEFAULT_ROBOT", "available", "load",
           "load_profile", "mujoco_mass"]
