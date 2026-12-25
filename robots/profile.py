"""Robot profiles read straight from the MuJoCo models in ``models/``.

A :class:`RobotProfile` is everything the control stack needs to know about one robot:
its actuators (in model order), their joints, ranges and torque limits, the standing pose,
the sensor layout and which joints are legs, arms, hands or toes. Profiles are parsed with
the standard library only, so the ROS node, the TPU server and the FPGA tools can use them
without MuJoCo installed. When MuJoCo is installed, :func:`mujoco_mass` gives the exact mass.

Both robots share one naming scheme (Kestrel keeps Morty's joint names wherever a joint exists
on both), so the same code serves Morty and Kestrel.
"""

from __future__ import annotations

import math
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(REPO_ROOT, "models")

# Sensor element tag -> values it produces.
_SENSOR_DIMS = {
    "framequat": 4, "gyro": 3, "accelerometer": 3, "framepos": 3, "framelinvel": 3,
    "frameangvel": 3, "velocimeter": 3, "force": 3, "torque": 3, "jointpos": 1, "jointvel": 1,
    "actuatorfrc": 1, "jointactuatorfrc": 1, "touch": 1, "actuatorpos": 1, "actuatorvel": 1,
    "subtreecom": 3, "subtreelinvel": 3, "magnetometer": 3,
}

_FINGERS = ("index", "middle", "ring", "little", "thumb", "grip")


@dataclass(frozen=True)
class Actuator:
    """One torque-controlled actuator and the joint it drives."""

    name: str                       # e.g. "left_knee_motor"
    joint: str                      # e.g. "left_knee"
    joint_type: str                 # "hinge" or "slide"
    ctrl_lo: float                  # N*m (hinge) or N (slide)
    ctrl_hi: float
    range_lo: float                 # rad (hinge) or m (slide)
    range_hi: float
    group: str                      # "leg", "toe", "waist", "neck", "arm" or "hand"
    hardware: str = ""              # actuator part on the real robot, if known

    @property
    def limit(self) -> float:
        """Largest torque magnitude in either direction."""
        return max(abs(self.ctrl_lo), abs(self.ctrl_hi))

    @property
    def unit(self) -> str:
        return "N" if self.joint_type == "slide" else "N*m"

    @property
    def side(self) -> str:
        if self.joint.startswith("left_"):
            return "left"
        if self.joint.startswith("right_"):
            return "right"
        return "centre"


@dataclass(frozen=True)
class Sensor:
    name: str
    kind: str
    dim: int
    offset: int                     # start index in MuJoCo's sensordata


@dataclass
class RobotProfile:
    name: str                       # "kestrel" or "morty"
    title: str                      # "Kestrel" or "Morty"
    model_path: str
    actuators: List[Actuator]
    sensors: List[Sensor]
    stand_qpos: List[float]
    joint_qpos_index: Dict[str, int]
    timestep: float
    summary: str = ""
    hardware_notes: Dict[str, str] = field(default_factory=dict)

    # ------------------------------------------------------------------ sizes
    @property
    def n_actuators(self) -> int:
        return len(self.actuators)

    @property
    def actuator_names(self) -> List[str]:
        return [a.name for a in self.actuators]

    @property
    def joint_names(self) -> List[str]:
        return [a.joint for a in self.actuators]

    def group(self, *groups: str) -> List[Actuator]:
        return [a for a in self.actuators if a.group in groups]

    def index(self, joint: str) -> int:
        for i, a in enumerate(self.actuators):
            if a.joint == joint or a.name == joint:
                return i
        raise KeyError(f"{self.title} has no joint or actuator {joint!r}")

    @property
    def body_actuators(self) -> List[Actuator]:
        """Every actuator except the hands (fingers, thumbs, grippers)."""
        return [a for a in self.actuators if a.group != "hand"]

    @property
    def hand_actuators(self) -> List[Actuator]:
        return [a for a in self.actuators if a.group == "hand"]

    @property
    def sensor_dim(self) -> int:
        return sum(s.dim for s in self.sensors)

    def sensor(self, name: str) -> Sensor:
        for s in self.sensors:
            if s.name == name:
                return s
        raise KeyError(f"{self.title} has no sensor {name!r}")

    def stand_pose(self) -> List[float]:
        """Joint angles of the 'stand' keyframe, in actuator order."""
        return [self.stand_qpos[self.joint_qpos_index[a.joint]] for a in self.actuators]

    @property
    def stand_height(self) -> float:
        return self.stand_qpos[2]

    def torque_limits(self) -> Tuple[List[float], List[float]]:
        return [a.ctrl_lo for a in self.actuators], [a.ctrl_hi for a in self.actuators]

    # ------------------------------------------------- normalised <-> physical
    def denormalize(self, action: Sequence[float]) -> List[float]:
        """Map actions in [-1, 1] to torques; each side of zero scales to its own limit."""
        if len(action) != self.n_actuators:
            raise ValueError(f"{self.title} needs {self.n_actuators} actions, got {len(action)}")
        out = []
        for a, u in zip(self.actuators, action):
            u = max(-1.0, min(1.0, float(u)))
            out.append(u * (a.ctrl_hi if u >= 0 else -a.ctrl_lo))
        return out

    def normalize(self, torques: Sequence[float]) -> List[float]:
        if len(torques) != self.n_actuators:
            raise ValueError(f"{self.title} needs {self.n_actuators} torques, got {len(torques)}")
        out = []
        for a, t in zip(self.actuators, torques):
            t = float(t)
            scale = a.ctrl_hi if t >= 0 else -a.ctrl_lo
            out.append(max(-1.0, min(1.0, t / scale if scale else 0.0)))
        return out

    def clamp_torques(self, torques: Sequence[float]) -> List[float]:
        return [max(a.ctrl_lo, min(a.ctrl_hi, float(t))) for a, t in zip(self.actuators, torques)]


# ---------------------------------------------------------------------- parsing
def _floats(text: Optional[str]) -> List[float]:
    return [float(v) for v in text.split()] if text else []


def _group_of(joint: str) -> str:
    j = joint.lower()
    if any(f in j for f in _FINGERS):
        return "hand"
    if "toe" in j:
        return "toe"
    if "waist" in j:
        return "waist"
    if "neck" in j:
        return "neck"
    if any(p in j for p in ("shrug", "shoulder", "elbow", "wrist")):
        return "arm"
    return "leg"


def _defaults(root: ET.Element) -> Tuple[Dict[str, str], Dict[str, str]]:
    """Top-level <default> joint and motor attributes (enough for both robots' models)."""
    joint, motor = {}, {}
    d = root.find("default")
    if d is not None:
        j = d.find("joint")
        if j is not None:
            joint = dict(j.attrib)
        m = d.find("motor")
        if m is not None:
            motor = dict(m.attrib)
    return joint, motor


def load_profile(path: str, hardware: Optional[Dict[str, str]] = None,
                 summary: str = "", notes: Optional[Dict[str, str]] = None) -> RobotProfile:
    tree = ET.parse(path)
    root = tree.getroot()
    name = root.get("model", os.path.splitext(os.path.basename(path))[0]).lower()
    compiler = root.find("compiler")
    degrees = compiler is None or compiler.get("angle", "degree") == "degree"
    option = root.find("option")
    timestep = float(option.get("timestep", "0.002")) if option is not None else 0.002
    jdef, _ = _defaults(root)

    # Joints in MuJoCo's order: depth-first over bodies, each body's own joints first.
    joints: Dict[str, Tuple[str, float, float]] = {}
    qpos_index: Dict[str, int] = {}
    q = 0

    def walk(body: ET.Element) -> None:
        nonlocal q
        for el in body:
            if el.tag == "freejoint" or (el.tag == "joint" and el.get("type") == "free"):
                qpos_index[el.get("name", "root")] = q
                q += 7
            elif el.tag == "joint":
                jtype = el.get("type", jdef.get("type", "hinge"))
                if jtype == "ball":
                    qpos_index[el.get("name")] = q
                    q += 4
                    continue
                rng = _floats(el.get("range", jdef.get("range")))
                lo, hi = (rng + [0.0, 0.0])[:2]
                if jtype == "hinge" and degrees:
                    lo, hi = math.radians(lo), math.radians(hi)
                joints[el.get("name")] = (jtype, lo, hi)
                qpos_index[el.get("name")] = q
                q += 1
        for el in body:
            if el.tag == "body":
                walk(el)

    world = root.find("worldbody")
    if world is None:
        raise ValueError(f"{path}: no <worldbody>")
    walk(world)

    actuators: List[Actuator] = []
    hardware = hardware or {}
    act_root = root.find("actuator")
    for el in list(act_root) if act_root is not None else []:
        if el.tag not in ("motor", "general"):
            raise ValueError(f"{path}: only torque motors are supported, found <{el.tag}>")
        jname = el.get("joint")
        jtype, lo, hi = joints[jname]
        crange = _floats(el.get("ctrlrange"))
        if len(crange) != 2:
            raise ValueError(f"{path}: actuator {el.get('name')} has no ctrlrange")
        gear = _floats(el.get("gear")) or [1.0]
        actuators.append(Actuator(
            name=el.get("name"), joint=jname, joint_type=jtype,
            ctrl_lo=crange[0] * gear[0], ctrl_hi=crange[1] * gear[0],
            range_lo=lo, range_hi=hi, group=_group_of(jname),
            hardware=_hardware_for(jname, hardware)))

    sensors: List[Sensor] = []
    off = 0
    s_root = root.find("sensor")
    for el in list(s_root) if s_root is not None else []:
        dim = _SENSOR_DIMS.get(el.tag)
        if dim is None:
            raise ValueError(f"{path}: unknown sensor type <{el.tag}>")
        sensors.append(Sensor(el.get("name", f"{el.tag}{len(sensors)}"), el.tag, dim, off))
        off += dim

    stand: List[float] = []
    kf = root.find("keyframe")
    if kf is not None:
        for key in kf.findall("key"):
            if key.get("name") == "stand":
                stand = _floats(key.get("qpos"))
    if len(stand) != q:
        raise ValueError(f"{path}: 'stand' keyframe has {len(stand)} values, model has nq={q}")

    return RobotProfile(name=name, title=name.capitalize(), model_path=os.path.abspath(path),
                        actuators=actuators, sensors=sensors, stand_qpos=stand,
                        joint_qpos_index=qpos_index, timestep=timestep, summary=summary,
                        hardware_notes=dict(notes or {}))


def _hardware_for(joint: str, table: Dict[str, str]) -> str:
    """Longest matching suffix rule wins ('shoulder_z' beats 'shoulder')."""
    best, best_len = "", -1
    for key, part in table.items():
        if key in joint and len(key) > best_len:
            best, best_len = part, len(key)
    return best


def mujoco_mass(profile: RobotProfile) -> Optional[float]:
    """Total mass from MuJoCo's compiled model, or None when MuJoCo isn't installed."""
    try:
        import mujoco  # noqa: WPS433
    except ImportError:
        return None
    m = mujoco.MjModel.from_xml_path(profile.model_path)
    return float(sum(m.body_mass))
