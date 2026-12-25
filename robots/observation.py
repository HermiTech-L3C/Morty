"""The observation vector the PINN, Dreamer and RL agent read, for any robot profile.

Layout (all roughly unit scale), in this order:

    body joints   q - q_stand           one per non-hand actuator      [rad or m]
    body joints   0.1 * dq                                             [rad/s]
    body joints   tau / limit                                           [-]
    foot loads    F_left / (m g), F_right / (m g)                        2
    hands         finger or gripper position / its largest travel       one per hand actuator
    right wrist   force / 50 N                                           3
    attitude      roll, pitch [rad], 0.1 * gyro x, 0.1 * gyro y           4
    balance       10 * capture-point margin [m]                           1

Morty (archived in archive/morty/): 16 body joints and 2 grippers gave 60 features, the width the
original Morty PINN was built for and the same layout as its Tulpa port
(``archive/morty/ravide-project/lib/robot.rav``).
Kestrel: 32 body joints and 12 finger drives give 118 features.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from .profile import RobotProfile

G = 9.81
HAND_FORCE_SCALE = 50.0


@dataclass
class RobotState:
    """One control tick's worth of sensing, in actuator order (SI units)."""

    q: Sequence[float]
    dq: Sequence[float]
    tau: Sequence[float]
    foot_force: Sequence[float] = (0.0, 0.0)        # vertical load on the left, right sole [N]
    hand_force: Sequence[float] = (0.0, 0.0, 0.0)   # right wrist force [N]
    roll: float = 0.0
    pitch: float = 0.0
    gyro: Sequence[float] = (0.0, 0.0, 0.0)
    margin: float = 0.0                              # capture point to support edge [m]


@dataclass
class ObservationLayout:
    profile: RobotProfile
    mass: float
    q_ref: List[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.q_ref:
            self.q_ref = self.profile.stand_pose()
        acts = self.profile.actuators
        self.body_idx = [i for i, a in enumerate(acts) if a.group != "hand"]
        self.hand_idx = [i for i, a in enumerate(acts) if a.group == "hand"]
        self.hand_scale = []
        for i in self.hand_idx:
            a = acts[i]
            travel = max(abs(a.range_lo), abs(a.range_hi))
            self.hand_scale.append(1.0 / travel if travel else 1.0)

    @property
    def dim(self) -> int:
        return 3 * len(self.body_idx) + 2 + len(self.hand_idx) + 3 + 4 + 1

    def names(self) -> List[str]:
        acts = self.profile.actuators
        out = [f"{acts[i].joint}.q" for i in self.body_idx]
        out += [f"{acts[i].joint}.dq" for i in self.body_idx]
        out += [f"{acts[i].joint}.tau" for i in self.body_idx]
        out += ["left_foot.load", "right_foot.load"]
        out += [f"{acts[i].joint}.pos" for i in self.hand_idx]
        out += ["right_wrist.fx", "right_wrist.fy", "right_wrist.fz"]
        out += ["roll", "pitch", "gyro_x", "gyro_y", "cp_margin"]
        return out

    def pack(self, s: RobotState) -> List[float]:
        n = self.profile.n_actuators
        for label, v in (("q", s.q), ("dq", s.dq), ("tau", s.tau)):
            if len(v) != n:
                raise ValueError(f"{label} has {len(v)} values, {self.profile.title} has {n} actuators")
        acts = self.profile.actuators
        weight = self.mass * G
        v: List[float] = []
        v += [s.q[i] - self.q_ref[i] for i in self.body_idx]
        v += [0.1 * s.dq[i] for i in self.body_idx]
        v += [s.tau[i] / acts[i].ctrl_hi for i in self.body_idx]
        v += [s.foot_force[0] / weight, s.foot_force[1] / weight]
        v += [s.q[i] * k for i, k in zip(self.hand_idx, self.hand_scale)]
        v += [f / HAND_FORCE_SCALE for f in s.hand_force[:3]]
        v += [s.roll, s.pitch, 0.1 * s.gyro[0], 0.1 * s.gyro[1], 10.0 * s.margin]
        assert len(v) == self.dim
        return v


def layout_for(profile: RobotProfile, mass: Optional[float] = None) -> ObservationLayout:
    """The observation layout for a profile. Mass defaults to MuJoCo's, else the summary's."""
    if mass is None:
        from .profile import mujoco_mass
        mass = mujoco_mass(profile) or NOMINAL_MASS.get(profile.name, 60.0)
    return ObservationLayout(profile, mass)


# Masses from the models (MuJoCo's compiled totals), for when MuJoCo isn't installed.
NOMINAL_MASS: Dict[str, float] = {"kestrel": 73.12, "morty": 54.2}   # morty: the archived model
