"""Capture-point standing balance for Kestrel and Morty, on MuJoCo.

A Python port of the Tulpa controllers in .RAV IDE (``workspace/kestrel/lib/kestrel.rav`` and
``workspace/morty/lib/{robot,balance}.rav``), so this repository can run, test and record both
robots without the IDE:

    joint PD round the 'stand' pose, plus (Kestrel) gravity and Coriolis compensation,
    steered by the capture point: ankle pitch and roll, and hip roll in the frontal plane.

It only stands. Stepping to catch a larger shove is the next controller.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from robots import RobotProfile
from robots.observation import RobotState


@dataclass(frozen=True)
class BalanceConfig:
    control_dt: float               # s per control tick
    foot_half_len: float            # m
    foot_half_wid: float
    foot_x_offset: float            # sole centre ahead of the ankle
    ankle_pitch: float              # rad per metre of capture-point error
    ankle_roll: float
    hip_roll: float
    gravity_comp: bool
    max_offset: float = 0.35        # rad, clamp on any balance correction
    contact_n: float = 5.0          # N before a foot counts as loaded
    # Kestrel's hinged toes: with both toes bent up past toe_lifted (rad) and unloaded, the
    # support box ends at the front of the rear sole (heel_front, m ahead of the ankle).
    heel_front: Optional[float] = None
    toe_lifted: float = -0.09


CONFIGS: Dict[str, BalanceConfig] = {
    # 250 Hz, light gains plus gravity compensation (kestrel.rav).
    "kestrel": BalanceConfig(0.004, 0.13, 0.065, 0.04, 3.0, -4.0, 3.0, True, heel_front=0.112),
    # 100 Hz, stiff gains, no compensation (Morty's balance.rav).
    "morty": BalanceConfig(0.01, 0.11, 0.06, 0.03, 4.0, -5.0, 2.0, False),
}


def gains(robot: str, joint: str) -> Tuple[float, float]:
    """Joint-space [kp N*m/rad, kd N*m*s/rad] by joint family, as in the Tulpa ports."""
    j = joint
    if robot == "kestrel":
        if any(f in j for f in ("index", "middle", "ring", "little", "thumb")):
            return 0.5, 0.01
        if "shoulder_z" in j or "elbow" in j:
            return 6.0, 0.12
        if "shoulder" in j:
            return 30.0, 0.8
        # collarbone shrug: lifts the whole arm, about 6 N*m to hold it level
        if "shrug" in j:
            return 120.0, 4.0
        if "waist" in j:
            return 150.0, 6.0
        if "ankle" in j:
            return 300.0, 12.0
        if "toe" in j:
            return 8.0, 0.1
        # neck and wrists: small Dynamixel servos turning light links
        if "neck" in j:
            return 8.0, 0.2
        if "wrist" in j:
            return 3.0, 0.05
        return 400.0, 15.0
    # Morty
    if "grip" in j:
        return 20.0, 1.0
    if "shoulder" in j or "elbow" in j:
        return 150.0, 8.0
    if "knee" in j:
        return 450.0, 22.0
    if "ankle" in j:
        return 380.0, 18.0
    return 400.0, 20.0


def rpy(qt: Sequence[float]) -> Tuple[float, float, float]:
    w, x, y, z = qt
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return roll, pitch, yaw


@dataclass
class Sense:
    t: float
    q: np.ndarray
    dq: np.ndarray
    tau: np.ndarray
    roll: float
    pitch: float
    gyro: np.ndarray
    com: np.ndarray
    err: Tuple[float, float]
    margin: float
    foot_force: Tuple[float, float]
    hand_force: np.ndarray
    fallen: bool

    def state(self) -> RobotState:
        return RobotState(q=self.q, dq=self.dq, tau=self.tau, foot_force=self.foot_force,
                          hand_force=self.hand_force, roll=self.roll, pitch=self.pitch,
                          gyro=self.gyro, margin=self.margin)


class Balance:
    """Capture-point standing balance for one robot profile on one MuJoCo model."""

    def __init__(self, profile: RobotProfile, model, cfg: Optional[BalanceConfig] = None):
        import mujoco
        self.mj = mujoco
        self.p = profile
        self.m = model
        self.cfg = cfg or CONFIGS[profile.name]
        n = profile.n_actuators
        self.qadr = np.array([model.jnt_qposadr[model.actuator_trnid[i, 0]] for i in range(n)])
        self.vadr = np.array([model.jnt_dofadr[model.actuator_trnid[i, 0]] for i in range(n)])
        kp_kd = [gains(profile.name, a.joint) for a in profile.actuators]
        self.kp = np.array([g[0] for g in kp_kd])
        self.kd = np.array([g[1] for g in kp_kd])
        self.lo = np.array([a.ctrl_lo for a in profile.actuators])
        self.hi = np.array([a.ctrl_hi for a in profile.actuators])
        self.q_ref = np.array(profile.stand_pose())
        self.stiffness = 1.0
        self.names = profile.joint_names
        self._ankle_y = np.array([j.endswith("ankle_y") for j in self.names])
        self._ankle_x = np.array([j.endswith("ankle_x") for j in self.names])
        self._hip_x = np.array([j.endswith("hip_x") for j in self.names])
        body = lambda name: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)  # noqa: E731
        self.pelvis = body("pelvis")
        self.feet = (body("left_foot"), body("right_foot"))
        self._toes = tuple(self.names.index(f"{side}_toe") if f"{side}_toe" in self.names else None
                           for side in ("left", "right"))
        self._sens = {s.name: s for s in profile.sensors}

    # ---------------------------------------------------------------- sensing
    def _s(self, d, name: str) -> np.ndarray:
        s = self._sens[name]
        return d.sensordata[s.offset:s.offset + s.dim]

    def sense(self, d) -> Sense:
        mj, c = self.mj, self.cfg
        mj.mj_subtreeVel(self.m, d)
        q = d.qpos[self.qadr].copy()
        dq = d.qvel[self.vadr].copy()
        tau = d.actuator_force.copy()
        roll, pitch, _ = rpy(d.qpos[3:7])
        com = d.subtree_com[self.pelvis].copy()
        com_vel = d.subtree_linvel[self.pelvis].copy()
        lf, rf = d.xpos[self.feet[0]], d.xpos[self.feet[1]]
        sole_back = c.foot_x_offset - c.foot_half_len
        sole_front = c.foot_x_offset + c.foot_half_len
        if c.heel_front is not None and None not in self._toes:
            toe_f = (float(self._s(d, "left_toe_touch")[0]), float(self._s(d, "right_toe_touch")[0]))
            lifted = all(q[i] < c.toe_lifted and f < c.contact_n for i, f in zip(self._toes, toe_f))
            if lifted:
                sole_front = c.heel_front
        centre = ((lf[0] + rf[0]) / 2 + (sole_front + sole_back) / 2, (lf[1] + rf[1]) / 2)
        z = max(0.3, com[2])
        w = math.sqrt(9.81 / z)
        xi = (com[0] + com_vel[0] / w, com[1] + com_vel[1] / w)
        half_x = (sole_front - sole_back) / 2
        half_y = abs(lf[1] - rf[1]) / 2 + c.foot_half_wid
        margin = min(half_x - abs(xi[0] - centre[0]), half_y - abs(xi[1] - centre[1]))
        fl = float(self._s(d, "left_toe_touch")[0] + self._s(d, "left_heel_touch")[0])
        fr = float(self._s(d, "right_toe_touch")[0] + self._s(d, "right_heel_touch")[0])
        fallen = com[2] < 0.55 or abs(roll) > 0.9 or abs(pitch) > 0.9
        return Sense(t=float(d.time), q=q, dq=dq, tau=tau, roll=roll, pitch=pitch,
                     gyro=self._s(d, "imu_gyro").copy(), com=com,
                     err=(xi[0] - centre[0], xi[1] - centre[1]), margin=float(margin),
                     foot_force=(fl, fr), hand_force=self._s(d, "right_hand_force").copy(),
                     fallen=bool(fallen))

    # ---------------------------------------------------------------- control
    def offsets(self, s: Sense) -> np.ndarray:
        c = self.cfg
        off = np.zeros(len(self.names))
        off[self._ankle_y] = c.ankle_pitch * s.err[0]
        off[self._ankle_x] = c.ankle_roll * s.err[1]
        off[self._hip_x] = c.hip_roll * s.err[1]
        return np.clip(off, -c.max_offset, c.max_offset)

    def torques(self, s: Sense, d, residual: Optional[Sequence[float]] = None) -> np.ndarray:
        target = self.q_ref + self.offsets(s)
        if residual is not None:
            target = target + np.asarray(residual)
        t = self.stiffness * (self.kp * (target - s.q) - self.kd * s.dq)
        if self.cfg.gravity_comp:
            t = t + self.stiffness * d.qfrc_bias[self.vadr]
        return np.clip(t, self.lo, self.hi)

    def limp(self, s: Sense) -> np.ndarray:
        """Damping only, for a fallen robot: no stored energy, no flailing."""
        return np.clip(-0.5 * self.kd * s.dq, self.lo, self.hi)

    def set_grip(self, close: float) -> None:
        """0 open, 1 closed: fingers curl toward the far end of their range (both hands)."""
        c = max(0.0, min(1.0, close))
        stand = self.p.stand_pose()
        for i, a in enumerate(self.p.actuators):
            if a.group != "hand":
                continue
            far = a.range_lo if abs(a.range_lo) > abs(a.range_hi) else a.range_hi
            j = a.joint
            if j.endswith("thumb_swing"):
                curl = self.p.actuators[self.p.index(a.side + "_index")]
                sign = -1.0 if abs(curl.range_lo) > abs(curl.range_hi) else 1.0
                self.q_ref[i] = sign * 1.0 * c
            elif j.endswith("_thumb"):
                self.q_ref[i] = 0.6 * far * c
            elif j.endswith("grip"):
                self.q_ref[i] = stand[i] + far * c
            else:
                self.q_ref[i] = 0.8 * far * c
