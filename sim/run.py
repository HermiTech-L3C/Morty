"""Run Kestrel or Morty standing under shoves in MuJoCo, headless.

    python -m sim.run --robot kestrel --seconds 15            # 70% of Morty's shoves
    python -m sim.run --robot kestrel --seconds 15 --strong   # Morty's full shoves
    python -m sim.run --robot morty --seconds 15 --hard       # Morty plus two harder shoves
    python -m sim.run --robot morty --governor                # torques pass through the MGP governor
    python -m sim.run --robot kestrel --record obs.npy        # save observations for tpu.py training

The same scenarios as the Tulpa runs in .RAV IDE. Prints falls and the worst capture-point
margin; exits non-zero if the robot fell and --expect-no-falls was given.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np

import robots
from robots.mgp import GovernorModel, Mgp, flag_names
from robots.observation import layout_for
from sim.balance import Balance

# [time s, force N (x, y, z), duration s] on the pelvis
MORTY_PUSHES = [(2.0, (90.0, 0.0, 0.0), 0.2), (4.5, (0.0, -130.0, 0.0), 0.2),
                (7.0, (-80.0, 60.0, 0.0), 0.2)]
HARD_EXTRA = [(10.0, (150.0, 0.0, 0.0), 0.2), (13.0, (0.0, 220.0, 0.0), 0.2)]


def pushes_for(robot: str, strong: bool = False, hard: bool = False) -> List[Tuple]:
    if robot == "kestrel" and not strong:
        base = [(t, tuple(0.7 * f for f in force), dur) for t, force, dur in MORTY_PUSHES]
    else:
        base = list(MORTY_PUSHES)
    return base + (HARD_EXTRA if hard else [])


def grip_at(t: float) -> float:
    """Kestrel's demo grasp: close from 9 s to 10.5 s, open from 12 s to 13.5 s."""
    if t < 9.0:
        return 0.0
    if t < 10.5:
        return (t - 9.0) / 1.5
    if t < 12.0:
        return 1.0
    if t < 13.5:
        return 1.0 - (t - 12.0) / 1.5
    return 0.0


@dataclass
class RunResult:
    robot: str
    seconds: float
    falls: int
    min_margin: float
    wall: float
    governor_flags: dict = field(default_factory=dict)
    observations: Optional[np.ndarray] = None


def run(robot: str = robots.DEFAULT_ROBOT, seconds: float = 15.0, strong: bool = False,
        hard: bool = False, governor: bool = False, record: bool = False,
        grasp: Optional[bool] = None, log=print) -> RunResult:
    import mujoco

    profile = robots.load(robot)
    m = mujoco.MjModel.from_xml_path(profile.model_path)
    d = mujoco.MjData(m)
    ctl = Balance(profile, m)
    substeps = max(1, int(round(ctl.cfg.control_dt / m.opt.timestep)))
    dt = substeps * m.opt.timestep
    pushes = pushes_for(robot, strong, hard)
    grasp = (robot == "kestrel") if grasp is None else grasp
    layout = layout_for(profile, float(sum(m.body_mass)))

    mgp = Mgp(profile) if governor else None
    gov = GovernorModel(mgp) if governor else None
    flags_seen: dict = {}
    seq = 0

    def reset() -> None:
        mujoco.mj_resetDataKeyframe(m, d, 0)
        mujoco.mj_forward(m, d)

    reset()
    log(f"{profile.title}: {profile.n_actuators} actuators, {len(profile.sensors)} sensors, "
        f"{sum(m.body_mass):.1f} kg, control {1 / dt:.0f} Hz"
        + (", via the MGP governor" if governor else ""))

    falls, fallen_at, elapsed, min_margin = 0, None, 0.0, 1.0
    push_end = None
    obs: List[List[float]] = []
    t0 = time.time()
    for k in range(int(round(seconds / dt))):
        s = ctl.sense(d)
        tt = elapsed + s.t
        for when, force, dur in pushes:
            if abs(tt - when) < dt / 2:
                d.xfrc_applied[ctl.pelvis, :3] = force
                push_end = s.t + dur
                log(f"t={tt:5.2f}s  push {list(force)} N")
        if push_end is not None and s.t >= push_end:
            d.xfrc_applied[ctl.pelvis, :3] = 0.0
            push_end = None
        if s.fallen and fallen_at is None:
            falls += 1
            fallen_at = s.t
            log(f"t={tt:5.2f}s  FALL (margin {s.margin * 100:.1f} cm)")
        if fallen_at is not None and s.t - fallen_at > 1.0:
            elapsed += s.t
            reset()
            fallen_at = None
            continue
        if grasp and profile.hand_actuators:
            ctl.set_grip(grip_at(tt))
        cmd = ctl.limp(s) if fallen_at is not None else ctl.torques(s, d)
        if gov is not None:
            seq = (seq + 1) & 0xFF
            rsp = mgp.decode_response(gov.process(mgp.encode_command(seq, cmd)))
            for name in rsp["names"]:
                flags_seen[name] = flags_seen.get(name, 0) + 1
            cmd = np.array(rsp["torques"])
        d.ctrl[:] = cmd
        if record:
            obs.append(layout.pack(s.state()))
        for _ in range(substeps):
            mujoco.mj_step(m, d)
        if fallen_at is None:
            min_margin = min(min_margin, s.margin)
    elapsed += d.time
    wall = time.time() - t0
    log(f"simulated {elapsed:.2f} s in {wall:.2f} s wall ({elapsed / max(wall, 1e-9):.1f}x real time)")
    log(f"falls: {falls}   worst capture-point margin: {min_margin * 100:.1f} cm"
        + (f"   governor flags: {flags_seen}" if governor else ""))
    return RunResult(robot, elapsed, falls, min_margin, wall, flags_seen,
                     np.asarray(obs, dtype=np.float32) if record else None)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", default=robots.DEFAULT_ROBOT, choices=robots.available())
    ap.add_argument("--seconds", type=float, default=15.0)
    ap.add_argument("--strong", action="store_true", help="Kestrel: Morty's full-size shoves")
    ap.add_argument("--hard", action="store_true", help="add two shoves beyond the baseline's limits")
    ap.add_argument("--governor", action="store_true", help="pass torques through the MGP governor model")
    ap.add_argument("--no-grasp", action="store_true", help="Kestrel: keep the hands open")
    ap.add_argument("--record", metavar="FILE.npy", help="save every tick's observation vector")
    ap.add_argument("--expect-no-falls", action="store_true")
    a = ap.parse_args(argv)
    r = run(a.robot, a.seconds, a.strong, a.hard, a.governor, record=bool(a.record),
            grasp=False if a.no_grasp else None)
    if a.record:
        np.save(a.record, r.observations)
        print(f"saved {r.observations.shape[0]} x {r.observations.shape[1]} observations to {a.record}")
    return 1 if (a.expect_no_falls and r.falls) else 0


if __name__ == "__main__":
    sys.exit(main())
