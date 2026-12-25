import math

import pytest

import robots
from mother.Software_Firmware.rosnode import StateAssembler


def test_joints_are_matched_by_name():
    p = robots.load("kestrel")
    s = StateAssembler(p, 69.24)
    body = [a.joint for a in p.body_actuators]
    # publish in reverse order with an unknown joint mixed in
    names = list(reversed(body)) + ["camera_tilt"]
    assert s.update_joints(names, [0.1] * len(names), [0.2] * len(names), [0.3] * len(names)) == len(body)
    assert not s.ready()
    assert set(s.missing()) == {a.joint for a in p.hand_actuators}
    with pytest.raises(RuntimeError):
        s.observation()
    hands = [a.joint for a in p.hand_actuators]
    s.update_joints(hands, [0.0] * len(hands))
    assert s.ready()
    assert s.q[p.index("left_knee")] == 0.1 and s.tau[p.index("waist_z")] == 0.3
    assert len(s.observation()) == 112


def test_imu_roll_pitch():
    s = StateAssembler(robots.load("morty"), 54.2)
    half = math.radians(10) / 2
    s.update_imu((math.sin(half), 0.0, 0.0, math.cos(half)), (0.5, -0.5, 0.0))
    assert s.roll == pytest.approx(math.radians(10)) and s.pitch == pytest.approx(0.0)
    assert s.gyro == [0.5, -0.5, 0.0]
