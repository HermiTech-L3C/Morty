import pytest

import robots
from robots.observation import RobotState, layout_for


def test_morty_keeps_the_original_60_inputs():
    lay = layout_for(robots.load("morty"), 54.2)
    assert lay.dim == 60 and len(lay.names()) == 60
    assert lay.names()[48:50] == ["left_foot.load", "right_foot.load"]
    assert lay.names()[50:52] == ["left_grip.pos", "right_grip.pos"]
    assert lay.names()[-5:] == ["roll", "pitch", "gyro_x", "gyro_y", "cp_margin"]


def test_kestrel_layout():
    lay = layout_for(robots.load("kestrel"), 73.12)
    assert lay.dim == 118 and len(set(lay.names())) == 118


def test_pack_values():
    p = robots.load("morty")
    lay = layout_for(p, 54.2)
    q = p.stand_pose()
    q[p.index("left_grip")] = 0.025
    tau = [0.0] * p.n_actuators
    tau[0] = 75.0                                    # half of left hip roll's 150 N*m
    v = lay.pack(RobotState(q=q, dq=[1.0] * p.n_actuators, tau=tau, foot_force=(54.2 * 9.81, 0),
                            hand_force=(50, 0, 0), roll=0.1, pitch=-0.2, gyro=(1, 2, 3), margin=0.05))
    assert v[:16] == pytest.approx([0.0] * 16)
    assert v[16] == pytest.approx(0.1)
    assert v[32] == pytest.approx(0.5)
    assert v[48] == pytest.approx(1.0) and v[49] == 0
    assert v[50] == pytest.approx(1.0)               # gripper fully out
    assert v[52] == pytest.approx(1.0)
    assert v[-5:] == pytest.approx([0.1, -0.2, 0.1, 0.2, 0.5])
    with pytest.raises(ValueError):
        lay.pack(RobotState(q=[0.0], dq=[0.0], tau=[0.0]))
