import pytest

import robots
from robots.observation import RobotState, layout_for


def test_kestrel_layout():
    lay = layout_for(robots.load("kestrel"), 73.12)
    assert lay.dim == 118 and len(set(lay.names())) == 118
    assert lay.names()[96:98] == ["left_foot.load", "right_foot.load"]
    assert lay.names()[-5:] == ["roll", "pitch", "gyro_x", "gyro_y", "cp_margin"]


def test_pack_values():
    p = robots.load("kestrel")
    lay = layout_for(p, 73.12)
    q = p.stand_pose()
    tau = [0.0] * p.n_actuators
    tau[0] = 0.5 * p.actuators[0].ctrl_hi            # half of left hip yaw's limit
    v = lay.pack(RobotState(q=q, dq=[1.0] * p.n_actuators, tau=tau, foot_force=(73.12 * 9.81, 0),
                            hand_force=(50, 0, 0), roll=0.1, pitch=-0.2, gyro=(1, 2, 3), margin=0.05))
    assert v[:32] == pytest.approx([0.0] * 32)       # every body joint at the standing pose
    assert v[32] == pytest.approx(0.1)
    assert v[64] == pytest.approx(0.5)
    assert v[96] == pytest.approx(1.0) and v[97] == 0
    assert v[-5:] == pytest.approx([0.1, -0.2, 0.1, 0.2, 0.5])
    with pytest.raises(ValueError):
        lay.pack(RobotState(q=[0.0], dq=[0.0], tau=[0.0]))
