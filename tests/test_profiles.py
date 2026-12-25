import math

import pytest

import robots


def test_both_robots_available_kestrel_first():
    assert robots.available() == ["kestrel", "morty"]
    assert robots.DEFAULT_ROBOT == "kestrel"


def test_kestrel_profile():
    k = robots.load("kestrel")
    assert k.n_actuators == 42
    assert {g: len(k.group(g)) for g in ("leg", "toe", "waist", "neck", "arm", "hand")} == \
        {"leg": 12, "toe": 2, "waist": 2, "neck": 2, "arm": 12, "hand": 12}
    assert k.stand_height == pytest.approx(0.9771)
    assert k.index("left_knee") == 3
    toe = k.actuators[k.index("left_toe")]
    assert (toe.ctrl_lo, toe.ctrl_hi) == (-10.0, 12.0)
    assert k.actuators[k.index("left_knee")].hardware.startswith("RobStride RS04")
    assert k.actuators[k.index("left_shoulder_z")].hardware == "RobStride RS06"
    assert k.actuators[k.index("left_hip_z")].hardware == "RobStride RS03"
    assert "PQ12" in k.actuators[k.index("right_thumb_swing")].hardware
    assert all(a.hardware for a in k.actuators)


def test_morty_profile():
    m = robots.load("morty")
    assert m.n_actuators == 18
    assert len(m.body_actuators) == 16 and [a.joint for a in m.hand_actuators] == ["left_grip", "right_grip"]
    assert m.actuators[m.index("left_grip")].unit == "N"
    assert m.stand_height == pytest.approx(0.93)


def test_shared_joint_names():
    """Kestrel keeps Morty's joint names wherever the joint exists on both robots."""
    k, m = robots.load("kestrel"), robots.load("morty")
    shared = set(m.joint_names) - {"left_grip", "right_grip"}
    assert shared <= set(k.joint_names)


@pytest.mark.parametrize("name", ["kestrel", "morty"])
def test_normalise_round_trip(name):
    p = robots.load(name)
    lo, hi = p.torque_limits()
    assert p.denormalize([1.0] * p.n_actuators) == pytest.approx(hi)
    assert p.denormalize([-1.0] * p.n_actuators) == pytest.approx(lo)
    t = [0.3 * h for h in hi]
    assert p.denormalize(p.normalize(t)) == pytest.approx(t)
    assert p.clamp_torques([1e6] * p.n_actuators) == pytest.approx(hi)
    with pytest.raises(ValueError):
        p.denormalize([0.0])


@pytest.mark.parametrize("name", ["kestrel", "morty"])
def test_profile_matches_mujoco(name):
    mujoco = pytest.importorskip("mujoco")
    import numpy as np
    p = robots.load(name)
    m = mujoco.MjModel.from_xml_path(p.model_path)
    assert m.nu == p.n_actuators and m.nsensordata == p.sensor_dim
    for i, a in enumerate(p.actuators):
        jid = m.actuator_trnid[i, 0]
        assert mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, jid) == a.joint
        assert m.jnt_qposadr[jid] == p.joint_qpos_index[a.joint]
        assert np.allclose(m.jnt_range[jid], [a.range_lo, a.range_hi])
        assert np.allclose(m.actuator_ctrlrange[i], [a.ctrl_lo, a.ctrl_hi])
    for i, s in enumerate(p.sensors):
        assert (m.sensor_adr[i], m.sensor_dim[i]) == (s.offset, s.dim)
    assert np.allclose(m.key_qpos[0], p.stand_qpos)


def test_masses():
    pytest.importorskip("mujoco")
    from robots.observation import NOMINAL_MASS
    for name in robots.available():
        assert robots.mujoco_mass(robots.load(name)) == pytest.approx(NOMINAL_MASS[name], abs=0.01)
