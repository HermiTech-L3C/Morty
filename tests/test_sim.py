import pytest

pytest.importorskip("mujoco")

from sim.run import run  # noqa: E402

quiet = lambda *a, **k: None  # noqa: E731


def test_kestrel_stands_through_full_shoves_and_grasps():
    r = run("kestrel", 15.0, strong=True, log=quiet)
    assert r.falls == 0 and r.min_margin > 0.03


def test_morty_stands_through_its_shoves():
    r = run("morty", 15.0, log=quiet)
    assert r.falls == 0 and r.min_margin > 0.02


@pytest.mark.parametrize("name", ["kestrel", "morty"])
def test_through_the_governor(name):
    r = run(name, 8.0, strong=True, governor=True, log=quiet)
    assert r.falls == 0 and "crc" not in r.governor_flags and "clamp" not in r.governor_flags


def test_recorded_observations_have_the_layout_width():
    r = run("kestrel", 1.0, record=True, log=quiet)
    assert r.observations.shape == (250, 118)


def test_kestrel_support_ends_at_the_rear_sole_with_both_toes_lifted():
    import mujoco
    import robots
    from sim.balance import Balance
    p = robots.load("kestrel")
    m = mujoco.MjModel.from_xml_path(p.model_path)
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    ctl = Balance(p, m)
    mujoco.mj_forward(m, d)
    flat = ctl.sense(d).margin
    for side in ("left", "right"):                   # bend both toes up, off the ground
        d.qpos[m.jnt_qposadr[m.joint(f"{side}_toe").id]] = -0.3
    d.qpos[2] += 0.05
    mujoco.mj_forward(m, d)
    lifted = ctl.sense(d).margin
    assert lifted < flat                             # the box no longer reaches the toe tips
