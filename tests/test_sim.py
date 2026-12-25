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
    assert r.observations.shape == (250, 112)
