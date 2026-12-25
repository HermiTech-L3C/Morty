import socket
import threading

import numpy as np
import pytest

import robots
import tpu
from robots.link import KIND_HELLO, KIND_OBS, KIND_TORQUE, recv_frame, send_frame


def test_refine_stays_in_bounds_and_matches_closed_form():
    g = np.linspace(-3, 3, 35)
    u = tpu.refine(g)
    assert u.shape == (35,) and np.all(np.abs(u) <= 1 + 1e-9)
    assert u == pytest.approx(np.clip(0.1 * g / 1.1, -1, 1), abs=1e-5)


needs_tf = pytest.mark.skipif(tpu.tf is None, reason="needs TensorFlow")


@needs_tf
@pytest.mark.parametrize("name,obs,act", [("kestrel", 118, 44), ("morty", 60, 18)])
def test_models_are_sized_by_the_profile(name, obs, act):
    p = robots.load(name)
    pinn, dreamer, agent, opt_p, opt_r = tpu.build_models(p, obs)
    x = np.zeros((4, obs), np.float32)
    assert pinn(x).shape == (4, act) and dreamer(x).shape == (4, act) and agent(x).shape == (4, act)
    hist = tpu.train(pinn, agent, opt_p, opt_r, np.random.default_rng(1).normal(0, .3, (8, obs)),
                     num_epochs=2, log_every=0)
    assert len(hist) == 2 and all(np.isfinite(hist[-1]))


@needs_tf
def test_server_round_trip():
    srv = tpu.ControlServer("morty")
    port = _free_port()
    t = threading.Thread(target=srv.serve, args=("127.0.0.1", port), daemon=True)
    t.start()
    for _ in range(50):
        try:
            c = socket.create_connection(("127.0.0.1", port), timeout=5)
            break
        except OSError:
            threading.Event().wait(0.1)
    send_frame(c, KIND_HELLO, [18, 60])
    for _ in range(3):
        send_frame(c, KIND_OBS, [0.0] * 60)
        _, torques = recv_frame(c, KIND_TORQUE, 18)
        lo, hi = robots.load("morty").torque_limits()
        assert all(l - 0.01 <= v <= h + 0.01 for v, l, h in zip(torques, lo, hi))
    c.close()
    t.join(timeout=10)
    assert srv.governor.stats()["packets"] == 3


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port
