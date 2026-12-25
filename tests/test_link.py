import socket
import threading

import pytest

import robots
from robots.link import (KIND_OBS, KIND_TORQUE, GovernorLink, pack_frame, recv_frame, send_frame)
from robots.mgp import F_CRC


def test_frames_survive_split_writes():
    a, b = socket.socketpair()
    data = pack_frame(KIND_OBS, [0.5] * 118)

    def dribble():
        for i in range(0, len(data), 7):             # deliver 7 bytes at a time
            a.sendall(data[i:i + 7])

    t = threading.Thread(target=dribble)
    t.start()
    kind, values = recv_frame(b, KIND_OBS, 118)
    t.join()
    assert kind == KIND_OBS and values == [0.5] * 118
    send_frame(a, KIND_TORQUE, [1.0, 2.0])
    with pytest.raises(ValueError):
        recv_frame(b, KIND_TORQUE, 35)
    a.close()
    with pytest.raises(ConnectionError):
        recv_frame(b)


def test_software_governor_link():
    p = robots.load("kestrel")
    link = GovernorLink(p)
    torques, flags = link.exchange([500.0] * p.n_actuators)
    assert torques == pytest.approx([a.ctrl_hi for a in p.actuators]) and flags
    assert link.stats()["backend"] == "software model"


def test_link_fault_gives_zero_torque():
    p = robots.load("kestrel")
    link = GovernorLink(p)
    link.model.process = lambda pkt: b"\x00" * link.mgp.rsp_len   # garbage from the "FPGA"
    torques, flags = link.exchange([10.0] * p.n_actuators)
    assert torques == [0.0] * p.n_actuators and flags == F_CRC and link.bad == 1
