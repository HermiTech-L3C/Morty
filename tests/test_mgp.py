import os
import pytest

import robots
from robots.mgp import (F_CLAMP, F_CRC, F_SLEW, F_WATCHDOG, SYNC_CMD, SYNC_RSP, GovernorModel,
                        Mgp, crc8)


def test_crc8_check_value():
    # CRC-8 (poly 0x07, init 0): standard check value over "123456789"
    assert crc8(b"123456789") == 0xF4


def test_packet_sizes():
    assert (Mgp(robots.load("kestrel")).cmd_len, Mgp(robots.load("kestrel")).rsp_len) == (91, 92)


def test_archived_morty_limits_still_match_its_tulpa_port():
    """Morty's archived model gives the same limit table as its archived fpga/protocol.rav."""
    path = os.path.join(robots.profile.REPO_ROOT, "archive", "morty", "models", "morty.xml")
    m = Mgp(robots.load_profile(path))
    tulpa = [15000, 20000, 25000, 12000, 8000, 15000, 20000, 25000, 12000, 8000,
             6000, 6000, 4000, 6000, 6000, 4000, 3000, 3000]
    assert (m.cmd_len, m.rsp_len) == (39, 40)
    assert m.hi == tulpa and m.lo == [-v for v in tulpa] and m.slew == tulpa


@pytest.mark.parametrize("name", ["kestrel"])
def test_command_round_trip(name):
    m = Mgp(robots.load(name))
    t = [0.01 * i - 0.1 for i in range(m.n)]
    pkt = m.encode_command(7, t)
    assert pkt[0] == SYNC_CMD and len(pkt) == m.cmd_len
    d = m.decode_command(pkt)
    assert d["seq"] == 7 and d["torques"] == pytest.approx(t, abs=0.005)
    bad = bytearray(pkt)
    bad[5] ^= 1
    assert m.decode_command(bytes(bad)) is None


def test_governor_clamps_slews_and_trips():
    k = robots.load("kestrel")
    m = Mgp(k)
    gov = GovernorModel(m)
    toe = k.index("left_toe")
    t = [0.0] * m.n
    t[toe] = -50.0                                   # past the -10 N*m upward limit
    r = m.decode_response(gov.process(m.encode_command(1, t)))
    assert r["torques"][toe] == pytest.approx(-10.0) and r["flags"] & F_CLAMP
    t[toe] = 12.0                                    # reversal of 22 N*m > slew of 12
    r = m.decode_response(gov.process(m.encode_command(2, t)))
    assert r["torques"][toe] == pytest.approx(2.0) and r["flags"] & F_SLEW
    bad = bytearray(m.encode_command(3, t))
    bad[-1] ^= 0xFF
    raw = gov.process(bytes(bad))
    assert raw[0] == SYNC_RSP
    r = m.decode_response(raw)
    assert r["flags"] & F_CRC and r["torques"][toe] == pytest.approx(2.0)   # unchanged
    gov.trip()
    r = m.decode_response(gov.process(m.encode_command(4, [0.0] * m.n)))
    assert r["flags"] & F_WATCHDOG and all(v == 0 for v in r["torques"])
    r = m.decode_response(gov.process(m.encode_command(5, [0.0] * m.n)))
    assert r["flags"] == 0 and r["names"] == []


def test_wrong_width_is_refused():
    with pytest.raises(ValueError):
        Mgp(robots.load("kestrel")).encode_command(0, [0.0] * 35)
