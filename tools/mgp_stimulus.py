"""MGP test packets for the governor RTL, and the responses robots.mgp.GovernorModel expects.

    python -m tools.mgp_stimulus --robot kestrel --out /tmp/stim.hex --expect /tmp/expect.hex

The packets cover in-range torques, torques past each limit (clamp), full-scale reversals
(slew), a packet with a bad CRC and a pause long enough to trip the watchdog.
"""

from __future__ import annotations

import argparse
import random
import sys
from typing import List, Tuple

import robots
from robots.mgp import GovernorModel, Mgp


def packets(name: str, count: int = 12, seed: int = 7) -> List[Tuple[bool, bytes]]:
    """[(pause_first, command bytes)]"""
    p = robots.load(name)
    m = Mgp(p)
    rng = random.Random(seed)
    out: List[Tuple[bool, bytes]] = []
    seq = 0

    def cmd(torques):
        nonlocal seq
        seq = (seq + 1) & 0xFF
        return m.encode_command(seq, torques)

    hi = [a.ctrl_hi for a in p.actuators]
    lo = [a.ctrl_lo for a in p.actuators]
    out.append((False, cmd([0.5 * h for h in hi])))                       # in range
    out.append((False, cmd([1.5 * h for h in hi])))                       # clamp high
    out.append((False, cmd([1.5 * l for l in lo])))                       # clamp low + slew
    out.append((False, cmd([h for h in hi])))                             # full reversal: slew
    bad = bytearray(cmd([0.1] * m.n))
    bad[-1] ^= 0x5A
    out.append((False, bytes(bad)))                                       # bad CRC
    for _ in range(count):
        out.append((False, cmd([rng.uniform(1.3 * l, 1.3 * h) for l, h in zip(lo, hi)])))
    out.append((True, cmd([0.25 * h for h in hi])))                       # after the watchdog
    out.append((False, cmd([-0.25 * h for h in hi])))
    return out


def expected(name: str, pkts: List[Tuple[bool, bytes]]) -> List[bytes]:
    gov = GovernorModel(Mgp(robots.load(name)))
    rsp = []
    for pause, c in pkts:
        if pause:
            gov.trip()
        rsp.append(gov.process(c))
    return rsp


def write_stimulus(path: str, pkts: List[Tuple[bool, bytes]]) -> None:
    with open(path, "w") as f:
        f.write(f"{len(pkts):04x}\n")
        for pause, c in pkts:
            f.write(f"{(0x8000 if pause else 0) | len(c):04x}\n")
            for b in c:
                f.write(f"{b:04x}\n")


def read_responses(path: str) -> List[bytes]:
    out, cur = [], bytearray()
    for line in open(path):
        line = line.strip()
        if line == "--":
            out.append(bytes(cur))
            cur = bytearray()
        elif line:
            cur.append(int(line, 16))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--robot", default=robots.DEFAULT_ROBOT, choices=robots.available())
    ap.add_argument("--out", required=True)
    ap.add_argument("--expect")
    a = ap.parse_args(argv)
    pk = packets(a.robot)
    write_stimulus(a.out, pk)
    if a.expect:
        with open(a.expect, "w") as f:
            for r in expected(a.robot, pk):
                f.write("".join(f"{b:02x}\n" for b in r) + "--\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
