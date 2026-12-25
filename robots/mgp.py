"""MGP: the byte format between the control computer and the FPGA torque governor.

The same protocol as the Tulpa port in .RAV IDE (Morty's ``fpga/protocol.rav``, archived in ``archive/morty/ravide-project/``),
widened from Morty's 18 actuators to any robot profile:

    command  (2N+3 B): 0xA5 | seq | N x int16 LE torque [0.01 N*m] | crc8(seq..data)
    response (2N+4 B): 0x5A | seq | N x int16 LE governed torque  | flags | crc8(seq..flags)

    flags: bit0 CRC error, bit1 torque clamped, bit2 slew limited, bit3 watchdog tripped

Morty (N = 18): 39-byte commands and 40-byte responses, byte-for-byte the Tulpa port's.
Kestrel (N = 44): 91-byte commands and 92-byte responses.

CRC-8 is polynomial 0x07, initial value 0, over every byte after the sync byte.
:class:`GovernorModel` is the bit-exact reference for ``fpga/governor.v``; the tests run
the RTL in Icarus Verilog against it.
"""

from __future__ import annotations

import struct
from typing import Dict, List, Optional, Sequence

from .profile import RobotProfile

SYNC_CMD = 0xA5
SYNC_RSP = 0x5A
SCALE = 100.0                   # counts per N*m (per N for slide joints)

F_CRC = 1
F_CLAMP = 2
F_SLEW = 4
F_WATCHDOG = 8
FLAG_NAMES = {F_CRC: "crc", F_CLAMP: "clamp", F_SLEW: "slew", F_WATCHDOG: "watchdog"}


def crc8(data: Sequence[int], crc: int = 0) -> int:
    for b in data:
        crc ^= b & 0xFF
        for _ in range(8):
            crc = ((crc << 1) ^ 0x07) & 0xFF if crc & 0x80 else (crc << 1) & 0xFF
    return crc


def _clamp_i16(v: int) -> int:
    return max(-32768, min(32767, v))


def flag_names(flags: int) -> List[str]:
    return [name for bit, name in FLAG_NAMES.items() if flags & bit]


class Mgp:
    """Encoder/decoder for one robot's MGP packets."""

    def __init__(self, profile: RobotProfile):
        self.profile = profile
        self.n = profile.n_actuators
        # Limits in counts. Morty's are symmetric; Kestrel's toes are not (-10 / +12 N*m).
        self.lo = [int(round(a.ctrl_lo * SCALE)) for a in profile.actuators]
        self.hi = [int(round(a.ctrl_hi * SCALE)) for a in profile.actuators]
        # Largest change per packet: one full limit (blocks bang-bang reversals).
        self.slew = [max(-l, h) for l, h in zip(self.lo, self.hi)]
        self.cmd_len = 2 * self.n + 3
        self.rsp_len = 2 * self.n + 4
        self._fmt = f"<{self.n}h"

    def encode_command(self, seq: int, torques: Sequence[float]) -> bytes:
        if len(torques) != self.n:
            raise ValueError(f"MGP: {self.profile.title} needs {self.n} torques, got {len(torques)}")
        counts = [_clamp_i16(int(round(float(t) * SCALE))) for t in torques]
        body = bytes([seq & 0xFF]) + struct.pack(self._fmt, *counts)
        return bytes([SYNC_CMD]) + body + bytes([crc8(body)])

    def decode_command(self, pkt: bytes) -> Optional[Dict]:
        if len(pkt) != self.cmd_len or pkt[0] != SYNC_CMD:
            return None
        body = pkt[1:-1]
        if crc8(body) != pkt[-1]:
            return None
        counts = list(struct.unpack(self._fmt, body[1:]))
        return {"seq": body[0], "counts": counts, "torques": [c / SCALE for c in counts]}

    def encode_response(self, seq: int, counts: Sequence[int], flags: int) -> bytes:
        body = bytes([seq & 0xFF]) + struct.pack(self._fmt, *counts) + bytes([flags & 0xFF])
        return bytes([SYNC_RSP]) + body + bytes([crc8(body)])

    def decode_response(self, pkt: bytes) -> Optional[Dict]:
        """Response bytes -> {seq, counts, torques (N*m), flags, names}; None if malformed."""
        if len(pkt) != self.rsp_len or pkt[0] != SYNC_RSP:
            return None
        body = pkt[1:-1]
        if crc8(body) != pkt[-1]:
            return None
        counts = list(struct.unpack(self._fmt, body[1:1 + 2 * self.n]))
        flags = body[-1]
        return {"seq": body[0], "counts": counts, "torques": [c / SCALE for c in counts],
                "flags": flags, "names": flag_names(flags)}


class GovernorModel:
    """Behavioural, bit-exact model of the FPGA governor datapath (fpga/governor.v)."""

    def __init__(self, mgp: Mgp):
        self.mgp = mgp
        self.prev = [0] * mgp.n
        self.tripped = False

    def trip(self) -> None:
        """What the watchdog does when commands stop: zero torque until the next good packet."""
        self.tripped = True
        self.prev = [0] * self.mgp.n

    def process(self, cmd: bytes) -> bytes:
        m = self.mgp
        flags = F_WATCHDOG if self.tripped else 0
        seq = cmd[1] if len(cmd) > 1 else 0
        decoded = m.decode_command(cmd)
        if decoded is None:
            flags |= F_CRC
        else:
            self.tripped = False
            out = []
            for i, v in enumerate(decoded["counts"]):
                if v > m.hi[i]:
                    v, flags = m.hi[i], flags | F_CLAMP
                if v < m.lo[i]:
                    v, flags = m.lo[i], flags | F_CLAMP
                d = v - self.prev[i]
                if d > m.slew[i]:
                    v, flags = self.prev[i] + m.slew[i], flags | F_SLEW
                if d < -m.slew[i]:
                    v, flags = self.prev[i] - m.slew[i], flags | F_SLEW
                out.append(v)
            self.prev = out
        return m.encode_response(seq, self.prev, flags)
