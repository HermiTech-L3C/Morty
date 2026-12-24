"""Links between the parts of the control stack.

* :func:`send_frame` / :func:`recv_frame`: length-checked float32 frames between the ROS node
  and the TPU server over TCP. The first Morty code sent bare 240-byte blobs and read them with a
  single ``recv``, which can return part of a message; frames carry a header and are read whole.

      header: b"HTB1" | kind (u16 LE) | count (u16 LE)      payload: count x float32 LE

* :class:`GovernorLink`: the MGP link to the FPGA torque governor over a serial port, with the
  bit-exact software governor (:class:`robots.mgp.GovernorModel`) standing in when no FPGA is
  attached. On any link fault it returns zero torque, never the unchecked command.
"""

from __future__ import annotations

import logging
import socket
import struct
from typing import List, Optional, Sequence, Tuple

from .mgp import F_CRC, GovernorModel, Mgp, flag_names
from .profile import RobotProfile

log = logging.getLogger(__name__)

MAGIC = b"HTB1"
KIND_OBS = 1          # ROS node -> TPU: observation vector
KIND_TORQUE = 2       # TPU -> ROS node: governed torques, N*m in actuator order
KIND_HELLO = 3        # ROS node -> TPU on connect: [n_actuators, obs_dim]
_HDR = struct.Struct("<4sHH")


def recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError(f"connection closed after {len(buf)} of {n} bytes")
        buf.extend(chunk)
    return bytes(buf)


def pack_frame(kind: int, values: Sequence[float]) -> bytes:
    return _HDR.pack(MAGIC, kind, len(values)) + struct.pack(f"<{len(values)}f", *values)


def send_frame(sock: socket.socket, kind: int, values: Sequence[float]) -> None:
    sock.sendall(pack_frame(kind, values))


def recv_frame(sock: socket.socket, kind: Optional[int] = None,
               count: Optional[int] = None) -> Tuple[int, List[float]]:
    magic, k, n = _HDR.unpack(recv_exact(sock, _HDR.size))
    if magic != MAGIC:
        raise ValueError(f"bad frame magic {magic!r}")
    values = list(struct.unpack(f"<{n}f", recv_exact(sock, 4 * n)))
    if kind is not None and k != kind:
        raise ValueError(f"expected frame kind {kind}, got {k}")
    if count is not None and n != count:
        raise ValueError(f"expected {count} values, got {n}")
    return k, values


class GovernorLink:
    """Send torques (N*m) through the FPGA governor; get back what it lets through."""

    def __init__(self, profile: RobotProfile, port: Optional[str] = None, baud: int = 1_000_000,
                 timeout: float = 0.02):
        self.profile = profile
        self.mgp = Mgp(profile)
        self.seq = 0
        self.sent = 0
        self.bad = 0
        self.flags_seen: dict = {}
        self.serial = None
        self.model: Optional[GovernorModel] = None
        if port:
            import serial  # pyserial
            self.serial = serial.Serial(port, baud, timeout=timeout)
            self.backend = f"uart {port} @ {baud}"
        else:
            self.model = GovernorModel(self.mgp)
            self.backend = "software model"

    def exchange(self, torques: Sequence[float]) -> Tuple[List[float], int]:
        """Returns (governed torques, flags). Zero torque and the CRC flag on any fault."""
        self.seq = (self.seq + 1) & 0xFF
        pkt = self.mgp.encode_command(self.seq, torques)
        self.sent += 1
        if self.model is not None:
            raw = self.model.process(pkt)
        else:
            self.serial.reset_input_buffer()
            self.serial.write(pkt)
            raw = self.serial.read(self.mgp.rsp_len)
        rsp = self.mgp.decode_response(raw)
        if rsp is None or rsp["seq"] != self.seq:
            self.bad += 1
            log.warning("governor link fault (%d of %d packets); commanding zero torque",
                        self.bad, self.sent)
            return [0.0] * self.mgp.n, F_CRC
        for name in rsp["names"]:
            self.flags_seen[name] = self.flags_seen.get(name, 0) + 1
        return rsp["torques"], rsp["flags"]

    def stats(self) -> dict:
        return {"packets": self.sent, "bad": self.bad, "flags": dict(self.flags_seen),
                "backend": self.backend}

    def close(self) -> None:
        if self.serial is not None:
            self.serial.close()


__all__ = ["GovernorLink", "KIND_HELLO", "KIND_OBS", "KIND_TORQUE", "MAGIC", "flag_names",
           "pack_frame", "recv_exact", "recv_frame", "send_frame"]
