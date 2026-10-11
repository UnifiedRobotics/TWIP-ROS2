"""EasyProtocol parser for the SYD Dynamics TransducerM TM151/TM171 IMU.

Adapted from ~/Projects/imu_lin_vel/tm151_protocol.py (frame layout and object decoding
unchanged; the plotting-oriented VelocityEstimator was dropped, the Kalman filter node does
that job).

Frame layout (little-endian throughout), from the TM3xx User Guide (protocol section):

    0xAA 0x55 | LEN (1B) | PAYLOAD (LEN bytes) | CRC (2B, little-endian)

PAYLOAD = 4-byte "payload information" header (object id / from / to) + payload content.
CRC is Modbus-style CRC16 computed over LEN byte + PAYLOAD (i.e. everything between the
0xAA 0x55 sync bytes and the CRC field).
"""
import struct
from dataclasses import dataclass
from typing import Optional

SYNC0 = 0xAA
SYNC1 = 0x55

# Object identifiers (decimal), per the TM3xx protocol spec.
CMD_REQUEST = 12
CMD_STATUS = 22
CMD_QUATERNION = 32
CMD_EULER = 34
CMD_RPY = 35
CMD_GRAVITY = 36
CMD_RAW_SENSOR = 41

HOST_ID = 2       # fixed host address per the protocol spec
BROADCAST_ID = 0

# Per the TM3xx datasheet: 1 g = 9.8158 m/s^2. Raw accelerometer objects are in g.
GRAVITY_MS2 = 9.8158


def crc16_modbus(data: bytes) -> int:
    crc = 0xFFFF
    for byte in data:
        crc ^= byte
        for _ in range(8):
            if crc & 1:
                crc = (crc >> 1) ^ 0xA001
            else:
                crc >>= 1
    return crc & 0xFFFF


@dataclass
class Frame:
    cmd: int
    from_id: int
    to_id: int
    payload: bytes


def decode_payload_info(info: int):
    cmd = info & 0x7F
    # bits 7-9 are reserved
    from_id = (info >> 10) & 0x7FF
    to_id = (info >> 21) & 0x7FF
    return cmd, from_id, to_id


def build_frame(cmd: int, content: bytes, from_id: int = 0, to_id: int = HOST_ID) -> bytes:
    """Encode one frame carrying `content` for object `cmd` (the inverse of FrameParser)."""
    info = cmd | (0 << 7) | (from_id << 10) | (to_id << 21)
    payload = struct.pack("<I", info) + content
    length = len(payload)
    crc = crc16_modbus(bytes([length]) + payload)
    return bytes([SYNC0, SYNC1, length]) + payload + struct.pack("<H", crc)


class FrameParser:
    """Feed raw bytes in; get back complete, CRC-verified Frame objects."""

    def __init__(self):
        self._buf = bytearray()

    def feed(self, data: bytes):
        self._buf.extend(data)
        frames = []
        while True:
            frame = self._try_extract()
            if frame is None:
                break
            frames.append(frame)
        return frames

    def _try_extract(self) -> Optional[Frame]:
        # Loop rather than return None on a bad frame: a CRC failure only drops the sync
        # bytes, and the buffer may already hold complete good frames after it.
        while True:
            buf = self._buf
            sync_idx = -1
            for i in range(len(buf) - 1):
                if buf[i] == SYNC0 and buf[i + 1] == SYNC1:
                    sync_idx = i
                    break
            if sync_idx == -1:
                # Keep at most the last byte in case it's the start of a sync word.
                if len(buf) > 1:
                    del buf[: len(buf) - 1]
                return None
            if sync_idx > 0:
                del buf[:sync_idx]

            if len(buf) < 3:
                return None  # need the length byte

            length = buf[2]
            total_len = 3 + length + 2  # sync(2) + len(1) + payload(length) + crc(2)
            if len(buf) < total_len:
                return None  # wait for more data

            payload = bytes(buf[3 : 3 + length])
            crc_bytes = buf[3 + length : total_len]
            received_crc = crc_bytes[0] | (crc_bytes[1] << 8)
            computed_crc = crc16_modbus(bytes([length]) + payload)

            if received_crc != computed_crc or length < 4:
                del buf[:2]  # bad frame: drop the sync bytes and resync
                continue

            del buf[:total_len]

            info = struct.unpack_from("<I", payload, 0)[0]
            cmd, from_id, to_id = decode_payload_info(info)
            return Frame(cmd=cmd, from_id=from_id, to_id=to_id, payload=payload[4:])


def build_request_frame(target_cmd: int, from_id: int = HOST_ID, to_id: int = BROADCAST_ID) -> bytes:
    """Build a 'Request' packet (CMD 12) asking the device to send one instance of the
    object identified by `target_cmd`. Useful when an object isn't part of the device's
    auto-streamed output profile.
    """
    return build_frame(CMD_REQUEST, bytes([target_cmd, 0, 0, 0]), from_id=from_id, to_id=to_id)


def decode_object(frame: Frame) -> Optional[dict]:
    """Decode a Frame's payload content into a labeled dict, or None if unknown/short."""
    p = frame.payload

    if frame.cmd == CMD_QUATERNION and len(p) >= 20:
        ts, q1, q2, q3, q4 = struct.unpack_from("<Iffff", p, 0)
        return {"type": "quaternion", "t": ts / 1e6, "q": (q1, q2, q3, q4)}

    if frame.cmd == CMD_RPY and len(p) >= 16:
        ts, roll, pitch, yaw = struct.unpack_from("<Ifff", p, 0)
        return {"type": "rpy", "t": ts / 1e6, "roll": roll, "pitch": pitch, "yaw": yaw}

    if frame.cmd == CMD_EULER and len(p) >= 16:
        ts, psi, theta, phi = struct.unpack_from("<Ifff", p, 0)
        return {"type": "euler", "t": ts / 1e6, "psi": psi, "theta": theta, "phi": phi}

    if frame.cmd == CMD_GRAVITY and len(p) >= 16:
        ts, gx, gy, gz = struct.unpack_from("<Ifff", p, 0)
        return {"type": "gravity", "t": ts / 1e6, "g": (gx, gy, gz)}

    if frame.cmd == CMD_RAW_SENSOR and len(p) >= 40:
        ts, gx, gy, gz, ax, ay, az, mx, my, mz = struct.unpack_from("<Ifffffffff", p, 0)
        return {
            "type": "raw",
            "t": ts / 1e6,
            "gyro": (gx, gy, gz),    # rad/s
            "accel": (ax, ay, az),   # g
            "mag": (mx, my, mz),
        }

    if frame.cmd == CMD_STATUS and len(p) >= 10:
        ts, temp, rate = struct.unpack_from("<IfH", p, 0)
        return {"type": "status", "t": ts / 1e6, "temperature": temp, "update_rate_hz": rate}

    return None
