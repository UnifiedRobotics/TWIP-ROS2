"""TM151 frame encode/decode round trip, resync after garbage and bad-CRC frames."""
import struct

from twip_state_estimator.tm151.protocol import (
    CMD_RAW_SENSOR,
    CMD_REQUEST,
    FrameParser,
    build_frame,
    build_request_frame,
    decode_object,
)


def _raw_frame(ts=1_000_000, gyro=(0.1, -0.2, 0.3), accel=(0.01, 0.02, 1.0), mag=(1.0, 2.0, 3.0)):
    return build_frame(CMD_RAW_SENSOR, struct.pack("<Ifffffffff", ts, *gyro, *accel, *mag))


def test_raw_roundtrip():
    frames = FrameParser().feed(_raw_frame())
    assert len(frames) == 1
    obj = decode_object(frames[0])
    assert obj["type"] == "raw"
    assert obj["t"] == 1.0
    assert [round(v, 6) for v in obj["gyro"]] == [0.1, -0.2, 0.3]
    assert [round(v, 6) for v in obj["accel"]] == [0.01, 0.02, 1.0]


def test_request_frame_is_parsed_as_request_for_target():
    (frame,) = FrameParser().feed(build_request_frame(CMD_RAW_SENSOR))
    assert frame.cmd == CMD_REQUEST
    assert frame.payload[0] == CMD_RAW_SENSOR


def test_resync_after_garbage_split_chunks_and_bad_crc():
    good1, good2 = _raw_frame(ts=1), _raw_frame(ts=2)
    bad = bytearray(_raw_frame(ts=99))
    bad[-1] ^= 0xFF  # corrupt the CRC
    stream = b"\x00\x01\xaa" + good1 + bytes(bad) + good2  # garbage, good, bad CRC, good

    parser = FrameParser()
    out = []
    for i in range(0, len(stream), 7):  # arbitrary chunking
        out += parser.feed(stream[i : i + 7])

    assert [decode_object(f)["t"] for f in out] == [1e-6, 2e-6]


def test_bad_frame_does_not_hide_following_good_frame_in_same_feed():
    bad = bytearray(_raw_frame(ts=5))
    bad[10] ^= 0xFF
    out = FrameParser().feed(bytes(bad) + _raw_frame(ts=6))
    assert [decode_object(f)["t"] for f in out] == [6e-6]
