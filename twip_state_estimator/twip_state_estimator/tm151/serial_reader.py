"""Background serial-reading thread for the TM151.

Adapted from ~/Projects/imu_lin_vel/tm151_serial.py: same reader loop, but without the
interactive port picker (which called sys.exit) and with a stop-safe open.
"""
import threading
import time

import serial

from twip_state_estimator.tm151.protocol import FrameParser, build_request_frame, decode_object


class SerialReader(threading.Thread):
    """Reads TM151 frames from `port` and calls `on_object(obj)` for each decoded object.

    `on_object` is called from the reader thread; callbacks touching shared state must do
    their own locking.

    If `request_cmds` is given, the reader actively polls the device for those object types
    (via the protocol's Request command) at `request_hz`, instead of relying on the device's
    auto-streamed output profile already including them. (On the TM151 a request only re-sends the
    latest sample: it doesn't raise the measurement rate beyond the device's output rate.)

    Reads return as soon as any bytes are available, so each frame is handed on (and stamped by
    the caller) when it arrives rather than in batches.
    """

    def __init__(self, port, baud, on_object, request_cmds=None, request_hz=100.0, on_error=None):
        super().__init__(daemon=True)
        self.port = port
        self.baud = baud
        self.on_object = on_object
        self.on_error = on_error
        self.request_cmds = request_cmds or []
        self.request_interval = 1.0 / request_hz if (self.request_cmds and request_hz > 0) else None
        self.parser = FrameParser()
        self.stop_flag = threading.Event()
        self.ser = None

    def run(self):
        # Opened and closed within this thread so a concurrent stop() from another thread
        # can never race a close() against an in-flight read().
        try:
            self.ser = serial.Serial(self.port, self.baud, timeout=0.005)
            last_request = 0.0
            while not self.stop_flag.is_set():
                chunk = self.ser.read(self.ser.in_waiting or 1)
                if chunk:
                    for frame in self.parser.feed(chunk):
                        obj = decode_object(frame)
                        if obj is not None:
                            self.on_object(obj)

                if self.request_interval is not None:
                    now = time.monotonic()
                    if now - last_request >= self.request_interval:
                        for cmd in self.request_cmds:
                            self.ser.write(build_request_frame(cmd))
                        last_request = now
        except Exception as exc:  # serial.SerialException, OSError on unplug, ...
            if self.on_error is not None:
                self.on_error(exc)
            else:
                raise
        finally:
            if self.ser is not None:
                self.ser.close()

    def stop(self):
        self.stop_flag.set()
        self.join(timeout=2.0)
