"""Read-only, session-scoped force samples from the FAIRINO execution process."""

import json
import math
import socket
import time


class ForceTelemetryListener:
    def __init__(self, host="127.0.0.1", port=45823, stale_after_s=1.0):
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            self.socket.bind((host, int(port)))
            self.socket.setblocking(False)
        except OSError:
            self.socket.close()
            raise
        self.port = self.socket.getsockname()[1]
        self.stale_after_s = float(stale_after_s)
        self._session_id = None
        self._samples = {}

    def poll(self, session_id, active):
        """Prefer a controller read; use the same sensor's ROS state during servo motion."""
        if session_id != self._session_id:
            self._session_id = session_id
            self._samples.clear()
        while True:
            try:
                payload, _ = self.socket.recvfrom(4096)
            except BlockingIOError:
                break
            except OSError:
                break
            if not active or not session_id:
                continue
            try:
                message = json.loads(payload.decode("utf-8"))
                if message.get("session_id") != session_id:
                    continue
                source = message.get("source")
                if source not in {"controller_read", "state"}:
                    continue
                sent_at = float(message["timestamp"])
                age_s = time.time() - sent_at
                if not math.isfinite(sent_at) or age_s > self.stale_after_s or age_s < -0.5:
                    continue
                values = [float(value) for value in message["force"]]
                if len(values) != 6 or not all(math.isfinite(value) for value in values):
                    continue
                if max(abs(value) for value in values[:3]) > 1000 or max(abs(value) for value in values[3:]) > 1000:
                    continue
                press_n = float(message["press_n"])
                if not math.isfinite(press_n) or abs(press_n) > 1000:
                    continue
            except (UnicodeDecodeError, ValueError, TypeError, KeyError, json.JSONDecodeError):
                continue
            self._samples[source] = (press_n, time.monotonic())
        if not active or not session_id:
            self._samples.clear()
            return None
        now = time.monotonic()
        controller = self._samples.get("controller_read")
        if controller is not None and now - controller[1] <= min(0.3, self.stale_after_s):
            return controller[0]
        state = self._samples.get("state")
        if state is not None and now - state[1] <= self.stale_after_s:
            return state[0]
        return None

    def close(self):
        self.socket.close()
