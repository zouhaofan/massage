"""Offline checks for the read-only live-force display."""

import json
import socket
import time
import unittest

from PyQt5.QtCore import QCoreApplication

from src.display.force_telemetry import ForceTelemetryListener
from src.display.gui_display_model import GuiDisplayModel


class ForceTelemetryTests(unittest.TestCase):
    def setUp(self):
        self.listener = ForceTelemetryListener(port=0)
        self.sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def tearDown(self):
        self.sender.close()
        self.listener.close()

    def send(self, session, values, timestamp=None, source="controller_read"):
        payload = json.dumps({"version": 1, "session_id": session, "force": values,
                              "source": source, "press_n": -values[2],
                              "timestamp": time.time() if timestamp is None else timestamp}).encode()
        self.sender.sendto(payload, ("127.0.0.1", self.listener.port))

    def test_prefers_controller_press_for_the_current_session(self):
        self.send("old", [0, 0, -99, 0, 0, 0])
        self.send("current", [0, 0, -8, 0, 0, 0], source="state")
        self.send("current", [1, 2, -4.25, 0.1, -0.2, 0.3])
        self.assertEqual(self.listener.poll("current", True), 4.25)
        self.assertIsNone(self.listener.poll("new", True))

    def test_uses_state_during_continuous_servo_when_controller_read_stops(self):
        self.send("current", [0, 0, -4, 0, 0, 0])
        self.assertEqual(self.listener.poll("current", True), 4)
        self.listener._samples["controller_read"] = (4, time.monotonic() - 0.4)
        self.send("current", [0, 0, -8, 0, 0, 0], source="state")
        self.assertEqual(self.listener.poll("current", True), 8)

    def test_opposite_axis_force_is_not_displayed_as_press(self):
        self.send("current", [0, 0, 3.5, 0, 0, 0])
        self.assertEqual(self.listener.poll("current", True), -3.5)

    def test_invalid_stale_and_inactive_readings_are_hidden(self):
        self.send("current", [0, 0, float("nan"), 0, 0, 0])
        self.assertIsNone(self.listener.poll("current", True))
        self.send("current", [0, 0, -7, 0, 0, 0], timestamp=time.time() - 5)
        self.assertIsNone(self.listener.poll("current", True))
        self.send("current", [0, 0, -6, 0, 0, 0])
        self.assertEqual(self.listener.poll("current", True), 6)
        self.listener._samples["controller_read"] = (6, time.monotonic() - 2)
        self.assertIsNone(self.listener.poll("current", True))
        self.assertIsNone(self.listener.poll("current", False))

    def test_gui_shows_live_and_target_force_separately(self):
        app = QCoreApplication.instance() or QCoreApplication([])
        self.assertIsNotNone(app)
        model = GuiDisplayModel()
        model.update_massage_state({"session_id": "current", "status": "running", "force_target_n": 5})
        model.update_live_force(4.25)
        self.assertEqual(model.massageForceText, "5.0 N")
        self.assertEqual(model.massageLiveForceText, "4.25 N")
        model.update_live_force(None)
        self.assertEqual(model.massageLiveForceText, "-- N")
        model.update_live_force(4.25)
        model.update_massage_state({"session_id": "next", "status": "running", "force_target_n": 5})
        self.assertEqual(model.massageLiveForceText, "-- N")
        model.update_massage_state({"session_id": "current", "status": "stopped", "force_target_n": 5})
        self.assertEqual(model.massageLiveForceText, "-- N")
        model.update_live_force(4.25)
        self.assertEqual(model.massageLiveForceText, "-- N")
