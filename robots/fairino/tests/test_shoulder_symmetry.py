import unittest
from collections import deque

import numpy as np

from shoulder_symmetry import stable_result, symmetry_measure


class ShoulderMeasurementTests(unittest.TestCase):
    def seated_pose(self, left_y, right_y):
        points = np.zeros((17, 3), dtype=float)
        points[[5, 6, 11, 12]] = [
            (400, left_y, 0.95), (240, right_y, 0.95),
            (380, 290, 0.95), (260, 290, 0.95),
        ]
        return points

    def test_signed_vertical_difference_in_seated_mode(self):
        for left_y, right_y in ((120, 144), (144, 120), (132, 132)):
            with self.subTest(left_y=left_y, right_y=right_y):
                measurement, error = symmetry_measure(self.seated_pose(left_y, right_y), seated=True)
                self.assertIsNone(error)
                self.assertEqual(measurement["offset_px"], right_y - left_y)
                self.assertAlmostEqual(measurement["ratio"], (right_y - left_y) / np.hypot(160, right_y - left_y))
                start, end = measurement["body_axis_2d"]
                self.assertEqual(start[0], end[0])

    def test_side_lying_and_seated_modes_use_distinct_axes(self):
        upright = self.seated_pose(120, 144)
        side_lying = upright.copy()
        side_lying[:, 0] = upright[:, 1]
        side_lying[:, 1] = 600 - upright[:, 0]
        self.assertIsNone(symmetry_measure(upright)[0])
        self.assertIsNone(symmetry_measure(side_lying, seated=True)[0])
        measurement, error = symmetry_measure(side_lying)
        self.assertIsNone(error)
        self.assertEqual(measurement["offset_px"], 24.0)

    def test_seated_measurement_waits_for_confident_hips(self):
        points = self.seated_pose(130, 144)
        points[11, 2] = 0.2
        self.assertIsNone(symmetry_measure(points, seated=True)[0])


class StableResultTests(unittest.TestCase):
    def test_thirty_fps_can_lock_after_one_second(self):
        history = deque()
        for index in range(30):
            history.append((index / 30.0, 0.08))
            self.assertIsNone(stable_result(history, 0.05, 20))
        history.append((1.0, 0.08))
        self.assertAlmostEqual(stable_result(history, 0.05, 20), 0.08)

    def test_old_samples_do_not_force_a_new_result(self):
        history = deque((index / 30.0, 0.08) for index in range(40))
        for index in range(40, 80):
            history.append((index / 30.0, -0.08))
        self.assertAlmostEqual(stable_result(history, 0.05, 20), -0.08)


if __name__ == "__main__":
    unittest.main()
