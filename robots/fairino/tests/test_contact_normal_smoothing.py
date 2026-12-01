import unittest

import numpy as np

from lasttime import _smooth_contact_normals, _smooth_unit_vectors


class ContactNormalSmoothingTests(unittest.TestCase):
    def test_live_depth_fit_does_not_reverse_contact_direction(self):
        # A live detect capture reproduced the regression at the final point.
        raw = [
            [0.455, -0.279, -0.845],
            [0.761, -0.116, -0.639],
            [0.546, 0.648, -0.532],
            [0.920, -0.388, -0.056],
            [0.747, -0.176, -0.642],
            [0.597, 0.252, -0.762],
            [0.928, -0.280, 0.246],
            [0.556, 0.284, 0.781],
            [0.478, -0.370, 0.796],
            [0.406, 0.913, -0.038],
        ]
        points = [[800.0, -484.0 + 48.0 * i, 99.0] for i in range(10)]
        camera = [-186.3, -454.7, 87.0]

        unguarded = _smooth_unit_vectors(raw)
        to_camera = np.asarray(camera) - np.asarray(points[-1])
        self.assertGreater(float(np.dot(unguarded[-1], to_camera)), 0.0)

        guarded = _smooth_contact_normals(raw, points, camera)
        np.testing.assert_allclose(guarded[-1], raw[-1])
        for direction, point in zip(guarded, points):
            to_camera = np.asarray(camera) - np.asarray(point)
            self.assertLess(float(np.dot(direction, to_camera)), 0.0)


if __name__ == "__main__":
    unittest.main()
