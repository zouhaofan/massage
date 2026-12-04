import copy
import unittest

import numpy as np

from fixed_registration import align_to_template, fit_training_template, state_hash


class FixedRegistrationTest(unittest.TestCase):
    def setUp(self):
        self.t = np.linspace(0, 1, 51)
        self.curves = np.array([20*np.sin(np.pi*self.t**p)**2 for p in (.9, 1., 1.15)])
        self.ids = ["train_a", "train_b", "train_c"]
        self.template, self.aligned, self.registration = fit_training_template(self.curves, self.t, self.ids)

    def test_training_matches_previous_algorithm_exactly(self):
        again, _ = align_to_template(self.curves, self.t, self.ids, self.template)
        np.testing.assert_array_equal(again, self.aligned)

    def test_no_batch_dependency_or_template_mutation(self):
        original = copy.deepcopy(self.template)
        targets = np.array([self.curves[0]*1.1, self.curves[2]*.8])
        a, _ = align_to_template(targets, self.t, ["val_a", "val_b"], self.template)
        b, _ = align_to_template(targets[::-1], self.t, ["val_b", "val_a"], self.template)
        np.testing.assert_array_equal(a, b[::-1])
        changed = targets.copy()
        changed[1] = 100+np.arange(len(self.t))
        c, _ = align_to_template(changed, self.t, ["val_a", "val_b"], self.template)
        np.testing.assert_array_equal(c[0], a[0])
        self.assertEqual(original, self.template)
        self.assertEqual(state_hash(original), state_hash(self.template))
        self.assertEqual(self.template["fit_ids"], self.ids)

    def test_interpolation_endpoints_and_limits(self):
        targets = np.array([self.curves[0]*1.1, self.curves[2]*.8])
        aligned, state = align_to_template(targets, self.t, ["test_a", "test_b"], self.template)
        maps = np.asarray(state["time_maps"])
        self.assertTrue(np.all(np.diff(maps, axis=1) > 0))
        self.assertLessEqual(np.max(abs(maps-self.t)), .1+1e-9)
        np.testing.assert_array_equal(aligned[:, [0, -1]], targets[:, [0, -1]])
        for y, z, m in zip(targets, aligned, maps):
            np.testing.assert_array_equal(z, np.interp(m, self.t, y))
            self.assertGreaterEqual(z.min(), y.min())
            self.assertLessEqual(z.max(), y.max())

    def test_reference_identity_cannot_be_spoofed(self):
        with self.assertRaises(AssertionError):
            align_to_template(self.curves[:1]+3, self.t, [self.template["medoid_id"]], self.template)


if __name__ == "__main__":
    unittest.main()
