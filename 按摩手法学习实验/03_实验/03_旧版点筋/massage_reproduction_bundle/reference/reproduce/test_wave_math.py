import itertools
import unittest

import numpy as np
from scipy.special import logsumexp

import wave_math as w


def numerical_gradient(function, x, epsilon=1e-5):
    result = np.zeros_like(x)
    for index in np.ndindex(x.shape):
        lo, hi = x.copy(), x.copy()
        lo[index] -= epsilon
        hi[index] += epsilon
        result[index] = (function(hi) - function(lo)) / (2 * epsilon)
    return result


class WaveMathTest(unittest.TestCase):
    def test_softdp_matches_enumerated_paths_and_gradient(self):
        d = np.array([[.1, .8, .4], [.7, .3, .5], [.4, .6, .2]])
        paths = []
        def visit(i, j, path):
            path = path + [(i, j)]
            if (i, j) == (2, 2):
                paths.append(path)
            for di, dj in ((1, 0), (0, 1), (1, 1)):
                if i + di < 3 and j + dj < 3:
                    visit(i + di, j + dj, path)
        visit(0, 0, [])
        costs = np.array([sum(d[i, j] for i, j in p) for p in paths])
        probabilities = np.exp(-costs / .3 - logsumexp(-costs / .3))
        expected_e = np.zeros_like(d)
        for prob, path in zip(probabilities, paths):
            for i, j in path:
                expected_e[i, j] += prob
        value, e, _ = w.soft_dp(d, .3, 3, np.zeros_like(d))
        self.assertAlmostEqual(value, -.3 * logsumexp(-costs / .3), places=11)
        np.testing.assert_allclose(e, expected_e, atol=1e-11)

    def test_hessian_vector_product(self):
        rng = np.random.default_rng(11)
        d = rng.uniform(.1, 1, (5, 5))
        direction = rng.normal(size=(5, 5))
        _, _, hv = w.soft_dp(d, .2, 2, direction)
        epsilon = 1e-5
        ep = w.soft_dp(d + epsilon * direction, .2, 2, np.zeros_like(d))[1]
        em = w.soft_dp(d - epsilon * direction, .2, 2, np.zeros_like(d))[1]
        np.testing.assert_allclose(hv, (ep - em) / (2 * epsilon), atol=1e-7, rtol=1e-5)

    def test_shape_and_timing_gradients(self):
        p = np.array([.1, .8, 1.2, .4, .2, .1])
        target = np.array([[.0, .5, 1., .8, .3, .2], [.2, .7, 1.1, .2, .1, .0]])
        shape, timing, gs, gt = w.shape_time_value_gradient(p, target, gamma=.2, band_fraction=.4)
        for component, gradient in ((0, gs), (1, gt)):
            numerical = numerical_gradient(lambda x: w.shape_time_value_gradient(x, target, .2, .4)[component], p)
            np.testing.assert_allclose(gradient, numerical, atol=1e-6, rtol=1e-4)
        self.assertGreater(shape, 0)
        self.assertGreater(timing, 0)
        identical = w.shape_time_value_gradient(p, p[None, :], .2, .4)
        self.assertAlmostEqual(identical[0], 0.0, places=12)
        np.testing.assert_allclose(identical[2], 0, atol=1e-10)

    def test_derivative_kernel_psd_and_consistency(self):
        t = np.linspace(0, 1, 31)
        q, length = .07, .12
        k = w.derivative_kernel(t, t, length, q)
        np.testing.assert_allclose(k, k.T, atol=1e-12)
        self.assertGreater(np.linalg.eigvalsh(k).min(), -1e-10)
        mean = np.column_stack((3 + np.sin(2 * np.pi * t), q * 2 * np.pi * np.cos(2 * np.pi * t)))
        covariance = np.tile(np.eye(2) * .01, (len(t), 1, 1))
        f, slope, state = w.fit_derivative_kmp(t, mean, covariance, q, length, .001, 1)
        self.assertLess(np.sqrt(np.mean((f - mean[:, 0])**2)), .01)
        h = 1e-6
        numerical = (w.query_derivative_kmp(t + h, state)[0] - w.query_derivative_kmp(t - h, state)[0]) / (2 * h)
        np.testing.assert_allclose(slope, numerical, atol=1e-6)

    def test_registration_preserves_amplitudes_order_and_band(self):
        t = np.linspace(0, 1, 101)
        curves = np.array([np.sin(np.pi * t)**2,
                           np.sin(np.pi * t**1.15)**2,
                           np.sin(np.pi * t**.9)**2])
        aligned, state = w.register_curves(curves, t, ['a', 'b', 'c'])
        maps = np.asarray(state['time_maps'])
        self.assertTrue(np.all(np.diff(maps, axis=1) > 0))
        self.assertLessEqual(np.max(abs(maps - t)), .1 + 1e-9)
        np.testing.assert_allclose(aligned[:, [0, -1]], curves[:, [0, -1]], atol=1e-12)
        self.assertGreaterEqual(aligned.min(), curves.min() - 1e-12)
        self.assertLessEqual(aligned.max(), curves.max() + 1e-12)

    def test_kernel_basis_derivative(self):
        t = np.linspace(0, 1, 101)
        basis, derivative = w.kernel_basis(t, .1)
        numerical = np.gradient(basis, t, axis=0, edge_order=2)
        self.assertLess(np.max(abs(numerical[3:-3] - derivative[3:-3])), .15)


if __name__ == '__main__':
    unittest.main()
