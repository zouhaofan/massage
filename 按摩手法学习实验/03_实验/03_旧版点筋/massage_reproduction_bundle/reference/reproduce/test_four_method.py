"""Numerical tests for the additional DMP-constrained method."""
import unittest

import numpy as np
from scipy.integrate import solve_ivp

import four_method_models as method


class FourMethodTest(unittest.TestCase):
    def setUp(self):
        self.t = np.linspace(0, 1, 21)
        self.state = {"parameters": [.3, -.6, .2, .4, .1, -.2, .3, -.1, .4, -.2, .1, .3, .05],
            "hidden": 4, "forcing_center": 100., "forcing_scale": 300.,
            "phase_center": float(np.exp(-4*self.t).mean()),
            "phase_scale": float(np.exp(-4*self.t).std()), "initial_force_N": 0.,
            "goal_force_N": .2, "initial_velocity": 0., "alpha": 25., "beta": 6.25,
            "canonical_alpha": 4.}

    def test_original_position_operator(self):
        response, homogeneous = method.state_operators(self.t)
        original_response, original_homogeneous = method.models.dmp_operators(self.t)
        np.testing.assert_allclose(response[0], original_response, atol=1e-13)
        np.testing.assert_allclose(homogeneous[0], original_homogeneous, atol=1e-13)

    def test_ode_state_and_velocity(self):
        response, homogeneous = method.state_operators(self.t)
        forcing = 12+8*np.sin(7*self.t)
        initial = np.array([1., -.2])
        predicted = homogeneous @ initial + response @ forcing
        numerical = solve_ivp(lambda x, y: [y[1], -25*6.25*y[0]-25*y[1]+np.interp(x, self.t, forcing)],
            [0, 1], initial, t_eval=self.t, rtol=1e-10, atol=1e-11, max_step=.002)
        np.testing.assert_allclose(predicted, numerical.y, atol=2e-6)

    def test_output_jacobian(self):
        parameters = np.asarray(self.state["parameters"])
        curve, jac = method.reconstruct(self.state, self.t, jacobian=True)
        eps = 1e-6
        for j in range(len(parameters)):
            delta = np.eye(len(parameters))[j]*eps
            numerical = (method.reconstruct(self.state, self.t, parameters+delta)
                         -method.reconstruct(self.state, self.t, parameters-delta))/(2*eps)
            np.testing.assert_allclose(jac[:, :, j], numerical, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(curve[:, 0], [0., 0.], atol=1e-12)

    def test_full_loss_gradient(self):
        curves = np.stack([3*np.sin(np.pi*self.t)**2, 3.2*np.sin(np.pi*self.t)**2])
        objective, _ = method.make_objective(self.state, curves, self.t, .25, .01)
        parameters = np.asarray(self.state["parameters"])+.03
        value, gradient = objective(parameters)
        self.assertTrue(np.isfinite(value))
        eps = 1e-6
        numerical = np.array([(objective(parameters+np.eye(len(parameters))[j]*eps)[0]
                    -objective(parameters-np.eye(len(parameters))[j]*eps)[0])/(2*eps)
                    for j in range(len(parameters))])
        np.testing.assert_allclose(gradient, numerical, rtol=2e-4, atol=2e-5)


if __name__ == "__main__":
    unittest.main()
