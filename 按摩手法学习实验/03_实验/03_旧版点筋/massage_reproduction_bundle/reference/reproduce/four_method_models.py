"""DMP-constrained joint-reference optimization; no hardware interfaces."""
from __future__ import annotations

import numpy as np
from scipy.linalg import expm
from scipy.optimize import least_squares, minimize

import run_experiment as previous

models, wave = previous.models, previous.wave


def state_operators(t, alpha=25.0, beta=6.25):
    t = np.asarray(t, float)
    dt = float(t[1] - t[0])
    if not np.allclose(np.diff(t), dt) or t[0] != 0:
        raise ValueError("Uniform normalized grid starting at zero required")
    generator = np.array([[0., 1., 0., 0.], [-alpha*beta, -alpha, 1., 0.],
                          [0., 0., 0., 1.], [0., 0., 0., 0.]])
    propagator = expm(generator*dt)
    transition = propagator[:2, :2]
    left = propagator[:2, 2] - propagator[:2, 3]/dt
    right = propagator[:2, 3]/dt
    response = np.zeros((2, len(t), len(t)))
    homogeneous = np.zeros((2, len(t), 2))
    homogeneous[:, 0, :] = np.eye(2)
    state, fundamental = np.zeros((2, len(t))), np.eye(2)
    for j in range(len(t)-1):
        state = transition @ state
        state[:, j] += left
        state[:, j+1] += right
        response[:, j+1, :] = state
        fundamental = transition @ fundamental
        homogeneous[:, j+1, :] = fundamental
    return response, homogeneous


def initialize(reference, velocity, t, hidden=4, seed=20260909):
    reference, velocity = np.asarray(reference), np.asarray(velocity)
    goal, initial_force = float(reference[-1]), float(reference[0])
    forcing = np.gradient(velocity, t, edge_order=2) - 25*(6.25*(goal-reference)-velocity)
    center, scale = float(forcing.mean()), max(float(forcing.std()), 1.)
    phase = np.exp(-4*np.asarray(t))
    x = (phase-phase.mean())/phase.std()
    target, restarts = (forcing-center)/scale, []
    for i in range(3):
        initial = np.random.default_rng(seed+i).normal(0, .4, 3*hidden+1)
        result = least_squares(lambda p: models.neural_output(p, x, hidden)[0]-target,
                               initial, jac=lambda p: models.neural_output(p, x, hidden)[1],
                               method="lm", x_scale="jac", max_nfev=30000,
                               ftol=1e-9, xtol=1e-9, gtol=1e-8)
        restarts.append((float(np.mean(result.fun**2)), result))
    eligible = [(loss, fit) for loss, fit in restarts if fit.success]
    if not eligible:
        raise RuntimeError("No converged BPNN forcing initializer")
    _, chosen = min(eligible, key=lambda item: item[0])
    return {"parameters": chosen.x.tolist(), "hidden": hidden, "forcing_center": center,
            "forcing_scale": scale, "phase_center": float(phase.mean()),
            "phase_scale": float(phase.std()), "initial_force_N": initial_force,
            "goal_force_N": goal, "initial_velocity": 0., "alpha": 25., "beta": 6.25,
            "canonical_alpha": 4., "reference_force": reference.tolist(),
            "reference_slope": velocity.tolist(), "restarts": [
                {"loss": loss, "success": bool(fit.success), "nfev": int(fit.nfev)}
                for loss, fit in restarts]}


def reconstruct(state, t, parameters=None, jacobian=False):
    parameters = np.asarray(state["parameters"] if parameters is None else parameters)
    response, homogeneous = state_operators(t, state["alpha"], state["beta"])
    phase = np.exp(-state["canonical_alpha"]*np.asarray(t))
    x = (phase-state["phase_center"])/state["phase_scale"]
    network, jac = models.neural_output(parameters, x, state["hidden"])
    forcing = network*state["forcing_scale"]+state["forcing_center"]
    initial = np.array([state["initial_force_N"]-state["goal_force_N"], state["initial_velocity"]])
    curve = homogeneous @ initial + response @ forcing
    curve[0] += state["goal_force_N"]
    if jacobian:
        return curve, response @ (jac*state["forcing_scale"])
    return curve


def make_objective(state, curves, t, waveform_weight, ridge):
    curves, t = np.asarray(curves), np.asarray(t)
    response, homogeneous = state_operators(t)
    initial_parameters = np.asarray(state["parameters"])
    initial = np.array([state["initial_force_N"]-state["goal_force_N"], 0.])
    base = homogeneous @ initial
    base[0] += state["goal_force_N"]
    phase = np.exp(-4*t)
    x = (phase-state["phase_center"])/state["phase_scale"]
    slopes = np.gradient(curves, t, axis=1, edge_order=2)
    force_scale = max(float(np.median(curves.std(axis=1))), 1.)
    slope_scale = max(float(np.sqrt(np.mean(slopes**2))), 1.)
    targets, n = curves/force_scale, len(t)
    zero = np.zeros((n, n))
    self_costs = np.array([wave.soft_dp((y[:, None]-y[None, :])**2, .05,
                         int(round(.1*(n-1))), zero)[0] for y in targets])

    def objective(parameters):
        network, network_jac = models.neural_output(parameters, x, state["hidden"])
        force = network*state["forcing_scale"]+state["forcing_center"]
        output = base+response @ force
        jac = response @ (network_jac*state["forcing_scale"])
        error, slope_error = output[0]-curves, output[1]-slopes
        value = np.mean(error**2)/force_scale**2 + .25*np.mean(slope_error**2)/slope_scale**2
        gradient = jac[0].T @ (2*error.mean(axis=0)/n/force_scale**2)
        gradient += jac[1].T @ (.5*slope_error.mean(axis=0)/n/slope_scale**2)
        if waveform_weight:
            shape, timing, gs, gt = wave.shape_time_value_gradient(output[0]/force_scale,
                                            targets, self_costs=self_costs)
            value += waveform_weight*.5*(shape+timing)
            gradient += waveform_weight*.5*jac[0].T @ (gs+gt)/force_scale
        delta = parameters-initial_parameters
        value += ridge*np.mean(delta**2)
        gradient += 2*ridge*delta/len(delta)
        return float(value), gradient

    return objective, {"force_scale_N": force_scale, "slope_scale": slope_scale}


def fit_output(initializer, curves, t, waveform_weight, ridge):
    objective, scales = make_objective(initializer, curves, t, waveform_weight, ridge)
    initial = np.asarray(initializer["parameters"])
    initial_loss = objective(initial)[0]
    trace = []
    fit = minimize(objective, initial, method="L-BFGS-B", jac=True,
                   callback=lambda p: trace.append(objective(p)[0]),
                   options={"maxiter": 600, "ftol": 1e-10, "gtol": 1e-6, "maxls": 30})
    state = {**initializer, "parameters": fit.x.tolist(), "initializer_parameters": initial.tolist(),
             "waveform_weight": waveform_weight, "ridge": ridge, **scales,
             "success": bool(fit.success), "status": int(fit.status), "message": str(fit.message),
             "iterations": int(fit.nit), "evaluations": int(fit.nfev),
             "initial_loss": initial_loss, "final_loss": float(fit.fun), "trace": trace,
             "parameter_count": len(fit.x), "free_output_correction": False}
    curve, slope = reconstruct(state, t)
    return curve, slope, state
