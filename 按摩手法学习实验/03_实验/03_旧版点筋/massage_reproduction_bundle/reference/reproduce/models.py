"""Offline force-curve models; no hardware imports or control interfaces."""
from __future__ import annotations

import numpy as np
from scipy.interpolate import BSpline
from scipy.linalg import expm
from scipy.optimize import least_squares, minimize
from scipy.special import logsumexp, softmax


def local_linear(curves, t, bandwidth):
    y = np.asarray(curves, float).mean(axis=0)
    if bandwidth <= 0 or not np.isfinite(y).all():
        raise ValueError("Invalid LWR inputs")
    dx = t[None, :] - t[:, None]
    w = np.exp(-0.5 * (dx / bandwidth) ** 2)
    s0, s1, s2 = w.sum(1), (w * dx).sum(1), (w * dx**2).sum(1)
    v0, v1 = w @ y, (w * dx) @ y
    return (s2 * v0 - s1 * v1) / (s0 * s2 - s1**2)


def curve_scores(prediction, targets, t):
    p, y = np.asarray(prediction, float), np.atleast_2d(targets)
    if y.shape[1:] != p.shape or not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError("Invalid scoring inputs")
    pc, yc = p - p.mean(), y - y.mean(axis=1, keepdims=True)
    denominator = np.linalg.norm(pc) * np.linalg.norm(yc, axis=1)
    r = np.divide(yc @ pc, denominator, out=np.full(len(y), np.nan), where=denominator > 1e-10)
    return {
        "rmse_N": np.sqrt(np.mean((y - p)**2, axis=1)),
        "peak_error_N": abs(y.max(axis=1) - p.max()),
        "correlation": r,
        "mae_N": abs(y - p).mean(axis=1),
        "peak_time_error_pct": abs(t[np.argmax(y, axis=1)] - t[np.argmax(p)]) * 100,
    }


def validation_scores(prediction, targets, t, scale):
    values = {k: float(np.mean(v)) for k, v in curve_scores(prediction, targets, t).items()}
    if not np.isfinite(list(values.values())).all():
        raise ValueError("Undefined validation metric")
    values["objective"] = (values["rmse_N"] / scale + values["peak_error_N"] / scale
                           + 1 - values["correlation"]) / 3
    return values


def dmp_operators(t, alpha=25.0, beta=6.25):
    """Exact state propagation for linearly interpolated forcing samples."""
    t = np.asarray(t)
    dt = float(t[1] - t[0])
    if not np.allclose(np.diff(t), dt) or t[0] != 0:
        raise ValueError("DMP grid must be uniform and start at zero")
    # Augment with f and df/dt: f' is constant within one integration step.
    a = np.array([[0., 1., 0., 0.], [-alpha * beta, -alpha, 1., 0.],
                  [0., 0., 0., 1.], [0., 0., 0., 0.]])
    e = expm(a * dt)
    transition = e[:2, :2]
    left, right = e[:2, 2] - e[:2, 3] / dt, e[:2, 3] / dt
    state = np.zeros((2, len(t)))
    response = np.zeros((len(t), len(t)))
    homogeneous = np.zeros((len(t), 2))
    homogeneous[0] = [1., 0.]
    fundamental = np.eye(2)
    for j in range(len(t) - 1):
        state = transition @ state
        state[:, j] += left
        state[:, j + 1] += right
        response[j + 1] = state[0]
        fundamental = transition @ fundamental
        homogeneous[j + 1] = fundamental[0]
    return response, homogeneous


def neural_output(parameters, x, hidden):
    w, b, v = parameters[:hidden], parameters[hidden:2*hidden], parameters[2*hidden:3*hidden]
    h = np.tanh(x[:, None] * w + b)
    y = h @ v + parameters[-1]
    d = (1 - h**2) * v
    jac = np.column_stack((d * x[:, None], d, h, np.ones(len(x))))
    return y, jac


def fit_bpnn_dmp(reference, t, response, homogeneous, seed=1909, hidden=4, max_nfev=30000):
    """Paper-style BPNN forcing fit, not a mislabeled ordinary RBF DMP."""
    reference = np.asarray(reference)
    velocity = np.gradient(reference, t, edge_order=2)
    acceleration = np.gradient(velocity, t, edge_order=2)
    goal, y0 = float(reference[-1]), float(reference[0])
    forcing = acceleration - 25.0 * (6.25 * (goal - reference) - velocity)
    center, scale = float(forcing.mean()), max(float(forcing.std()), 1.0)
    target = (forcing - center) / scale
    phase = np.exp(-4.0 * t)
    x = (phase - phase.mean()) / phase.std()
    restarts = []
    for restart in range(3):
        rng = np.random.default_rng(seed + restart)
        initial = rng.normal(0, 0.4, 3 * hidden + 1)
        fit = least_squares(lambda p: neural_output(p, x, hidden)[0] - target,
                            initial, jac=lambda p: neural_output(p, x, hidden)[1],
                            method="lm", x_scale="jac", max_nfev=max_nfev,
                            ftol=1e-9, xtol=1e-9, gtol=1e-8)
        restarts.append((float(np.mean(fit.fun**2)), fit))
    _, fit = min(restarts, key=lambda z: z[0])
    learned = neural_output(fit.x, x, hidden)[0] * scale + center
    baseline = goal + homogeneous @ np.array([y0 - goal, 0.0])
    prediction = baseline + response @ learned
    return prediction, {
        "hidden": hidden, "parameters": fit.x.tolist(), "phase_center": float(phase.mean()),
        "optimizer": "scipy.least_squares/lm", "parameter_scale": "jac", "max_nfev": max_nfev,
        "phase_scale": float(phase.std()), "forcing_center": center, "forcing_scale": scale,
        "initial_force_N": y0, "goal_force_N": goal, "initial_velocity": 0.,
        "alpha": 25., "beta": 6.25, "canonical_alpha": 4.,
        "forcing_prediction": learned.tolist(), "gmr_reference": reference.tolist(),
        "encoding_rmse_N": float(np.sqrt(np.mean((prediction-reference)**2))),
        "chosen_status": int(fit.status), "chosen_success": bool(fit.success),
        "restarts": [{"forcing_mse_normalized": cost, "success": bool(f.success),
                      "status": int(f.status), "nfev": int(f.nfev), "message": f.message}
                     for cost, f in restarts],
    }


def correction_basis(t, count, family, response=None):
    degree = 3
    internal = np.linspace(0, 1, count - degree + 1)[1:-1]
    knots = np.r_[np.zeros(degree + 1), internal, np.ones(degree + 1)]
    basis = BSpline.design_matrix(t, knots, degree).toarray()
    if family == "BPNN":
        if response is None:
            raise ValueError("DMP correction requires its forcing response")
        # A compactly supported forcing perturbation, propagated through DMP.
        basis = response @ basis
    elif family != "LWR":
        raise ValueError("Unknown correction family")
    scale = np.max(abs(basis), axis=0)
    return basis / np.maximum(scale, 1e-12)


def correction_loss(weights, base, basis, curves, scale, peak_weight, corr_weight, ridge):
    prediction = base + basis @ weights
    error = prediction - curves
    n = len(prediction)
    rmse = np.sqrt(np.mean(error**2, axis=1) + 1e-10)
    value = float(rmse.mean() / scale)
    gradient = np.mean(error / (n * rmse[:, None]), axis=0) / scale
    if peak_weight:
        temperature = 0.25
        peak = temperature * logsumexp(prediction / temperature)
        target_peaks = temperature * logsumexp(curves / temperature, axis=1)
        difference = peak - target_peaks
        absolute = np.sqrt(difference**2 + 0.05**2)
        value += peak_weight * float(absolute.mean()) / scale
        gradient += peak_weight * np.mean(difference / absolute) * softmax(prediction / temperature) / scale
    if corr_weight:
        centered = prediction - prediction.mean()
        targets = curves - curves.mean(axis=1, keepdims=True)
        norm = np.sqrt(centered @ centered + 1e-10)
        target_norm = np.maximum(np.linalg.norm(targets, axis=1), 1e-10)
        dot = targets @ centered
        correlations = dot / (norm * target_norm)
        value += corr_weight * float(np.mean(1-correlations))
        derivative = targets / (norm * target_norm[:, None]) - dot[:, None] * centered / (target_norm[:, None] * norm**3)
        gradient -= corr_weight * derivative.mean(axis=0)
    value += ridge * float(np.mean(weights**2)) / scale**2
    coefficient_gradient = basis.T @ gradient + 2 * ridge * weights / (len(weights) * scale**2)
    return value, coefficient_gradient


def fit_correction(base, curves, t, family, params, response):
    if params.get("identity"):
        return base.copy(), {"identity": True, "success": True}
    basis = correction_basis(t, params["count"], family, response)
    scale = max(float(np.median(np.std(curves, axis=1))), 1.)
    fit = minimize(correction_loss, np.zeros(basis.shape[1]), method="L-BFGS-B", jac=True,
                   args=(base, basis, curves, scale, params["peak_weight"], params["corr_weight"], params["ridge"]),
                   bounds=[(-5., 5.)] * basis.shape[1],
                   options={"maxiter": 500, "ftol": 1e-11, "gtol": 1e-7})
    prediction = base + basis @ fit.x
    if not np.isfinite(prediction).all():
        raise ValueError("Nonfinite correction")
    return prediction, {"parameters": params, "weights": fit.x.tolist(), "basis": basis.tolist(),
                        "success": bool(fit.success), "message": str(fit.message),
                        "iterations": int(fit.nit), "objective": float(fit.fun)}
