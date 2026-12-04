"""Offline curve registration, derivative KMP and differentiable waveform loss."""
from __future__ import annotations

import numpy as np
from numba import njit
from scipy.linalg import cho_factor, cho_solve
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize


@njit(cache=True)
def soft_dp(distance, gamma, band, direction):
    """Soft-DTW value, d(value)/dD and its Hessian-vector product."""
    n, m = distance.shape
    r = np.full((n + 1, m + 1), np.inf)
    tangent = np.zeros_like(r)
    probability = np.zeros((n, m, 3))
    p_tangent = np.zeros_like(probability)
    r[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(max(1, i - band), min(m, i + band) + 1):
            values = np.array([r[i - 1, j - 1], r[i - 1, j], r[i, j - 1]])
            tangents = np.array([tangent[i - 1, j - 1], tangent[i - 1, j], tangent[i, j - 1]])
            lowest = np.min(values)
            if not np.isfinite(lowest):
                continue
            weights = np.exp((lowest - values) / gamma)
            weights /= np.sum(weights)
            soft_min = lowest - gamma * np.log(np.sum(np.exp((lowest - values) / gamma)))
            soft_tangent = np.sum(weights * tangents)
            r[i, j] = distance[i - 1, j - 1] + soft_min
            tangent[i, j] = direction[i - 1, j - 1] + soft_tangent
            probability[i - 1, j - 1] = weights
            p_tangent[i - 1, j - 1] = weights * (soft_tangent - tangents) / gamma
    adjoint = np.zeros_like(r)
    adjoint_tangent = np.zeros_like(r)
    adjoint[n, m] = 1.0
    for i in range(n, 0, -1):
        for j in range(min(m, i + band), max(1, i - band) - 1, -1):
            parents = ((i - 1, j - 1), (i - 1, j), (i, j - 1))
            for k in range(3):
                pi, pj = parents[k]
                p = probability[i - 1, j - 1, k]
                dp = p_tangent[i - 1, j - 1, k]
                adjoint[pi, pj] += adjoint[i, j] * p
                adjoint_tangent[pi, pj] += adjoint_tangent[i, j] * p + adjoint[i, j] * dp
    return r[n, m], adjoint[1:, 1:], adjoint_tangent[1:, 1:]


@njit(cache=True)
def hard_dtw(a, b, band):
    """Fixed-band optimal alignment cost and number of visited sample pairs."""
    n, m = len(a), len(b)
    r = np.full((n + 1, m + 1), np.inf)
    lengths = np.zeros((n + 1, m + 1), dtype=np.int64)
    r[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(max(1, i - band), min(m, i + band) + 1):
            previous = np.array([r[i - 1, j - 1], r[i - 1, j], r[i, j - 1]])
            k = np.argmin(previous)
            pl = (lengths[i - 1, j - 1], lengths[i - 1, j], lengths[i, j - 1])
            r[i, j] = previous[k] + (a[i - 1] - b[j - 1]) ** 2
            lengths[i, j] = pl[k] + 1
    return r[n, m], lengths[n, m]


def register_curves(curves, t, ids, max_shift=0.10, gamma=0.05):
    curves = np.asarray(curves, float)
    scale = max(float(np.median(np.std(curves, axis=1))), 1.0)
    normalized = curves / scale
    band = int(round(max_shift * (len(t) - 1)))
    pairwise = np.zeros((len(curves), len(curves)))
    for i in range(len(curves)):
        for j in range(i):
            cost, length = hard_dtw(normalized[i], normalized[j], band)
            pairwise[i, j] = pairwise[j, i] = cost / length
    medoid = int(np.argmin(pairwise.sum(axis=1)))
    aligned, maps = [], []
    for i, curve in enumerate(curves):
        if i == medoid:
            time_map = t.copy()
        else:
            distance = (normalized[medoid, :, None] - normalized[i, None, :]) ** 2
            _, occupancy, _ = soft_dp(distance, gamma, band, np.zeros_like(distance))
            time_map = occupancy @ t / occupancy.sum(axis=1)
            time_map = gaussian_filter1d(time_map, sigma=1.0, mode="nearest")
            time_map = np.clip(time_map, np.maximum(t - max_shift, 0), np.minimum(t + max_shift, 1))
            time_map[0], time_map[-1] = 0, 1
            time_map = np.maximum.accumulate(time_map)
            time_map = (1 - 1e-8) * time_map + 1e-8 * t
        if not np.all(np.diff(time_map) > 0) or np.max(abs(time_map - t)) > max_shift + 1e-9:
            raise AssertionError("Invalid time registration map")
        if not np.all(np.diff(t) > 0):
            raise ValueError("Interpolation requires increasing source time")
        aligned.append(np.interp(time_map, t, curve))
        maps.append(time_map)
    return np.asarray(aligned), {
        "ids": [str(x) for x in ids], "medoid_id": str(ids[medoid]),
        "medoid_index": medoid, "force_scale_N": scale,
        "gamma": gamma, "band_fraction": max_shift,
        "time_maps": np.asarray(maps).tolist(), "pairwise_dtw_cost": pairwise.tolist(),
        "mean_abs_shift_pct": float(np.mean(abs(np.asarray(maps) - t)) * 100),
        "maximum_abs_shift_pct": float(np.max(abs(np.asarray(maps) - t)) * 100),
    }


def rbf(x, z, length):
    delta = np.asarray(x)[:, None] - np.asarray(z)[None, :]
    return np.exp(-0.5 * (delta / length) ** 2)


def derivative_kernel(x, z, length, q):
    """Grouped [force, q*dforce/ds] observations from one latent force function."""
    delta = np.asarray(x)[:, None] - np.asarray(z)[None, :]
    kernel = np.exp(-0.5 * (delta / length) ** 2)
    fd = q * delta / length**2 * kernel
    df = -fd
    dd = q**2 * (1 / length**2 - delta**2 / length**4) * kernel
    return np.block([[kernel, fd], [df, dd]])


def fit_derivative_kmp(t, mean, covariance, q, length, lam, derivative_weight):
    n = len(t)
    kernel = derivative_kernel(t, t, length, q)
    sigma = np.zeros((2 * n, 2 * n))
    inflation = np.diag([1.0, 1.0 / np.sqrt(derivative_weight)])
    for i, cov in enumerate(covariance):
        value, vector = np.linalg.eigh((cov + cov.T) * 0.5)
        cov = (vector * np.maximum(value, 1e-7)) @ vector.T
        idx = np.array([i, n + i])
        sigma[np.ix_(idx, idx)] = inflation @ cov @ inflation
    target = np.r_[mean[:, 0], mean[:, 1]]
    system = kernel + lam * sigma + np.eye(2 * n) * 1e-9
    alpha = cho_solve(cho_factor(system, lower=True), target)
    predicted = kernel @ alpha
    state = {"q": float(q), "length_scale": float(length), "lambda": float(lam),
             "derivative_weight": float(derivative_weight), "alpha": alpha.tolist(),
             "time": t.tolist(), "reference_mean": mean.tolist(),
             "reference_covariance": covariance.tolist()}
    return predicted[:n], predicted[n:] / q, state


def query_derivative_kmp(query, state):
    query = np.asarray(query)
    z = np.asarray(state["time"])
    result = derivative_kernel(query, z, state["length_scale"], state["q"]) @ np.asarray(state["alpha"])
    return result[:len(query)], result[len(query):] / state["q"]


def shape_time_value_gradient(prediction, targets, gamma=0.05, band_fraction=0.1, self_costs=None):
    """Soft-DTW divergence and expected-path timing loss, with analytic gradients."""
    n = len(prediction)
    band = int(round(band_fraction * (n - 1)))
    t = np.linspace(0, 1, n)
    omega = (t[:, None] - t[None, :]) ** 2
    xx = prediction[:, None] - prediction[None, :]
    self_value, self_e, _ = soft_dp(xx**2, gamma, band, np.zeros_like(omega))
    self_gradient = 2 * np.sum((self_e + self_e.T) * xx, axis=1)
    shape, timing = 0.0, 0.0
    shape_gradient, time_gradient = np.zeros(n), np.zeros(n)
    for i, target in enumerate(targets):
        delta = prediction[:, None] - target[None, :]
        value, occupancy, hessian_omega = soft_dp(delta**2, gamma, band, omega)
        if self_costs is None:
            yy = (target[:, None] - target[None, :]) ** 2
            target_self = soft_dp(yy, gamma, band, np.zeros_like(omega))[0]
        else:
            target_self = self_costs[i]
        shape += (value - 0.5 * self_value - 0.5 * target_self) / n
        shape_gradient += (2 * np.sum(occupancy * delta, axis=1) - 0.5 * self_gradient) / n
        timing += np.sum(occupancy * omega) / (n * band_fraction**2)
        time_gradient += 2 * np.sum(hessian_omega * delta, axis=1) / (n * band_fraction**2)
    return (float(shape / len(targets)), float(timing / len(targets)),
            shape_gradient / len(targets), time_gradient / len(targets))


def kernel_basis(t, length):
    kernel = rbf(t, t, length)
    values, vectors = np.linalg.eigh(kernel)
    keep = np.flatnonzero(values > 1e-8)[-80:]
    values, vectors = values[keep], vectors[:, keep]
    basis = vectors * np.sqrt(values)
    delta = t[:, None] - t[None, :]
    derivative = (-delta / length**2 * kernel) @ (vectors / np.sqrt(values))
    return basis, derivative


def optimize_waveform(base, base_slope, curves, t, length, waveform_weight, ridge):
    force_scale = max(float(np.median(np.std(curves, axis=1))), 1.0)
    target_slopes = np.gradient(curves, t, axis=1, edge_order=2)
    slope_scale = max(float(np.sqrt(np.mean(target_slopes**2))), 1.0)
    basis, dbasis = kernel_basis(t, length)
    target = curves / force_scale
    n, band = len(t), int(round(0.1 * (len(t) - 1)))
    zeros = np.zeros((n, n))
    self_costs = np.array([soft_dp((y[:, None] - y[None, :])**2, .05, band, zeros)[0] for y in target])
    trace = []

    def objective(w):
        prediction = base + basis @ w
        slope = base_slope + dbasis @ w
        errors = prediction - curves
        slope_errors = slope - target_slopes
        value = np.mean(errors**2) / force_scale**2 + .25 * np.mean(slope_errors**2) / slope_scale**2
        gradient = basis.T @ (2 * errors.mean(axis=0) / n / force_scale**2)
        gradient += dbasis.T @ (.5 * slope_errors.mean(axis=0) / n / slope_scale**2)
        shape, timing = 0.0, 0.0
        if waveform_weight:
            shape, timing, gs, gt = shape_time_value_gradient(prediction / force_scale, target, self_costs=self_costs)
            value += waveform_weight * .5 * (shape + timing)
            gradient += waveform_weight * .5 * basis.T @ (gs + gt) / force_scale
        value += ridge * np.sum(w**2) / force_scale**2
        gradient += 2 * ridge * w / force_scale**2
        return float(value), gradient

    initial = np.zeros(basis.shape[1])
    initial_value = objective(initial)[0]
    fit = minimize(objective, initial, method="L-BFGS-B", jac=True,
                   callback=lambda w: trace.append(objective(w)[0]),
                   options={"maxiter": 600, "ftol": 1e-10, "gtol": 1e-6, "maxls": 30})
    prediction, slope = base + basis @ fit.x, base_slope + dbasis @ fit.x
    return prediction, slope, {
        "waveform_weight": float(waveform_weight), "ridge": float(ridge),
        "basis_rank": basis.shape[1], "weights": fit.x.tolist(),
        "base": base.tolist(), "base_slope": base_slope.tolist(),
        "length_scale": float(length), "force_scale_N": force_scale,
        "slope_scale": slope_scale, "success": bool(fit.success),
        "status": int(fit.status), "message": str(fit.message),
        "iterations": int(fit.nit), "evaluations": int(fit.nfev),
        "initial_loss": initial_value, "final_loss": float(fit.fun), "trace": trace,
    }
