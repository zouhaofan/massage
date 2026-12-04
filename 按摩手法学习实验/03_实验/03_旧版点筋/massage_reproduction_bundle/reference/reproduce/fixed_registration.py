"""Training-only template fitting, followed by independent curve transforms."""
from __future__ import annotations

import hashlib
import json

import numpy as np
from scipy.ndimage import gaussian_filter1d

import wave_math as wave


def state_hash(state):
    content = json.dumps(state, sort_keys=True, allow_nan=False).encode("utf-8")
    return hashlib.sha256(content).hexdigest()


def fit_training_template(curves, t, ids):
    curves, t = np.asarray(curves, float), np.asarray(t, float)
    ids = [str(s) for s in ids]
    if len(ids) != len(set(ids)) or curves.shape != (len(ids), len(t)):
        raise ValueError("Training records must have unique identities and common time grid")
    if not np.isfinite(curves).all() or not np.all(np.diff(t) > 0):
        raise ValueError("Invalid training template inputs")
    aligned, registration = wave.register_curves(curves, t, ids, .10, .05)
    template = {"fit_ids": ids, "medoid_id": registration["medoid_id"],
        "reference_force_N": curves[registration["medoid_index"]].tolist(),
        "reference_time": t.tolist(), "force_scale_N": registration["force_scale_N"],
        "gamma": registration["gamma"], "band_fraction": registration["band_fraction"],
        "map_smoothing_sigma_samples": 1.0, "strict_monotone_blend": 1e-8}
    registration["template_sha256"] = state_hash(template)
    return template, aligned, registration


def align_to_template(curves, t, ids, template):
    curves, t = np.asarray(curves, float), np.asarray(t, float)
    ids = [str(s) for s in ids]
    if curves.shape != (len(ids), len(t)) or not np.isfinite(curves).all():
        raise ValueError("Invalid transformation inputs")
    if len(ids) != len(set(ids)) or not np.all(np.diff(t) > 0):
        raise ValueError("Unique IDs and strictly increasing source time required")
    np.testing.assert_array_equal(t, np.asarray(template["reference_time"]))
    ref = np.asarray(template["reference_force_N"])
    scale = template["force_scale_N"]
    limit, gamma = template["band_fraction"], template["gamma"]
    band = int(round(limit * (len(t) - 1)))
    aligned, maps = [], []
    for record, curve in zip(ids, curves):
        if record == template["medoid_id"]:
            np.testing.assert_array_equal(curve, ref)
            mapping = t.copy()
        else:
            distance = (ref[:, None] / scale - curve[None, :] / scale)**2
            _, occupancy, _ = wave.soft_dp(distance, gamma, band, np.zeros_like(distance))
            mapping = occupancy @ t / occupancy.sum(axis=1)
            mapping = gaussian_filter1d(mapping, sigma=template["map_smoothing_sigma_samples"], mode="nearest")
            mapping = np.clip(mapping, np.maximum(t-limit, 0), np.minimum(t+limit, 1))
            mapping[0], mapping[-1] = 0, 1
            mapping = np.maximum.accumulate(mapping)
            blend = template["strict_monotone_blend"]
            mapping = (1-blend)*mapping + blend*t
        if not np.all(np.diff(mapping) > 0) or np.max(abs(mapping-t)) > limit+1e-9:
            raise ValueError("Invalid registered time map")
        aligned.append(np.interp(mapping, t, curve))
        maps.append(mapping)
    maps = np.asarray(maps)
    return np.asarray(aligned), {"ids": ids, "template_sha256": state_hash(template),
        "medoid_id": template["medoid_id"], "time_maps": maps.tolist(),
        "force_scale_N": scale, "gamma": gamma, "band_fraction": limit,
        "mean_abs_shift_pct": float(np.mean(abs(maps-t))*100),
        "maximum_abs_shift_pct": float(np.max(abs(maps-t))*100),
        "template_refitted": False}
