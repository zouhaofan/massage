"""Independent numerical reconstruction and unit-test evidence for a saved run."""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

import wave_math as wave
from run_experiment import digest, save, GROUPS
from test_wave_math import WaveMathTest


def run(out):
    stream = io.StringIO()
    tests = unittest.TextTestRunner(stream=stream, verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(WaveMathTest))
    (out / "qa/unit_tests.txt").write_text(stream.getvalue(), encoding="utf-8")
    assert tests.wasSuccessful()
    frozen_path = out / "models/frozen_predictions.json"
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    fit = json.loads((out / "fit_manifest.json").read_text(encoding="utf-8"))
    evaluation = json.loads((out / "evaluation_manifest.json").read_text(encoding="utf-8"))
    assert digest(frozen_path) == fit["frozen_predictions_sha256"] == evaluation["frozen_predictions_sha256"]
    assert fit["frozen_at"] < evaluation["evaluated_at"]
    t = np.asarray(frozen["time"])
    states = frozen["states"]
    p, slope = wave.query_derivative_kmp(t, states["C_FD_KMP"]["kmp"])
    np.testing.assert_allclose(p, frozen["predictions"]["C_FD_KMP"], atol=1e-10)
    np.testing.assert_allclose(slope, frozen["analytic_slopes"]["C_FD_KMP"], atol=1e-10)
    derivative_reconstruction = {}
    for group in ("D0_output", "D_waveform"):
        state = states[group]
        basis, dbasis = wave.kernel_basis(t, state["length_scale"])
        p = np.asarray(state["base"]) + basis @ np.asarray(state["weights"])
        d = np.asarray(state["base_slope"]) + dbasis @ np.asarray(state["weights"])
        np.testing.assert_allclose(p, frozen["predictions"][group], atol=1e-10)
        np.testing.assert_allclose(d, frozen["analytic_slopes"][group], atol=1e-10)
        assert state["success"] and state["final_loss"] <= state["initial_loss"] + 1e-8
        derivative_reconstruction[group] = {"success": True, "iterations": state["iterations"],
            "initial_loss": state["initial_loss"], "final_loss": state["final_loss"]}
    with np.load(out / "data/alignment.npz") as data:
        for prefix, name in (("train", "train"), ("pool", "refit")):
            state = json.loads((out / f"models/{name}_registration.json").read_text(encoding="utf-8"))
            for original, aligned, mapping in zip(data[prefix + "_original"],
                    data[prefix + "_aligned"], state["time_maps"]):
                assert np.all(np.diff(mapping) > 0)
                np.testing.assert_allclose(aligned, np.interp(mapping, t, original), atol=1e-12)
                assert aligned.min() >= original.min() - 1e-12
                assert aligned.max() <= original.max() + 1e-12
    frame = pd.read_csv(out / "test_predictions.csv")
    metrics = pd.read_csv(out / "test_metrics.csv")
    assert len(metrics) == 27 and set(metrics.group) == set(GROUPS)
    checks = []
    for (group, sid), block in frame.groupby(["group", "sample_id"]):
        p, y = block.prediction_N.to_numpy(), block.target_N.to_numpy()
        dt = block.time_pct.to_numpy()
        difference = p - y
        rmse, mae = np.linalg.norm(difference) / np.sqrt(len(y)), abs(difference).sum() / len(y)
        local_p = p - gaussian_filter1d(p, .08 * (len(y) - 1), mode="reflect")
        local_y = y - gaussian_filter1d(y, .08 * (len(y) - 1), mode="reflect")
        deriv_error = np.gradient(p, dt, edge_order=2) - np.gradient(y, dt, edge_order=2)
        mid = (dt >= 25) & (dt <= 85)
        expected = {"rmse_N": rmse, "mae_N": mae, "peak_error_N": abs(max(p) - max(y)),
                    "correlation": np.corrcoef(p, y)[0, 1],
                    "slope_rmse_N_per_pct": np.sqrt(np.mean(deriv_error**2)),
                    "central_rmse_N": np.sqrt(np.mean((p[mid] - y[mid])**2)),
                    "central_r": np.corrcoef(p[mid], y[mid])[0, 1],
                    "local_wave_rmse_N": np.sqrt(np.mean((local_p - local_y)**2)),
                    "local_wave_r": np.corrcoef(local_p, local_y)[0, 1]}
        row = metrics[(metrics.group == group) & (metrics.sample_id == sid)].iloc[0]
        for key, value in expected.items():
            np.testing.assert_allclose(row[key], value, atol=1e-10, rtol=0)
        checks.append({"group": group, "sample_id": sid, "verified_metrics": list(expected)})
    selected = json.loads((out / "selected_parameters.json").read_text(encoding="utf-8"))
    search = pd.read_csv(out / "validation_search.csv")
    for group, state in selected.items():
        part = search[(search.group == group) & search.eligible]
        chosen = part.loc[part.objective.idxmin()]
        assert state["validation"]["eligible"]
        np.testing.assert_allclose(chosen.objective, state["validation"]["objective"], atol=1e-12)
        assert json.loads(chosen.parameters_json) == state["parameters"]
    gmms = [states[g]["gmm"] for g in ("B_BPNN", "B_KMP", "C_FD_KMP")]
    assert all(g["converged"] for g in gmms)
    save(out / "qa/verification.json", {"status": "PASS", "unit_tests": tests.testsRun,
        "frozen_before_evaluation": True, "frozen_hash_unchanged": True,
        "registration_is_bounded_monotone_interpolation": True,
        "no_amplitude_augmentation": True, "validation_only_argmin_verified": True,
        "converged_final_gmms": True, "reconstructed_outputs": derivative_reconstruction,
        "independent_metric_checks": checks, "robot_control_invoked": False})
    print("PASS: unit tests, frozen outputs, alignment, final models and all 27 result rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output.resolve())
