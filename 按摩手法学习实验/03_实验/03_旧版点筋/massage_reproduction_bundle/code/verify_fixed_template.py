"""Reconstruct references, common target transforms and both metric tables."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

import run_experiment as previous
from fixed_registration import align_to_template, fit_training_template, state_hash
from run_fixed_template import AXES, GROUPS, digest, save


def run(out):
    fit = json.loads((out / "fit_manifest.json").read_text(encoding="utf-8"))
    evaluation = json.loads((out / "evaluation_manifest.json").read_text(encoding="utf-8"))
    frozen_path = out / "models/frozen_predictions.json"
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    template_path = out / "models/fixed_training_template.json"
    template = json.loads(template_path.read_text(encoding="utf-8"))
    assert fit["frozen_at"] < evaluation["evaluation_started_at"] < evaluation["evaluated_at"]
    assert digest(frozen_path) == fit["frozen_predictions_sha256"] == evaluation["frozen_predictions_sha256"]
    assert digest(template_path) == fit["template_file_sha256"] == evaluation["template_file_sha256"]
    assert state_hash(template) == fit["template_state_sha256"]
    assert set(template["fit_ids"]) == set(fit["train_ids"])
    assert not set(template["fit_ids"]) & set(fit["validation_ids"]+fit["test_ids"])
    assert digest(out / "data/curves.npz") == fit["inputs"]["curves"]
    assert digest(out / "data/manifest.csv") == fit["inputs"]["manifest"]
    snapshots = json.loads((out / "qa/source_hashes.json").read_text())
    for name, sha in snapshots.items():
        assert digest(out / "reproduce" / name) == sha
    assert digest(out / "reproduce/FIXED_TEMPLATE_PROTOCOL.md") == fit["inputs"]["protocol"]

    t = np.asarray(frozen["time"])
    data = np.load(out / "data/alignment_fit.npz", allow_pickle=False)
    test = np.load(out / "data/alignment_test.npz", allow_pickle=False)
    rebuilt, rebuilt_train, _ = fit_training_template(data["train_original"], t, data["train_ids"])
    assert rebuilt == template
    np.testing.assert_array_equal(rebuilt_train, data["train_aligned"])
    alignment_checks = {}
    for prefix in ("train", "validation", "pool", "test"):
        if prefix == "test":
            raw, registered, ids = test["original"], test["aligned"], test["ids"]
        else:
            raw, registered, ids = data[prefix+"_original"], data[prefix+"_aligned"], data[prefix+"_ids"]
        name = "refit" if prefix == "pool" else prefix
        registration = json.loads((out / f"models/{name}_registration.json").read_text())
        assert registration["template_sha256"] == state_hash(template)
        recomputed, map_state = align_to_template(raw, t, ids, template)
        np.testing.assert_array_equal(recomputed, registered)
        np.testing.assert_array_equal(map_state["time_maps"], registration["time_maps"])
        maps = np.asarray(map_state["time_maps"])
        assert np.all(np.diff(maps, axis=1) > 0) and np.max(abs(maps-t)) <= .1+1e-9
        assert (registered.min(axis=1) >= raw.min(axis=1)-1e-12).all()
        assert (registered.max(axis=1) <= raw.max(axis=1)+1e-12).all()
        alignment_checks[prefix] = {"ids": ids.tolist(), "template_unchanged": True,
            "mean_abs_shift_pct": float(np.mean(abs(maps-t))*100),
            "maximum_abs_shift_pct": float(np.max(abs(maps-t))*100),
            "max_sampled_peak_change_N": float(np.max(abs(raw.max(axis=1)-registered.max(axis=1)))),
            "min_local_time_map_slope": float(np.min(np.diff(maps, axis=1)/np.diff(t))),
            "max_local_time_map_slope": float(np.max(np.diff(maps, axis=1)/np.diff(t)))}

    selected = json.loads((out / "selected_parameters.json").read_text())
    candidates = pd.read_csv(out / "validation_search.csv")
    assert len(candidates) == 420 and set(candidates.group) == set(GROUPS)
    for group in GROUPS:
        eligible = candidates[(candidates.group == group) & candidates.eligible]
        winner = eligible.loc[eligible.objective.idxmin()]
        assert json.loads(winner.parameters_json) == selected[group]["parameters"]
        np.testing.assert_allclose(winner.objective, selected[group]["validation"]["objective"], atol=1e-12)
        model = json.loads((out / f"models/selected_train_{group}.json").read_text())
        values = previous.models.validation_scores(np.asarray(model["prediction"]), data["validation_aligned"],
                                                   t, fit["validation_force_scale_N"])
        for key, value in values.items():
            np.testing.assert_allclose(value, winner[key], atol=1e-12, rtol=0)

    states = frozen["states"]
    expected = {}
    expected["B_LWR"] = previous.models.local_linear(data["pool_aligned"], t, states["B_LWR"]["bandwidth"])
    bp = states["B_BPNN"]["bpnn_dmp"]
    response, homogeneous = previous.models.dmp_operators(t)
    phase = np.exp(-bp["canonical_alpha"]*t)
    standardized = (phase-bp["phase_center"])/bp["phase_scale"]
    force = previous.models.neural_output(np.asarray(bp["parameters"]), standardized, bp["hidden"])[0]
    force = force*bp["forcing_scale"]+bp["forcing_center"]
    np.testing.assert_allclose(force, bp["forcing_prediction"], atol=1e-9)
    expected["B_BPNN"] = bp["goal_force_N"] + homogeneous @ np.array([
        bp["initial_force_N"]-bp["goal_force_N"], 0.]) + response @ force
    gm, km = states["B_KMP"]["gmm"], states["B_KMP"]["kmp"]
    expected["B_KMP"], _ = previous.old.fit_kmp(t, np.asarray(gm["gmr_reference"]),
        np.asarray(gm["gmr_variance"]), t, km["length_scale"], km["lambda"])
    expected["C_FD_KMP"], slope = previous.wave.query_derivative_kmp(t, states["C_FD_KMP"]["kmp"])
    np.testing.assert_allclose(slope, frozen["analytic_slopes"]["C_FD_KMP"], atol=1e-9)
    for group in ("D0_output", "D_waveform"):
        state = states[group]
        basis, dbasis = previous.wave.kernel_basis(t, state["length_scale"])
        expected[group] = np.asarray(state["base"])+basis @ np.asarray(state["weights"])
        slope = np.asarray(state["base_slope"])+dbasis @ np.asarray(state["weights"])
        np.testing.assert_allclose(slope, frozen["analytic_slopes"][group], atol=1e-9)
        assert state["success"] and state["final_loss"] <= state["initial_loss"]+1e-8
    for group in GROUPS:
        np.testing.assert_allclose(expected[group], frozen["predictions"][group], atol=1e-9, rtol=0)
    assert bp["chosen_success"]
    assert all(states[g]["gmm"]["converged"] for g in ("B_BPNN", "B_KMP", "C_FD_KMP"))

    points = pd.read_csv(out / "test_predictions.csv")
    metrics = pd.read_csv(out / "test_metrics.csv")
    summary = pd.read_csv(out / "test_summary.csv")
    assert len(points) == 36*len(t) and len(metrics) == 36 and len(summary) == 12
    verified = []
    for (axis, group, sid), block in points.groupby(["evaluation_axis", "group", "sample_id"]):
        p, y = block.prediction_N.to_numpy(), block.target_N.to_numpy()
        i = int(np.flatnonzero(test["ids"] == sid)[0])
        exact_target = test["aligned" if axis == "registered_shape" else "original"][i]
        np.testing.assert_allclose(y, exact_target, atol=1e-12, rtol=0)
        np.testing.assert_allclose(p, frozen["predictions"][group], atol=1e-12, rtol=0)
        difference = p-y
        middle = (t >= .25) & (t <= .85)
        local_p = p-gaussian_filter1d(p, .08*(len(t)-1), mode="reflect")
        local_y = y-gaussian_filter1d(y, .08*(len(t)-1), mode="reflect")
        derivatives = np.gradient(p, t, edge_order=2)-np.gradient(y, t, edge_order=2)
        peaks_p = find_peaks(p, prominence=1, distance=16)[0]
        peaks_y = find_peaks(y, prominence=1, distance=16)[0]
        valleys_p = find_peaks(-p, prominence=1, distance=16)[0]
        valleys_y = find_peaks(-y, prominence=1, distance=16)[0]
        expected_metrics = {"rmse_N": float(np.sqrt(np.mean(difference**2))),
            "mae_N": float(np.mean(abs(difference))), "peak_error_N": abs(max(p)-max(y)),
            "correlation": np.corrcoef(p, y)[0, 1],
            "peak_time_error_pct": abs(t[np.argmax(p)]-t[np.argmax(y)])*100,
            "central_rmse_N": np.sqrt(np.mean(difference[middle]**2)),
            "central_r": np.corrcoef(p[middle], y[middle])[0, 1],
            "local_wave_rmse_N": np.sqrt(np.mean((local_p-local_y)**2)),
            "local_wave_r": np.corrcoef(local_p, local_y)[0, 1],
            "central_range_error_N": abs(np.ptp(p[middle])-np.ptp(y[middle])),
            "local_peak_count_error": abs(len(peaks_p)-len(peaks_y)),
            "local_trough_count_error": abs(len(valleys_p)-len(valleys_y)),
            "slope_rmse_N_per_pct": np.sqrt(np.mean(derivatives**2))/100}
        row = metrics[(metrics.evaluation_axis == axis) & (metrics.group == group) & (metrics.sample_id == sid)].iloc[0]
        for key, value in expected_metrics.items():
            np.testing.assert_allclose(row[key], value, atol=1e-10, rtol=0)
        verified.append({"evaluation_axis": axis, "group": group, "sample_id": sid,
                         "independently_verified_metrics": list(expected_metrics)})
    for row in summary.itertuples():
        block = metrics[(metrics.evaluation_axis == row.evaluation_axis) & (metrics.group == row.group)]
        for metric in previous.ALL_METRICS:
            np.testing.assert_allclose(getattr(row, metric+"_mean"), block[metric].mean(), atol=1e-12)
            np.testing.assert_allclose(getattr(row, metric+"_std"), block[metric].std(ddof=1), atol=1e-12)
    # The direct template control must not be presented as a trained learner.
    diag = pd.read_csv(out / "template_diagnostic_metrics.csv")
    assert len(diag) == 6
    for row in diag.itertuples():
        i = int(np.flatnonzero(test["ids"] == row.sample_id)[0])
        y = test["aligned" if row.evaluation_axis == "registered_shape" else "original"][i]
        p = np.asarray(template["reference_force_N"])
        np.testing.assert_allclose(row.rmse_N, np.sqrt(np.mean((p-y)**2)), atol=1e-12)
    save(out / "qa/verification.json", {"status": "PASS", "unit_tests": fit["unit_tests_passed"],
        "source_snapshots_hash_checked": True, "fixed_template_reconstructed_from_training9_only": True,
        "no_template_fit_on_validation_or_test": True, "predictions_frozen_before_test_registration": True,
        "same_test_targets_for_every_method": True, "same_predictions_for_both_axes": True,
        "all_six_model_outputs_reconstructed": True, "all_final_models_converged": True,
        "all_420_candidates_retained": True, "validation_only_argmin_recomputed": True,
        "test_metric_rows": len(metrics), "independent_checks": verified,
        "alignment": alignment_checks, "record_count_is_not_subject_count": True,
        "robot_control_invoked": False})
    shutil.copy2(__file__, out / "reproduce" / Path(__file__).name)
    print("PASS: fixed training9 template, all six references, common targets, 36 score rows and 12 summaries")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output.resolve())
