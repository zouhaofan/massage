"""Independent arithmetic, validation selection and ODE checks of frozen results."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(out):
    manifest, frozen = read(out/"fit_manifest.json"), read(out/"models/frozen_predictions.json")
    assert sha(out/"models/frozen_predictions.json") == manifest["frozen_predictions_sha256"]
    assert sha(out/"reproduce/FOUR_METHOD_PROTOCOL.md") == manifest["protocol_sha256"]
    if manifest.get("original_final_refit_hit_limit"):
        amendment = read(out/"qa/convergence_amendment.json")
        assert sha(out/"FOUR_METHOD_CONVERGENCE_AMENDMENT.md") == manifest["convergence_amendment_sha256"]
        assert sha(out/"qa/refit_bpnn_dmp_initial_limit.json") == amendment["original_failed_state_sha256"]
        assert frozen["new_state"]["iterations"] == 600+manifest["continuation_iterations"]
        np.testing.assert_equal(frozen["new_state"]["initializer_parameters"],
                                read(out/"models/refit_initializer.json")["parameters"])
        assert amendment["registered_at"] < frozen["frozen_at"] < read(out/"evaluation_manifest.json")["evaluation_started_at"]
    for path, digest in manifest["source_inputs"].items():
        assert sha(Path(path)) == digest
    t = np.asarray(frozen["time"])
    a = np.load(out/"data/alignment_test.npz", allow_pickle=False)
    metrics = pd.read_csv(out/"metrics_primary.csv")
    summary = pd.read_csv(out/"summary_primary.csv")
    for row in metrics.itertuples():
        prediction = np.asarray(frozen["predictions"][row.group])
        index = int(np.flatnonzero(a["ids"] == row.sample_id)[0])
        target = a["aligned" if row.evaluation_axis == "registered_shape" else "original"][index]
        error = prediction-target
        center = (t >= .25) & (t <= .85)
        expected = [np.sqrt(np.mean(error**2)), np.mean(abs(error)), abs(prediction.max()-target.max()),
                    np.corrcoef(prediction, target)[0, 1], np.corrcoef(prediction[center], target[center])[0, 1]]
        actual = [row.rmse_N, row.mae_N, row.peak_error_N, row.correlation, row.central_r]
        np.testing.assert_allclose(actual, expected, atol=1e-10)
        assert row.matched_events+row.extra_events == row.predicted_events
        assert row.matched_events+row.missed_events == row.true_events
        np.testing.assert_allclose(row.f1, 2*row.matched_events/(row.predicted_events+row.true_events), atol=1e-12)
    for row in summary.itertuples():
        block = metrics[(metrics.group == row.group) & (metrics.evaluation_axis == row.evaluation_axis)]
        assert len(block) == 3
        for metric in ("rmse_N", "mae_N", "central_r", "f1", "extrema_mae_N"):
            values = block[metric].dropna().to_numpy()
            expected = [values.mean(), values.std(ddof=1), len(values)]
            actual = [getattr(row, metric+"_mean"), getattr(row, metric+"_std"), getattr(row, metric+"_valid_records")]
            np.testing.assert_allclose(actual, expected, atol=1e-10)
    validation = np.load(out/"data/alignment_fit.npz", allow_pickle=False)["validation_aligned"]
    search = pd.read_csv(out/"validation_search.csv")
    scale = 7.389591848048815
    for row in search.itertuples():
        candidate = read(out/"models"/f"candidate_{row.candidate:02d}.json")
        p = np.asarray(candidate["prediction"])
        rmse = np.sqrt(np.mean((validation-p)**2, axis=1)).mean()
        peak = abs(validation.max(axis=1)-p.max()).mean()
        corr = np.mean([np.corrcoef(p, y)[0, 1] for y in validation])
        objective = (rmse/scale+peak/scale+1-corr)/3
        np.testing.assert_allclose([row.rmse_N, row.peak_error_N, row.correlation, row.objective],
                                  [rmse, peak, corr, objective], atol=1e-10)
        assert bool(row.eligible) == candidate["state"]["success"]
    chosen = read(out/"selected_parameters.json")["joint_waveform_gmr_bpnn_dmp"]
    eligible = search[search.eligible]
    assert chosen["candidate"] == int(eligible.loc[eligible.objective.idxmin(), "candidate"])

    state = frozen["new_state"]
    theta, hidden = np.asarray(state["parameters"]), state["hidden"]
    phase = np.exp(-state["canonical_alpha"]*t)
    x = (phase-state["phase_center"])/state["phase_scale"]
    hidden_values = np.tanh(x[:, None]*theta[:hidden]+theta[hidden:2*hidden])
    forcing = (hidden_values @ theta[2*hidden:3*hidden]+theta[-1])*state["forcing_scale"]+state["forcing_center"]
    goal, alpha, beta = state["goal_force_N"], state["alpha"], state["beta"]
    numerical = solve_ivp(lambda s, z: [z[1], alpha*(beta*(goal-z[0])-z[1])+np.interp(s, t, forcing)],
        [0., 1.], [state["initial_force_N"], state["initial_velocity"]], t_eval=t,
        max_step=.001, rtol=1e-10, atol=1e-11)
    assert numerical.success
    prediction = np.asarray(frozen["predictions"]["joint_waveform_gmr_bpnn_dmp"])
    np.testing.assert_allclose(numerical.y[0], prediction, atol=2e-5)
    np.testing.assert_allclose(numerical.y[1], frozen["new_slope"], atol=2e-4)
    assert len(theta) == 13 and not state["free_output_correction"]
    result = {"status": "PASS", "primary_rows_independently_checked": len(metrics),
        "summary_rows_independently_checked": len(summary), "validation_candidates_recomputed": len(search),
        "validation_argmin_converged_only": True, "source_files_unchanged": True,
        "separate_solver_dmp_max_force_difference_N": float(np.max(abs(numerical.y[0]-prediction))),
        "separate_solver_max_slope_difference": float(np.max(abs(numerical.y[1]-frozen["new_slope"]))),
        "new_model_has_no_free_output_correction": True, "protocol_snapshot_checked": True,
        "no_retraining_in_verification": True}
    (out/"qa/independent_verification.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    shutil.copy2(Path(__file__), out/"reproduce/verify_four_method.py")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    verify(parser.parse_args().output.resolve())
