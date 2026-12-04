"""FSR v2: remove the extra waveform module and complete the DMP ablation."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import shutil
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.optimize import check_grad, minimize

import four_method_models as dmp
from recompute_unified_metrics import curve_metrics

HERE = Path(__file__).resolve().parent
NEW_DMP = "fsr_dmp_two_module"
JOINT_DMP = "joint_gmr_bpnn_dmp"
NEW_KMP = "fsr_kmp_two_module"
JOINT_KMP = "joint_gmr_derivative_kmp"
REUSED = {"gmr_bpnn_dmp": "B_BPNN", "gmr_kmp": "B_KMP", JOINT_KMP: "C_FD_KMP", NEW_KMP: "D0_output"}
METRICS = ("rmse_N", "central_r", "f1")
RIDGE = .01


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def log(message):
    print(f"[{now()}] {message}", flush=True)


def make_objective(initializer, curves, t, ridge=RIDGE):
    """Only force, slope and parameter regularization; no waveform objective."""
    response, homogeneous = dmp.state_operators(t)
    theta0 = np.asarray(initializer["parameters"])
    initial = np.array([initializer["initial_force_N"]-initializer["goal_force_N"], 0.])
    base = homogeneous @ initial
    base[0] += initializer["goal_force_N"]
    phase = np.exp(-4 * t)
    x = (phase-initializer["phase_center"])/initializer["phase_scale"]
    slopes = np.gradient(curves, t, axis=1, edge_order=2)
    force_scale = max(float(np.median(curves.std(axis=1))), 1.)
    slope_scale = max(float(np.sqrt(np.mean(slopes**2))), 1.)
    n = len(t)

    def objective(parameters):
        network, network_jac = dmp.models.neural_output(parameters, x, initializer["hidden"])
        forcing = network*initializer["forcing_scale"]+initializer["forcing_center"]
        output = base+response @ forcing
        jac = response @ (network_jac*initializer["forcing_scale"])
        error, slope_error = output[0]-curves, output[1]-slopes
        value = np.mean(error**2)/force_scale**2 + .25*np.mean(slope_error**2)/slope_scale**2
        gradient = jac[0].T @ (2*error.mean(axis=0)/n/force_scale**2)
        gradient += jac[1].T @ (.5*slope_error.mean(axis=0)/n/slope_scale**2)
        delta = parameters-theta0
        value += ridge*np.mean(delta**2)
        gradient += 2*ridge*delta/len(delta)
        return float(value), gradient

    return objective, {"force_scale_N": force_scale, "slope_scale": slope_scale}


def fit_output(initializer, curves, t):
    objective, scales = make_objective(initializer, curves, t)
    initial = np.asarray(initializer["parameters"])
    trace = []
    fit = minimize(objective, initial, method="L-BFGS-B", jac=True,
                   callback=lambda p: trace.append(objective(p)[0]),
                   options={"maxiter": 2000, "ftol": 1e-10, "gtol": 1e-6, "maxls": 30})
    state = {**initializer, "parameters": fit.x.tolist(), "initializer_parameters": initial.tolist(),
             "version": "fsr-v2-two-module", "waveform_weight": 0., "waveform_terms_computed": False,
             "ridge": RIDGE, **scales, "success": bool(fit.success), "status": int(fit.status),
             "message": str(fit.message), "iterations": int(fit.nit), "evaluations": int(fit.nfev),
             "initial_loss": objective(initial)[0], "final_loss": float(fit.fun),
             "gradient_norm": float(np.linalg.norm(fit.jac)), "trace": trace,
             "maxiter": 2000, "free_output_correction": False}
    curve, slope = dmp.reconstruct(state, t)
    return curve, slope, state


class TwoModuleTests(unittest.TestCase):
    def setUp(self):
        self.t = np.linspace(0, 1, 21)
        phase = np.exp(-4*self.t)
        self.initializer = {"parameters": np.linspace(-.2, .3, 7).tolist(), "hidden": 2,
            "forcing_center": 20., "forcing_scale": 200., "phase_center": float(phase.mean()),
            "phase_scale": float(phase.std()), "initial_force_N": 1., "goal_force_N": 2.,
            "initial_velocity": 0., "alpha": 25., "beta": 6.25, "canonical_alpha": 4.}
        y = 5 + 2*np.sin(np.pi*self.t)
        self.curves = np.array([y-.5, y, y+.5])

    def test_gradient(self):
        f, _ = make_objective(self.initializer, self.curves, self.t)
        p = np.asarray(self.initializer["parameters"]) + .05
        self.assertLess(check_grad(lambda q: f(q)[0], lambda q: f(q)[1], p), 1e-5)

    def test_matches_old_zero_weight(self):
        new, _ = make_objective(self.initializer, self.curves, self.t)
        old, _ = dmp.make_objective(self.initializer, self.curves, self.t, 0., RIDGE)
        for offset in (0., .1):
            p = np.asarray(self.initializer["parameters"]) + offset
            np.testing.assert_allclose(new(p)[0], old(p)[0], atol=1e-12)
            np.testing.assert_allclose(new(p)[1], old(p)[1], atol=1e-12)

    def test_wave_functions_never_called(self):
        with patch.object(dmp.wave, "soft_dp", side_effect=AssertionError("removed module called")), \
             patch.object(dmp.wave, "shape_time_value_gradient", side_effect=AssertionError("removed module called")):
            f, _ = make_objective(self.initializer, self.curves, self.t)
            value, gradient = f(np.asarray(self.initializer["parameters"]))
        self.assertTrue(np.isfinite(value) and np.isfinite(gradient).all())

    def test_no_target_mutation(self):
        old = self.curves.copy()
        f, _ = make_objective(self.initializer, self.curves, self.t)
        f(np.asarray(self.initializer["parameters"]))
        np.testing.assert_array_equal(old, self.curves)


def score_rows(predictions, targets, ids, t, axis):
    return [{"evaluation_axis": axis, "group": group, "sample_id": sid, **curve_metrics(p, y, t)[0]}
            for group, p in predictions.items() for sid, y in zip(ids, targets)]


def fit(exports, out):
    if out.exists():
        raise ValueError("Use a new output directory")
    old = exports / "point15_fixed_template_shape_2026-09-09"
    four = exports / "point15_four_methods_2026-09-10"
    for folder in ("models", "data", "qa", "reproduce"):
        (out / folder).mkdir(parents=True, exist_ok=True)
    files = [old / "models/frozen_predictions.json", old / "data/alignment_fit.npz",
             old / "models/fixed_training_template.json", four / "models/initializer_k6.json",
             four / "models/refit_initializer.json", four / "selected_parameters.json",
             HERE / "TWO_MODULE_FSR_PROTOCOL.md", Path(__file__), HERE / "four_method_models.py"]
    hashes = {str(p): sha(p) for p in files}
    save(out / "input_hashes.json", hashes)
    shutil.copy2(files[6], out / "PROTOCOL.md")
    for p in (Path(__file__), HERE / "four_method_models.py", HERE / "recompute_unified_metrics.py", HERE / "extrema_metrics.py"):
        shutil.copy2(p, out / "reproduce" / p.name)
    from test_four_method import FourMethodTest
    from test_extrema_metrics import ExtremaMetricTest
    suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromTestCase(c)
                              for c in (TwoModuleTests, FourMethodTest, ExtremaMetricTest))
    stream = io.StringIO()
    tests = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    (out / "qa/unit_tests.txt").write_text(stream.getvalue(), encoding="utf-8")
    assert tests.wasSuccessful(), stream.getvalue()
    log(f"PASS: {tests.testsRun} tests; removed loss is not computed")
    frozen = read(files[0])
    params = read(files[5])["joint_waveform_gmr_bpnn_dmp"]["parameters"]
    assert params == {"components": 6, "hidden": 4, "waveform_weight": 1., "ridge": RIDGE}
    archive = np.load(files[1], allow_pickle=False)
    t, train, val, pool = (archive[k] for k in ("t", "train_aligned", "validation_aligned", "pool_aligned"))
    assert train.shape == (9, 201) and val.shape == (3, 201) and pool.shape == (12, 201)
    assert set(archive["validation_ids"].astype(str)) == {"D10", "D12", "D13"}
    predictions = {group: frozen["predictions"][original] for group, original in REUSED.items()}
    init_train, init_pool = read(files[3]), read(files[4])
    assert init_train["hidden"] == init_pool["hidden"] == 4
    fixed_config = {"version": "fsr-v2-two-module", "components": 6, "hidden": 4, "ridge": RIDGE,
                    "waveform_weight": 0., "candidate_search": False, "maxiter": 2000,
                    "test_targets_used_for_selection": False, "fixed_at": now()}
    save(out / "fixed_parameters.json", fixed_config)
    log("Fitting two-module DMP on training9; all other parameters fixed")
    p, d, state = fit_output(init_train, train, t)
    save(out / "models/train_two_module_dmp.json", state)
    assert state["success"], f"Training did not converge: {state['message']}"
    log(f"Training9 converged in {state['iterations']} iterations")
    training_predictions = {JOINT_DMP: dmp.reconstruct(init_train, t)[0], NEW_DMP: p}
    val_rows = score_rows(training_predictions, val, archive["validation_ids"].astype(str), t, "validation_registered_shape")
    pd.DataFrame(val_rows).to_csv(out / "validation_scores.csv", index=False, encoding="utf-8-sig")
    log("Refitting fixed two-module DMP on original non-test12")
    p, d, state = fit_output(init_pool, pool, t)
    save(out / "models/refit_two_module_dmp.json", state)
    assert state["success"], f"Refit did not converge: {state['message']}"
    predictions[JOINT_DMP] = dmp.reconstruct(init_pool, t)[0].tolist()
    predictions[NEW_DMP] = p.tolist()
    log(f"Refit12 converged in {state['iterations']} iterations")
    save(out / "models/frozen_predictions.json", {"version": "fsr-v2-two-module", "time": t.tolist(),
        "frozen_at": now(), "predictions": predictions, "dmp_state": state, "dmp_joint_initializer": init_pool,
        "fixed_parameters_sha256": sha(out / "fixed_parameters.json"),
        "waveform_module_enabled": False, "test_data_read": False})
    assert all(sha(Path(p)) == digest for p, digest in hashes.items())
    save(out / "fit_manifest.json", {"status": "FROZEN_BEFORE_TEST_ACCESS", "frozen_at": now(),
        "frozen_predictions_sha256": sha(out / "models/frozen_predictions.json"),
        "fixed_parameters_sha256": sha(out / "fixed_parameters.json"), "source_inputs_unchanged": True,
        "unit_tests_passed": tests.testsRun, "train9_converged": True, "refit12_converged": True,
        "test_reselection": False, "hardware_used": False, "new_blind_test": False,
        "third_module_removed": True, "new_fit_scope": "DMP final output objective only; all KMP stages reused"})
    log(f"FIT COMPLETE: {out}")


def evaluate(exports, out):
    if (out / "evaluation_manifest.json").exists():
        raise ValueError("Evaluation already exists")
    manifest = read(out / "fit_manifest.json")
    frozen = read(out / "models/frozen_predictions.json")
    assert sha(out / "models/frozen_predictions.json") == manifest["frozen_predictions_sha256"]
    assert sha(out / "fixed_parameters.json") == manifest["fixed_parameters_sha256"]
    old = exports / "point15_fixed_template_shape_2026-09-09"
    test = np.load(old / "data/alignment_test.npz", allow_pickle=False)
    t, ids = test["t"], test["ids"].astype(str)
    assert set(ids) == {"D04", "D11", "D20"}
    np.testing.assert_array_equal(t, frozen["time"])
    np.testing.assert_allclose(dmp.reconstruct(frozen["dmp_state"], t)[0], frozen["predictions"][NEW_DMP], atol=1e-12)
    assert frozen["dmp_state"]["waveform_weight"] == 0 and not frozen["dmp_state"]["waveform_terms_computed"]
    rows = []
    for axis, targets in (("registered_shape", test["aligned"]), ("raw_time", test["original"])):
        rows.extend(score_rows(frozen["predictions"], targets, ids, t, axis))
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "scores_per_record.csv", index=False, encoding="utf-8-sig")
    summary = []
    for (axis, group), block in frame.groupby(["evaluation_axis", "group"], sort=False):
        row = {"evaluation_axis": axis, "group": group, "n_records": len(block)}
        for metric in (*METRICS, "extrema_mae_N", "mae_N", "peak_error_N"):
            row[metric + "_mean"] = float(block[metric].mean())
            row[metric + "_sd"] = float(block[metric].std(ddof=1))
        for metric in ("matched_events", "missed_events", "extra_events"):
            row[metric + "_total"] = int(block[metric].sum())
        summary.append(row)
    summary = pd.DataFrame(summary)
    summary.to_csv(out / "summary_metrics.csv", index=False, encoding="utf-8-sig")
    source_scores = pd.read_csv(exports / "point15_unified_metrics_2026-09-10/scores_per_record.csv")
    mapping = {"gmr_bpnn_dmp": "gmr_bpnn_dmp", "gmr_kmp": "gmr_kmp",
               NEW_KMP: "joint_output_gmr_kmp", JOINT_KMP: "joint_force_slope_gmr_kmp"}
    for new, old_group in mapping.items():
        a = frame[frame.group == new].sort_values(["evaluation_axis", "sample_id"])
        b = source_scores[source_scores.group == old_group].sort_values(["evaluation_axis", "sample_id"])
        np.testing.assert_allclose(a[list(METRICS)], b[list(METRICS)], atol=1e-10, rtol=0)
    np.savez_compressed(out / "data/evaluation_curves.npz", t=t, ids=ids, aligned=test["aligned"], original=test["original"],
                        **{k: np.asarray(v) for k, v in frozen["predictions"].items()})
    assert all(sha(Path(p)) == digest for p, digest in read(out / "input_hashes.json").items())
    save(out / "evaluation_manifest.json", {"status": "PASS", "evaluated_at": now(),
        "third_module_enabled": False, "source_models_unchanged": True, "same_three_metrics": True,
        "reused_group_count": 4, "new_dmp_group_count": 2, "record_scores": len(rows),
        "frozen_predictions_sha256": manifest["frozen_predictions_sha256"], "test_reselection": False})
    print(summary[summary.evaluation_axis == "registered_shape"].to_string(index=False))
    log("EVALUATION COMPLETE")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("fit", "evaluate"))
    parser.add_argument("--exports", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    {"fit": fit, "evaluate": evaluate}[args.phase](args.exports.resolve(), args.output.resolve())
