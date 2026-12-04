"""Bounded loss diagnostics and validation-only refinement of frozen FSR-KMP."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import shutil
from datetime import datetime, timezone
import unittest

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import check_grad

import wave_math as wave
from recompute_unified_metrics import curve_metrics, markdown_table

HERE = Path(__file__).resolve().parent
FIELDS = ("rmse_N", "central_r", "f1")
WEIGHTS = {"weak_original": (.01, .05, .25, 1.), "fixed_time_local": (.01, .05, .25, 1., 4.)}
RIDGE = .01


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def log(message):
    print(f"[{now()}] {message}", flush=True)


def scores(prediction, targets, t):
    rows = [curve_metrics(prediction, y, t)[0] for y in targets]
    return {key: float(np.mean([r[key] for r in rows])) for key in FIELDS}


def feasible(row, reference):
    return bool(row["success"] and row["rmse_N"] <= reference["rmse_N"] + 1e-6
                and row["central_r"] >= reference["central_r"] - 1e-6
                and row["f1"] >= reference["f1"] - 1e-6)


def fixed_problem(base, base_slope, curves, t, length, weight):
    basis, dbasis = wave.kernel_basis(t, length)
    force_scale = max(float(np.median(curves.std(axis=1))), 1.)
    slopes = np.gradient(curves, t, axis=1, edge_order=2)
    slope_scale = max(float(np.sqrt(np.mean(slopes**2))), 1.)
    n = len(t)
    smoothing = gaussian_filter1d(np.eye(n), sigma=.05 * (n - 1), axis=0, mode="nearest")
    highpass = np.eye(n) - smoothing
    local_targets = curves @ highpass.T
    local_scale = max(float(np.median(local_targets.std(axis=1))), .5)
    local_basis, local_base = highpass @ basis, highpass @ base
    matrix = basis.T @ basis / n / force_scale**2 + .25 * dbasis.T @ dbasis / n / slope_scale**2
    rhs = basis.T @ (curves.mean(axis=0) - base) / n / force_scale**2
    rhs += .25 * dbasis.T @ (slopes.mean(axis=0) - base_slope) / n / slope_scale**2
    matrix += weight * local_basis.T @ local_basis / n / local_scale**2
    rhs += weight * local_basis.T @ (local_targets.mean(axis=0) - local_base) / n / local_scale**2
    matrix += RIDGE * np.eye(basis.shape[1]) / force_scale**2

    def objective(w):
        error = base + basis @ w - curves
        slope_error = base_slope + dbasis @ w - slopes
        local_error = local_base + local_basis @ w - local_targets
        value = (np.mean(error**2) / force_scale**2 + .25 * np.mean(slope_error**2) / slope_scale**2
                 + weight * np.mean(local_error**2) / local_scale**2 + RIDGE * (w @ w) / force_scale**2)
        return float(value), 2 * (matrix @ w - rhs)

    return matrix, rhs, basis, dbasis, objective, {
        "length_scale": length, "local_smoothing_fraction": .05, "force_scale_N": force_scale,
        "slope_scale": slope_scale, "local_scale_N": local_scale,
        "basis_rank": basis.shape[1], "ridge": RIDGE, "waveform_weight": weight}


def solve_fixed(base, slope, curves, t, length, weight):
    matrix, rhs, basis, dbasis, objective, metadata = fixed_problem(base, slope, curves, t, length, weight)
    w = cho_solve(cho_factor(matrix, lower=True), rhs)
    value, gradient = objective(w)
    residual = float(np.linalg.norm(gradient))
    assert residual < 1e-8
    metadata.update({"success": True, "weights": w.tolist(), "loss": value,
                     "gradient_norm": residual, "solver": "positive-definite linear solve"})
    return base + basis @ w, slope + dbasis @ w, metadata


class FixedLossTests(unittest.TestCase):
    def setUp(self):
        self.t = np.linspace(0, 1, 41)
        self.base = 20 + 2 * np.sin(4 * np.pi * self.t)
        self.slope = np.gradient(self.base, self.t, edge_order=2)
        self.curves = np.array([self.base + np.sin(6 * np.pi * self.t) + c for c in (-.5, 0, .5)])

    def test_gradient(self):
        _, _, basis, _, f, _ = fixed_problem(self.base, self.slope, self.curves, self.t, .04, .25)
        w = np.linspace(-.2, .3, basis.shape[1])
        error = check_grad(lambda x: f(x)[0], lambda x: f(x)[1], w)
        self.assertLess(error, 1e-5)

    def test_stationary_solution(self):
        p, d, state = solve_fixed(self.base, self.slope, self.curves, self.t, .04, 1.)
        self.assertLess(state["gradient_norm"], 1e-8)
        self.assertTrue(np.isfinite([p, d]).all())

    def test_input_not_mutated(self):
        original = self.curves.copy()
        solve_fixed(self.base, self.slope, self.curves, self.t, .04, .25)
        np.testing.assert_array_equal(original, self.curves)


def components(base, slope, curves, t, state):
    basis, dbasis = wave.kernel_basis(t, state["length_scale"])
    w = np.array(state["weights"])
    p, d = base + basis @ w, slope + dbasis @ w
    scale, slope_scale = state["force_scale_N"], state["slope_scale"]
    targets_d = np.gradient(curves, t, axis=1, edge_order=2)
    force = np.mean((p - curves)**2) / scale**2
    derivative = .25 * np.mean((d - targets_d)**2) / slope_scale**2
    ridge = state["ridge"] * np.sum(w**2) / scale**2
    shape, timing, gs, gt = wave.shape_time_value_gradient(p / scale, curves / scale)
    gf = 2 * basis.T @ (p - curves).mean(axis=0) / len(t) / scale**2
    gf += .5 * dbasis.T @ (d - targets_d).mean(axis=0) / len(t) / slope_scale**2
    gf += 2 * state["ridge"] * w / scale**2
    gw = .5 * state["waveform_weight"] * basis.T @ (gs + gt) / scale
    norm_product = np.linalg.norm(gf) * np.linalg.norm(gw)
    return {"force_fit": float(force), "slope_fit": float(derivative), "ridge": float(ridge),
            "shape": shape, "timing": timing, "weighted_wave": .5 * state["waveform_weight"] * (shape + timing),
            "data_plus_ridge": float(force + derivative + ridge),
            "data_gradient_norm": float(np.linalg.norm(gf)), "wave_gradient_norm": float(np.linalg.norm(gw)),
            "gradient_cosine": float(gf @ gw / norm_product) if norm_product > 1e-12 else None,
            "total_gradient_norm": float(np.linalg.norm(gf + gw))}, p


def fit(source, out):
    if out.exists():
        raise ValueError("Do not overwrite an existing run")
    for folder in ("models", "qa", "reproduce"):
        (out / folder).mkdir(parents=True, exist_ok=True)
    protocol = HERE / "WAVE_LOSS_REFINEMENT_PROTOCOL.md"
    inputs = [source / "data/alignment_fit.npz", source / "models/selected_train_C_FD_KMP.json",
              source / "models/selected_train_D0_output.json", source / "models/selected_train_D_waveform.json",
              source / "models/frozen_predictions.json", protocol, HERE / "wave_math.py"]
    hashes = {str(p): sha(p) for p in inputs}
    save(out / "input_hashes.json", hashes)
    shutil.copy2(protocol, out / "PROTOCOL.md")
    for p in (Path(__file__), HERE / "wave_math.py", HERE / "recompute_unified_metrics.py", HERE / "extrema_metrics.py"):
        shutil.copy2(p, out / "reproduce" / p.name)
    from test_wave_math import WaveMathTest
    from test_extrema_metrics import ExtremaMetricTest
    suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromTestCase(c) for c in (FixedLossTests, WaveMathTest, ExtremaMetricTest))
    stream = io.StringIO()
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    (out / "qa/unit_tests.txt").write_text(stream.getvalue(), encoding="utf-8")
    assert result.wasSuccessful(), stream.getvalue()
    log(f"{result.testsRun} mathematical tests passed")
    archive = np.load(inputs[0], allow_pickle=False)
    t, train, validation = archive["t"], archive["train_aligned"], archive["validation_aligned"]
    assert train.shape == (9, 201) and validation.shape == (3, 201)
    assert set(archive["validation_ids"].astype(str)) == {"D10", "D12", "D13"}
    joint, none, old_full = (read(inputs[i]) for i in (1, 2, 3))
    base, slope = np.array(joint["prediction"]), np.array(joint["slope"])
    length = joint["parameters"]["length_scale"]
    assert length == .02 and none["parameters"]["ridge"] == RIDGE and old_full["parameters"]["ridge"] == RIDGE
    old_validation = []
    diagnostic = []
    for key, frozen in (("no_extra_loss", none), ("original_wave_loss", old_full)):
        terms, reconstructed = components(base, slope, train, t, frozen["state"])
        np.testing.assert_allclose(reconstructed, frozen["prediction"], atol=1e-8, rtol=0)
        diagnostic.append({"variant": key, **terms})
        old_validation.append({"variant": key, **scores(reconstructed, validation, t)})
    pd.DataFrame(diagnostic).to_csv(out / "training_loss_diagnostics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(old_validation).to_csv(out / "old_validation_unified_metrics.csv", index=False, encoding="utf-8-sig")
    reference = scores(none["prediction"], validation, t)
    rows = [{"family": "none", "weight": 0., "success": True, "eligible": True, **reference}]
    for family, weights in WEIGHTS.items():
        for weight in weights:
            log(f"TRAIN only: {family}, weight={weight}")
            if family == "weak_original":
                prediction, derivative, state = wave.optimize_waveform(base, slope, train, t, length, weight, RIDGE)
            else:
                prediction, derivative, state = solve_fixed(base, slope, train, t, length, weight)
            row = {"family": family, "weight": weight, "success": bool(state["success"]), **scores(prediction, validation, t)}
            row["eligible"] = feasible(row, reference)
            rows.append(row)
            save(out / "models" / f"train_{family}_{weight:g}.json", {
                "prediction": prediction.tolist(), "slope": derivative.tolist(), "state": state, "validation": row})
            pd.DataFrame(rows).to_csv(out / "validation_search.csv", index=False, encoding="utf-8-sig")
            log(f"Finished {family} {weight}: success={row['success']}, eligible={row['eligible']}")
    selected = {}
    for family in WEIGHTS:
        candidates = [r for r in rows if r["family"] in ("none", family) and r["eligible"]]
        selected[family] = min(candidates, key=lambda r: (r["rmse_N"], r["weight"]))
    winner_family = min(selected, key=lambda f: (selected[f]["rmse_N"], selected[f]["weight"], f))
    selection = {"selected_at": now(), "selected": selected, "recommended_family": winner_family,
                 "validation_reference": reference, "test_targets_read": False,
                 "rule": "no degradation in all three validation means; then minimum validation RMSE; zero fallback"}
    save(out / "selection.json", selection)
    log("Selection frozen before test access; refitting only selected candidates")
    previous = read(inputs[4])
    pool = archive["pool_aligned"]
    assert pool.shape == (12, 201)
    base = np.array(previous["predictions"]["C_FD_KMP"])
    slope = np.array(previous["analytic_slopes"]["C_FD_KMP"])
    prediction = {"gmr_kmp": previous["predictions"]["B_KMP"],
                  "no_extra_loss": previous["predictions"]["D0_output"],
                  "original_wave_loss": previous["predictions"]["D_waveform"]}
    states = {}
    for family, chosen in selected.items():
        if chosen["family"] == "none":
            prediction[family] = prediction["no_extra_loss"]
            states[family] = {"success": True, "selected_weight": 0., "reused_no_extra_loss": True}
        else:
            log(f"REFIT12 only: {family}, weight={chosen['weight']}")
            if family == "weak_original":
                p, d, state = wave.optimize_waveform(base, slope, pool, t, length, chosen["weight"], RIDGE)
            else:
                p, d, state = solve_fixed(base, slope, pool, t, length, chosen["weight"])
            save(out / "models" / f"refit_{family}.json", state)
            assert state["success"], "Refit failed; retain failure and do not choose based on test"
            prediction[family], states[family] = p.tolist(), state
    save(out / "models/frozen_predictions.json", {"frozen_at": now(), "predictions": prediction,
         "states": states, "time": t.tolist(), "selection_sha256": sha(out / "selection.json")})
    assert all(sha(Path(p)) == h for p, h in hashes.items())
    save(out / "fit_manifest.json", {"status": "FROZEN_BEFORE_TEST_ACCESS", "frozen_at": now(),
         "frozen_predictions_sha256": sha(out / "models/frozen_predictions.json"), "tests_passed": result.testsRun,
         "selected_parameters_sha256": sha(out / "selection.json"), "protocol_sha256": sha(protocol),
         "test_targets_used_for_selection": False, "template_changed": False, "new_blind_test": False,
         "source_hashes_unchanged": True, "hardware_used": False})
    log(f"FIT COMPLETE: {out}")


def evaluate(source, out):
    if (out / "evaluation_manifest.json").exists():
        raise ValueError("This run is already evaluated; no iterative test selection")
    manifest = read(out / "fit_manifest.json")
    frozen = read(out / "models/frozen_predictions.json")
    assert sha(out / "models/frozen_predictions.json") == manifest["frozen_predictions_sha256"]
    assert sha(out / "selection.json") == manifest["selected_parameters_sha256"]
    test_file = source / "data/alignment_test.npz"
    archive = np.load(test_file, allow_pickle=False)
    t, ids = archive["t"], archive["ids"].astype(str)
    np.testing.assert_array_equal(t, frozen["time"])
    assert set(ids) == {"D04", "D11", "D20"}
    rows = []
    for axis, targets in (("registered_shape", archive["aligned"]), ("raw_time", archive["original"])):
        for group, prediction in frozen["predictions"].items():
            for sid, y in zip(ids, targets):
                rows.append({"evaluation_axis": axis, "group": group, "sample_id": sid, **curve_metrics(prediction, y, t)[0]})
    scores_frame = pd.DataFrame(rows)
    scores_frame.to_csv(out / "scores_per_record.csv", index=False, encoding="utf-8-sig")
    summary = []
    for (axis, group), block in scores_frame.groupby(["evaluation_axis", "group"], sort=False):
        row = {"evaluation_axis": axis, "group": group, "records": len(block)}
        for key in (*FIELDS, "extrema_mae_N", "mae_N", "peak_error_N"):
            row[key + "_mean"] = float(block[key].mean())
            row[key + "_sd"] = float(block[key].std(ddof=1))
        for key in ("matched_events", "missed_events", "extra_events"):
            row[key + "_total"] = int(block[key].sum())
        summary.append(row)
    summary = pd.DataFrame(summary)
    summary.to_csv(out / "summary_metrics.csv", index=False, encoding="utf-8-sig")
    unified = pd.read_csv(source.parent / "point15_unified_metrics_2026-09-10/scores_per_record.csv")
    checks = {"gmr_kmp": "gmr_kmp", "no_extra_loss": "joint_output_gmr_kmp", "original_wave_loss": "joint_waveform_gmr_kmp"}
    for group, original in checks.items():
        left = scores_frame[scores_frame.group == group].sort_values(["evaluation_axis", "sample_id"])
        right = unified[unified.group == original].sort_values(["evaluation_axis", "sample_id"])
        np.testing.assert_allclose(left[list(FIELDS)], right[list(FIELDS)], atol=1e-10, rtol=0)
    hashes = read(out / "input_hashes.json")
    assert all(sha(Path(p)) == h for p, h in hashes.items())
    save(out / "evaluation_manifest.json", {"status": "PASS", "evaluated_at": now(),
         "same_original_metrics": True, "no_test_reselection": True,
         "source_hashes_unchanged": True, "test_sha256": sha(test_file), "records_scored": len(rows),
         "frozen_predictions_sha256": manifest["frozen_predictions_sha256"]})
    print(summary[summary.evaluation_axis == "registered_shape"].to_string(index=False))
    log("EVALUATION COMPLETE; selection unchanged")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("fit", "evaluate"))
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    {"fit": fit, "evaluate": evaluate}[args.phase](args.source.resolve(), args.output.resolve())
