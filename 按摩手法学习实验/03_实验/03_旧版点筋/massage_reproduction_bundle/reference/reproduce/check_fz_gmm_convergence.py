#!/usr/bin/env python3
"""Increase only GMM's EM budget; keep all curve-learning choices frozen."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
import time

sys.dont_write_bytecode = True
import numpy as np
import pandas as pd

import run_fz_benchmark as common
from run_fz_wave_peak_benchmark import METRICS, score_curve, summarize

BUDGETS = (160, 2000)
METHODS = ("GMR", "GMR+DMP")


def fit_gmm_logged(core, x, components, max_iterations):
    """Original EM numerical operations, with explicit stop flags and traces."""
    regularization = 1e-5
    count, dimension = x.shape
    order = np.argsort(x[:, 0])
    groups = np.array_split(order, components)
    means = np.vstack([np.mean(x[group], axis=0) for group in groups])
    global_covariance = np.cov(x, rowvar=False) + np.eye(dimension)*regularization
    covariances = np.stack([
        (np.cov(x[group], rowvar=False) if len(group) > dimension else global_covariance)
        + np.eye(dimension)*regularization for group in groups])
    weights = np.full(components, 1.0/components)
    previous = -np.inf
    trace, converged = [], False
    for iteration in range(1, max_iterations+1):
        weighted_log = np.column_stack([
            np.log(max(weights[index], 1e-12))
            + core.log_gaussian(x, means[index], covariances[index])
            for index in range(components)])
        normalizer = core.logsumexp(weighted_log, axis=1)
        log_likelihood = float(np.sum(normalizer))
        responsibilities = np.exp(weighted_log-normalizer[:, None])
        effective = np.maximum(np.sum(responsibilities, axis=0), 1e-9)
        weights = effective/count
        means = responsibilities.T @ x/effective[:, None]
        for index in range(components):
            difference = x-means[index]
            covariance = (difference.T @ (difference*responsibilities[:, index, None]))/effective[index]
            covariances[index] = covariance + np.eye(dimension)*regularization
        change = float(abs(log_likelihood-previous)) if np.isfinite(previous) else None
        threshold = float(1e-5*(1.0+abs(previous))) if np.isfinite(previous) else None
        converged = bool(iteration > 2 and change <= threshold)
        trace.append({"iteration": iteration, "log_likelihood_before_M_step": log_likelihood,
                      "absolute_LL_change": change, "stopping_threshold": threshold,
                      "relative_LL_change": change/(1+abs(previous)) if change is not None else None,
                      "stopping_condition_met": converged})
        if converged:
            break
        previous = log_likelihood
    model = core.GaussianMixture(weights, means, covariances, log_likelihood, iteration)
    return model, trace, converged


def fit_reference(core, curves, t, k, budget):
    points = core.build_points([y[:, None] for y in curves])
    location, scale = points.mean(axis=0), points.std(axis=0)
    scale[scale < 1e-8] = 1.0
    normalized = (points-location)/scale
    model, trace, converged = fit_gmm_logged(core, normalized, k, budget)
    if budget == 160:
        control = core.fit_gmm(normalized, k, max_iterations=160)
        for name in ("weights", "means", "covariances"):
            np.testing.assert_array_equal(getattr(model, name), getattr(control, name))
        assert model.iterations == control.iterations
    reference, covariance = core.gmr(model, t, location, scale)
    state = {"weights": model.weights.tolist(), "means": model.means.tolist(),
             "covariances": model.covariances.tolist(), "location": location.tolist(), "scale": scale.tolist(),
             "gmr_reference": reference[:, 0].tolist(), "gmr_variance": covariance[:, 0, 0].tolist(),
             "iterations": int(model.iterations), "budget": budget, "converged": converged,
             "stop_reason": "tolerance_met" if converged else "maximum_iterations",
             "last_log_likelihood": model.log_likelihood,
             "last_absolute_LL_change": trace[-1]["absolute_LL_change"],
             "last_stopping_threshold": trace[-1]["stopping_threshold"],
             "instrumentation_matches_original_160": True if budget == 160 else None}
    return reference[:, 0], state, trace


def run(args):
    source, out = args.source.resolve(), args.output.resolve()
    if out.exists() or source == out or source in out.parents:
        raise ValueError("Use a new output directory outside the source archive")
    before = {str(p.relative_to(source)): common.digest(p) for p in source.rglob("*") if p.is_file()}
    for folder in ("data", "models", "traces", "reproduce", "qa", "figures"):
        (out/folder).mkdir(parents=True, exist_ok=True)
    common.write_json(out/"qa/source_snapshot.json", {"sha256": before})
    for path in (Path(__file__), Path(__file__).with_name("FZ_CONVERGENCE_PROTOCOL.md"),
                 Path(__file__).with_name("run_fz_benchmark.py"), Path(__file__).with_name("run_fz_wave_peak_benchmark.py")):
        shutil.copy2(path, out/"reproduce"/path.name)
    core_path = source/"reproduce/train_formal_imitation.py"
    shutil.copy2(core_path, out/"reproduce"/core_path.name)
    core = common.load_core(out/"reproduce"/core_path.name)
    arrays = np.load(source/"data/curves.npz")
    curves, t = arrays["curves_2Hz"], arrays["normalized_time"]
    audit = pd.read_csv(source/"data_audit.csv")
    np.testing.assert_array_equal(arrays["sample_ids"], audit.sample_id.to_numpy(str))
    assert len(curves) == 20 and audit.raw_sha256.nunique() == 20
    for item in audit.itertuples():
        assert common.digest(source/"raw"/item.raw_file) == item.raw_sha256
    shutil.copy2(source/"data/curves.npz", out/"data/curves.npz")
    shutil.copy2(source/"data_audit.csv", out/"data_audit.csv")
    shutil.copy2(source/"splits.json", out/"splits.json")
    splits = json.loads((source/"splits.json").read_text(encoding="utf-8"))["splits"]
    iteration_rows, metric_rows, prediction_rows, encoding_rows = [], [], [], []
    model_checks = []
    for split in splits:
        started = time.perf_counter()
        pool = curves[split["refit"]]
        original = json.loads((source/"models"/f"filter_2_fold_{split['fold']}.json").read_text(encoding="utf-8"))
        frozen = original["references"]["balanced"]
        assert not set(split["refit"]) & set(split["test"])
        for budget in BUDGETS:
            cache, references = {}, {}
            for method in METHODS:
                params = frozen[method]["parameters"]
                k = int(params["components"])
                if k not in cache:
                    cache[k] = fit_reference(core, pool, t, k, budget)
                reference, state, trace = cache[k]
                trace_file = f"budget_{budget}_fold_{split['fold']}_k{k}.csv"
                pd.DataFrame(trace).to_csv(out/"traces"/trace_file, index=False)
                model = {"parameters": params, "gmr": state, "trace_file": trace_file}
                prediction = reference
                if method == "GMR+DMP":
                    dmp = core.fit_dmp(reference, basis_count=int(params["basis_count"]))
                    prediction = core.rollout_dmp(dmp, len(t))[:, 0]
                    model["dmp"] = core.serialize_dmp(dmp)
                    model["encoding_rmse_N"] = float(np.sqrt(np.mean((prediction-reference)**2)))
                    encoding_rows.append({"fold": split["fold"], "budget": budget,
                                          "encoding_rmse_N": model["encoding_rmse_N"]})
                assert np.isfinite(prediction).all()
                model["prediction"] = prediction.tolist()
                if budget == 160:
                    delta = float(np.max(abs(prediction-np.asarray(frozen[method]["prediction"]))))
                    np.testing.assert_allclose(prediction, frozen[method]["prediction"], rtol=0, atol=1e-10)
                    model_checks.append({"fold": split["fold"], "method": method,
                                         "max_old_prediction_difference_N": delta})
                iteration_rows.append({"fold": split["fold"], "method": method, "budget": budget,
                                       "components": k, "basis_count": params.get("basis_count"),
                                       "iterations": state["iterations"], "converged": state["converged"],
                                       "stop_reason": state["stop_reason"],
                                       "last_LL_change": state["last_absolute_LL_change"],
                                       "last_threshold": state["last_stopping_threshold"]})
                references[method] = model
            common.write_json(out/"models"/f"budget_{budget}_fold_{split['fold']}.json", {
                "split": split, "normalized_time": t.tolist(), "cutoff_hz": 2,
                "base_selection": "frozen previous balanced-validation choice", "references": references})
            for index in split["test"]:
                base = {"sample_id": audit.sample_id.iloc[index], "fold": split["fold"], "budget": budget,
                        "interval_reaches_record_end": bool(audit.interval_reaches_record_end.iloc[index])}
                truth = curves[index]
                for method in METHODS:
                    pred = np.asarray(references[method]["prediction"])
                    metric_rows.append({**base, "method": method, **score_curve(pred, truth, t)})
                    prediction_rows.extend({**base, "method": method, "normalized_time": float(x),
                                            "prediction_N": float(y), "target_N": float(z)}
                                           for x, y, z in zip(t, pred, truth))
        print(f"Fold {split['fold']}: budgets 160 and 2000 complete ({time.perf_counter()-started:.1f}s)", flush=True)
    iterations, scores, predictions = pd.DataFrame(iteration_rows), pd.DataFrame(metric_rows), pd.DataFrame(prediction_rows)
    iterations.to_csv(out/"iterations.csv", index=False)
    scores.to_csv(out/"test_metrics.csv", index=False)
    predictions.to_csv(out/"test_predictions.csv", index=False)
    pd.DataFrame(encoding_rows).to_csv(out/"dmp_encoding.csv", index=False)
    summary = summarize(scores, ["method", "budget"])
    summary.to_csv(out/"summary.csv", index=False)
    paired = scores[scores.budget == 2000].merge(scores[scores.budget == 160],
              on=["fold", "method", "sample_id"], suffixes=("_2000", "_160"))
    for metric in METRICS:
        paired[f"delta_{metric}"] = paired[f"{metric}_2000"]-paired[f"{metric}_160"]
    paired.to_csv(out/"paired_changes.csv", index=False)
    assert len(scores) == 80 and len(predictions) == 8080
    assert scores.groupby(["budget", "method"]).size().eq(20).all()
    assert scores.groupby(["budget", "method", "sample_id"]).size().eq(1).all()
    assert np.isfinite(scores[list(METRICS)].to_numpy()).all()
    for key, block in predictions.groupby(["budget", "method", "sample_id"]):
        budget, method, sid = key
        row = scores[(scores.budget == budget) & (scores.method == method) & (scores.sample_id == sid)].iloc[0]
        error = block.prediction_N-block.target_N
        np.testing.assert_allclose(row.rmse_N, np.sqrt(np.mean(error**2)), atol=1e-10)
        np.testing.assert_allclose(row.peak_error_N, abs(block.prediction_N.min()-block.target_N.min()), atol=1e-10)
    for row in iterations.itertuples():
        assert row.converged == (row.last_LL_change <= row.last_threshold)
    after = {str(p.relative_to(source)): common.digest(p) for p in source.rglob("*") if p.is_file()}
    if before != after:
        raise AssertionError("Source archive changed")
    common.write_json(out/"qa/numerical_checks.json", {
        "status": "PASS", "old_160_predictions": model_checks, "EM_operations_match_original": True,
        "split_disjoint": True, "all_20_records_kept": True, "no_residual_correction": True,
        "independent_metrics_verified": True, "stop_flags_verified": True, "source_unchanged": True})
    common.write_json(out/"run_metadata.json", {
        "protocol_sha256": common.digest(Path(__file__).with_name("FZ_CONVERGENCE_PROTOCOL.md")),
        "script_sha256": common.digest(Path(__file__)), "core_sha256": common.digest(core_path),
        "python": sys.version, "numpy": np.__version__, "pandas": pd.__version__, "budgets": list(BUDGETS),
        "cutoff_hz": 2, "same_frozen_parameters": True, "stage": "computed_and_verified",
        "relative_LL_tolerance": 1e-5, "LWR_residual_added": False,
        "robot_control": False, "new_blinded_test": False})
    print(iterations[["fold", "method", "budget", "iterations", "converged"]].to_string(index=False), flush=True)
    print(summary[["method", "budget", "rmse_N_mean", "peak_error_N_mean", "shape_r_mean"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    run(p.parse_args())
