#!/usr/bin/env python3
"""Curve-only developmental benchmark. No hardware, synthetic data or retuning."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import pandas as pd
import scipy

import run_fz_benchmark as old

METHODS = ("Constant", "Mean", "LWR", "GMR", "GMR+DMP")
OBJECTIVES = ("balanced", "rmse_only")
CUTOFFS = (2, 10)
METRICS = ("rmse_N", "peak_error_N", "shape_r", "peak_time_error_pp",
           "high_force_rmse_N", "mae_N", "peak_signed_error_N", "q95_error_N", "range_error_N")


def score_curve(prediction, truth, normalized_time):
    p, y = np.asarray(prediction), np.asarray(truth)
    if p.shape != y.shape or not np.isfinite(p).all() or not np.isfinite(y).all():
        raise ValueError("Invalid metric inputs")
    error = p - y
    flat_p, flat_y = np.ptp(p) < 1e-8, np.ptp(y) < 1e-8
    pi, yi = int(np.argmin(p)), int(np.argmin(y))
    high = y <= np.quantile(y, .20)
    return {
        "rmse_N": float(np.sqrt(np.mean(error**2))),
        "mae_N": float(np.mean(abs(error))),
        "peak_error_N": float(abs(p.min()-y.min())),
        "peak_signed_error_N": float(y.min()-p.min()),
        "shape_r": np.nan if flat_p or flat_y else float(np.corrcoef(p, y)[0, 1]),
        "peak_time_error_pp": np.nan if flat_p or flat_y else float(abs(normalized_time[pi]-normalized_time[yi])*100),
        "high_force_rmse_N": float(np.sqrt(np.mean(error[high]**2))),
        "q95_error_N": float(abs(np.quantile(-p, .95)-np.quantile(-y, .95))),
        "range_error_N": float(abs(np.ptp(p)-np.ptp(y))),
        "true_peak_N": float(-y.min()), "predicted_peak_N": float(-p.min()),
        "true_peak_time_pct": np.nan if flat_y else float(normalized_time[yi]*100),
        "predicted_peak_time_pct": np.nan if flat_p else float(normalized_time[pi]*100),
    }


def validation_cost(prediction, curves, t):
    scores = [score_curve(prediction, y, t) for y in curves]
    rmse = float(np.mean([r["rmse_N"] for r in scores]))
    peak = float(np.mean([r["peak_error_N"] for r in scores]))
    return {"validation_rmse_N": rmse, "validation_peak_error_N": peak,
            "balanced_score_N": .5*rmse + .5*peak, "rmse_only_score_N": rmse}


def param_key(row):
    return (row["method"], row.get("bandwidth", 0), row.get("components", 0), row.get("basis_count", 0))


def candidate_curves(core, train, t):
    yield {"method": "Constant"}, np.full(len(t), train.mean())
    yield {"method": "Mean"}, train.mean(axis=0)
    for h in old.WIDTHS:
        yield {"method": "LWR", "bandwidth": h}, old.lwr(train, t, h)
    for k in old.COMPONENTS:
        ref, state = old.gmr_fit(core, train, t, k)
        info = {"components": k, "gmm_iterations": state["iterations"],
                "gmm_reached_limit": state["reached_iteration_limit"]}
        yield {"method": "GMR", **info}, ref
        for basis in old.BASES:
            dmp = core.fit_dmp(ref, basis_count=basis)
            yield {"method": "GMR+DMP", "basis_count": basis, **info}, core.rollout_dmp(dmp, len(t))[:, 0]


def refit(core, pool, t, parameters, gmr_cache):
    method = parameters["method"]
    result = {"parameters": parameters}
    if method == "Constant":
        prediction = np.full(len(t), pool.mean())
    elif method == "Mean":
        prediction = pool.mean(axis=0)
    elif method == "LWR":
        prediction = old.lwr(pool, t, parameters["bandwidth"])
    else:
        k = parameters["components"]
        if k not in gmr_cache:
            gmr_cache[k] = old.gmr_fit(core, pool, t, k)
        reference, state = gmr_cache[k]
        result["gmr_model"] = state
        if method == "GMR":
            prediction = reference
        else:
            dmp = core.fit_dmp(reference, basis_count=parameters["basis_count"])
            prediction = core.rollout_dmp(dmp, len(t))[:, 0]
            result["dmp_model"] = core.serialize_dmp(dmp)
            result["matched_gmr_reference"] = reference.tolist()
            result["encoding_rmse_N"] = float(np.sqrt(np.mean((prediction-reference)**2)))
    if not np.isfinite(prediction).all():
        raise ValueError("Nonfinite prediction")
    result["prediction"] = prediction.tolist()
    return result


def prepare(source, out):
    audit = pd.read_csv(source / "data_audit.csv")
    if len(audit) != 20 or audit.raw_sha256.nunique() != 20:
        raise ValueError("Expected 20 unique recorded source files")
    t = np.linspace(0, 1, 101)
    all_curves = {c: [] for c in CUTOFFS}
    rows = []
    for item in audit.itertuples():
        path = source / "raw" / item.raw_file
        if old.digest(path) != item.raw_sha256:
            raise ValueError("Source hash mismatch")
        raw = pd.read_csv(path)
        clock = (raw.force_timestamp_us.to_numpy(float)-raw.force_timestamp_us.iloc[0])/1e6
        values = raw.Fz.to_numpy(float)
        lo, hi = int(item.start_row), int(item.stop_row_exclusive)
        if not 0 <= lo < hi <= len(values) or len(values) != item.rows:
            raise ValueError("Invalid inherited interval")
        local_t = (clock[lo:hi]-clock[lo])/(clock[hi-1]-clock[lo])
        if not (np.diff(local_t) > 0).all():
            raise ValueError("Invalid normalized time")
        frame = pd.DataFrame({"time_s": clock, "Fz_raw_N": values,
                              "selected_interval": (np.arange(len(values)) >= lo) & (np.arange(len(values)) < hi)})
        for cutoff in CUTOFFS:
            filtered, _, _ = old.force_filter(clock, values, cutoff)
            curve = np.interp(t, local_t, filtered[lo:hi])
            all_curves[cutoff].append(curve)
            frame[f"Fz_{cutoff}Hz_N"] = filtered
            rows.extend({"sample_id": item.sample_id, "cutoff_hz": cutoff,
                         "normalized_time": float(x), "Fz_N": float(y)} for x, y in zip(t, curve))
        frame.to_csv(out / "data" / f"{item.sample_id}_full.csv", index=False)
        shutil.copy2(path, out / "raw" / path.name)
    all_curves = {c: np.asarray(v) for c, v in all_curves.items()}
    previous = np.load(source / "data" / "fz_curves.npz")
    np.testing.assert_allclose(all_curves[10], previous["curves"], atol=1e-9)
    np.testing.assert_array_equal(audit.sample_id.to_numpy(str), previous["sample_ids"])
    pd.DataFrame(rows).to_csv(out / "normalized_curves.csv", index=False)
    audit.to_csv(out / "data_audit.csv", index=False)
    np.savez_compressed(out / "data" / "curves.npz", normalized_time=t,
                        curves_2Hz=all_curves[2], curves_10Hz=all_curves[10],
                        sample_ids=audit.sample_id.to_numpy(str))
    return all_curves, audit, t


def summarize(scores, columns):
    output = []
    for key, block in scores.groupby(columns, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(columns, key))
        row["n_records"] = len(block)
        for metric in METRICS:
            v = block[metric].dropna()
            row.update({f"{metric}_mean": v.mean(), f"{metric}_sd": v.std(ddof=1),
                        f"{metric}_median": v.median(), f"{metric}_n": len(v)})
        output.append(row)
    return pd.DataFrame(output)


def verify(out, data, audit, splits):
    s = pd.read_csv(out / "test_metrics.csv")
    p = pd.read_csv(out / "test_predictions.csv")
    assert len(s) == 400 and len(p) == 40400
    assert s.groupby(["cutoff_hz", "selection", "method"]).size().eq(20).all()
    assert s.groupby(["cutoff_hz", "selection", "method", "sample_id"]).size().eq(1).all()
    assert s.loc[s.method == "Constant", "shape_r"].isna().all()
    assert s.loc[s.method == "Constant", "peak_time_error_pp"].isna().all()
    assert np.isfinite(s.loc[s.method != "Constant", list(METRICS)].to_numpy()).all()
    assert np.isfinite(p[["target_N", "prediction_N"]].to_numpy()).all()
    for cutoff in CUTOFFS:
        for split in splits:
            sets = [set(split[k]) for k in ("train", "validation", "test")]
            assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
            assert set(split["refit"]) == sets[0] | sets[1]
            state = json.loads((out/"models"/f"filter_{cutoff}_fold_{split['fold']}.json").read_text(encoding="utf-8"))
            pool = data[cutoff][split["refit"]]
            for selection in OBJECTIVES:
                refs = state["references"][selection]
                np.testing.assert_allclose(refs["Mean"]["prediction"], pool.mean(axis=0), atol=1e-10)
                np.testing.assert_allclose(refs["Constant"]["prediction"], pool.mean(), atol=1e-10)
                for m in ("GMR", "GMR+DMP"):
                    location = refs[m]["gmr_model"]["location"]
                    np.testing.assert_allclose(location, [.5, pool.mean()], atol=1e-10)
                for index in split["test"]:
                    sid = audit.sample_id.iloc[index]
                    assert sid not in state["refit_ids"]
    for key, frame in p.groupby(["cutoff_hz", "selection", "method", "sample_id"]):
        c, selection, method, sid = key
        frame = frame.sort_values("normalized_time")
        row = s[(s.cutoff_hz == c) & (s.selection == selection) & (s.method == method) & (s.sample_id == sid)].iloc[0]
        rmse = np.sqrt(np.mean((frame.prediction_N-frame.target_N)**2))
        peak = abs(frame.prediction_N.min()-frame.target_N.min())
        np.testing.assert_allclose([row.rmse_N, row.peak_error_N], [rmse, peak], atol=1e-10)
    old.write_json(out / "qa" / "numerical_checks.json", {
        "status": "PASS", "rows": len(s), "prediction_rows": len(p),
        "checks": ["20 unique sources", "original 10 Hz curves reproduced", "split disjointness",
                   "test once per method/configuration", "mean/refit ownership", "train-only scaler ownership",
                   "finite predictions", "constant shape/time metrics undefined", "independent RMSE and peak recomputation"]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source, out = args.source.resolve(), args.output.resolve()
    if out.exists() or source == out or source in out.parents:
        raise ValueError("Output must be a new directory separate from the old experiment")
    before = {str(p.relative_to(source)): old.digest(p) for p in source.rglob("*") if p.is_file()}
    for folder in ("data", "raw", "models", "reproduce", "figures", "qa"):
        (out / folder).mkdir(parents=True, exist_ok=True)
    for path in (Path(__file__), Path(old.__file__), Path(__file__).with_name("FZ_WAVE_PEAK_PROTOCOL.md")):
        shutil.copy2(path, out / "reproduce" / path.name)
    core_path = source / "reproduce" / "train_formal_imitation.py"
    shutil.copy2(core_path, out / "reproduce" / core_path.name)
    core = old.load_core(out / "reproduce" / core_path.name)
    data, audit, t = prepare(source, out)
    splits_payload = json.loads((source / "splits.json").read_text(encoding="utf-8"))
    splits = splits_payload["splits"]
    old.write_json(out / "splits.json", splits_payload)
    old.write_json(out / "run_metadata.json", {
        "protocol_sha256": old.digest(Path(__file__).with_name("FZ_WAVE_PEAK_PROTOCOL.md")),
        "core_sha256": old.digest(core_path), "script_sha256": old.digest(Path(__file__)),
        "python": sys.version, "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
        "primary_cutoff_hz": 2, "primary_selection": "balanced", "cutoffs": list(CUTOFFS),
        "objectives": list(OBJECTIVES), "methods": list(METHODS), "stage": "computing",
        "developmental_analysis": True, "new_blinded_test": False,
        "data_sign": "native Fz; compression negative", "offset_subtracted": 0,
        "robot_control": False, "IMU_used": False, "stroke_phase_evaluation": False})
    metric_rows, prediction_rows, searches, selections, diagnostics = [], [], [], [], []
    for cutoff in CUTOFFS:
        curves = data[cutoff]
        for split in splits:
            started = time.perf_counter()
            train, validation, pool = (curves[split[k]] for k in ("train", "validation", "refit"))
            costs = [{**params, **validation_cost(ref, validation, t)}
                     for params, ref in candidate_curves(core, train, t)]
            searches.extend({"cutoff_hz": cutoff, "fold": split["fold"], **r} for r in costs)
            refs, cache, gmr_cache = {}, {}, {}
            for objective in OBJECTIVES:
                refs[objective] = {}
                for method in METHODS:
                    chosen = min((r for r in costs if r["method"] == method),
                                 key=lambda r: (r[f"{objective}_score_N"], param_key(r)))
                    key = param_key(chosen)
                    if key not in cache:
                        cache[key] = refit(core, pool, t, chosen, gmr_cache)
                    refs[objective][method] = cache[key]
                    model = cache[key].get("gmr_model", {})
                    selections.append({"cutoff_hz": cutoff, "fold": split["fold"],
                                       "selection": objective, **chosen,
                                       "refit_gmm_iterations": model.get("iterations"),
                                       "refit_gmm_reached_limit": model.get("reached_iteration_limit"),
                                       "encoding_rmse_N": cache[key].get("encoding_rmse_N")})
            # Persist all predictions before evaluating any of this round's test labels.
            old.write_json(out / "models" / f"filter_{cutoff}_fold_{split['fold']}.json", {
                "split": split, "normalized_time": t.tolist(), "cutoff_hz": cutoff,
                "refit_ids": audit.sample_id.iloc[split["refit"]].tolist(), "references": refs})
            for objective in OBJECTIVES:
                for index in split["test"]:
                    sid = audit.sample_id.iloc[index]
                    truth = curves[index]
                    base = {"cutoff_hz": cutoff, "selection": objective, "fold": split["fold"],
                            "sample_id": sid, "interval_reaches_record_end": bool(audit.interval_reaches_record_end.iloc[index])}
                    for method in METHODS:
                        pred = np.asarray(refs[objective][method]["prediction"])
                        metric_rows.append({**base, "method": method, **score_curve(pred, truth, t)})
                        prediction_rows.extend({**base, "method": method, "normalized_time": float(x),
                                                "prediction_N": float(y), "target_N": float(z)}
                                               for x, y, z in zip(t, pred, truth))
                    same = refs[objective]["GMR+DMP"]
                    before_dmp = score_curve(np.asarray(same["matched_gmr_reference"]), truth, t)
                    after_dmp = score_curve(np.asarray(same["prediction"]), truth, t)
                    diag = {**base, "encoding_rmse_N": same["encoding_rmse_N"]}
                    for name in METRICS:
                        diag.update({f"before_{name}": before_dmp[name], f"after_{name}": after_dmp[name],
                                     f"delta_{name}": after_dmp[name]-before_dmp[name]})
                    diagnostics.append(diag)
            print(f"{cutoff} Hz fold {split['fold']}: completed in {time.perf_counter()-started:.1f}s", flush=True)
    scores, predictions = pd.DataFrame(metric_rows), pd.DataFrame(prediction_rows)
    scores.to_csv(out / "test_metrics.csv", index=False)
    predictions.to_csv(out / "test_predictions.csv", index=False)
    pd.DataFrame(searches).to_csv(out / "validation_search.csv", index=False)
    pd.DataFrame(selections).to_csv(out / "selected_parameters.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(out / "matched_dmp_diagnostics.csv", index=False)
    summary = summarize(scores, ["cutoff_hz", "selection", "method"])
    summary.to_csv(out / "summary.csv", index=False)
    primary = summary[(summary.cutoff_hz == 2) & (summary.selection == "balanced")]
    primary.to_csv(out / "primary_summary.csv", index=False)
    summarize(scores, ["cutoff_hz", "selection", "method", "interval_reaches_record_end"]).to_csv(
        out / "exploratory_subgroup_summary.csv", index=False)
    paired = []
    for (c, objective), block in scores.groupby(["cutoff_hz", "selection"]):
        for metric in ("rmse_N", "peak_error_N", "shape_r", "high_force_rmse_N"):
            wide = block.pivot(index="sample_id", columns="method", values=metric)
            for method in METHODS:
                if method == "Mean":
                    continue
                delta = wide[method]-wide.Mean
                valid = delta.dropna()
                win = valid > 1e-10 if metric == "shape_r" else valid < -1e-10
                paired.append({"cutoff_hz": c, "selection": objective, "metric": metric,
                               "method": method, "reference": "Mean", "n": len(valid),
                               "mean_difference": valid.mean(), "median_difference": valid.median(),
                               "wins": int(win.sum()), "ties": int((valid.abs() <= 1e-10).sum())})
    pd.DataFrame(paired).to_csv(out / "paired_comparisons.csv", index=False)
    verify(out, data, audit, splits)
    after = {str(p.relative_to(source)): old.digest(p) for p in source.rglob("*") if p.is_file()}
    if before != after:
        raise AssertionError("Old experiment changed")
    old.write_json(out / "qa" / "source_preservation.json", {"unchanged": True, "sha256": before})
    meta = json.loads((out/"run_metadata.json").read_text(encoding="utf-8"))
    meta["stage"] = "computed_and_verified"
    old.write_json(out/"run_metadata.json", meta)
    print(primary[["method", "rmse_N_mean", "peak_error_N_mean", "shape_r_mean", "peak_time_error_pp_mean"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
