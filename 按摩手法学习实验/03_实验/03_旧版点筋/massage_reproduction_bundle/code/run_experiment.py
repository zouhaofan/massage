"""Three offline waveform-learning steps, with fit and evaluation separated."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

HERE = Path(__file__).resolve().parent
for directory in (HERE.parent, HERE.parent / "force_redesign", HERE):
    sys.path.insert(0, str(directory))
import models
import run_reference_force_benchmark as old
from check_fz_gmm_convergence import fit_gmm_logged, fit_reference
import wave_math as wave

GROUPS = ("A_LWR", "A_BPNN", "A_KMP", "B_LWR", "B_BPNN", "B_KMP",
          "C_FD_KMP", "D0_output", "D_waveform")
OLD_NAMES = dict(zip(GROUPS[:3], old.METHODS))
EXTRA_METRICS = ("slope_rmse_N_per_pct", "local_wave_rmse_N", "local_wave_r",
                 "central_rmse_N", "central_r", "dtw_shape_rmse_N",
                 "central_range_error_N", "local_peak_count_error", "local_trough_count_error")
ALL_METRICS = old.METRICS + EXTRA_METRICS


def stamp():
    return datetime.now(timezone.utc).isoformat()


def log(message):
    print(f"[{stamp()}] {message}", flush=True)


def save(path, obj):
    old.write_json(Path(path), obj)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_dataset(path):
    with np.load(path / "curves.npz", allow_pickle=False) as archive:
        data = {k: archive[k].copy() for k in archive.files}
    manifest = pd.read_csv(path / "manifest.csv")
    assert data["curves"].shape == (15, 201)
    assert np.isfinite(data["curves"]).all()
    np.testing.assert_array_equal(data["sample_ids"].astype(str), manifest.sample_id.to_numpy(str))
    np.testing.assert_array_equal(data["split"].astype(str), manifest.split.to_numpy(str))
    assert manifest.raw_sha256.nunique() == 15 and manifest.complete.all()
    assert (manifest.data_origin == "recorded").all()
    for row in manifest.itertuples():
        assert digest(path / row.raw_file) == row.raw_sha256, row.sample_id
    idx = {name: np.flatnonzero(data["split"] == name) for name in ("train", "validation", "test")}
    assert [len(idx[k]) for k in idx] == [9, 3, 3]
    assert len(set(np.concatenate(list(idx.values())))) == 15
    return data, manifest, idx


def joint_reference(core, curves, t, components):
    slopes = np.gradient(curves, t, axis=1, edge_order=2)
    q = max(float(np.median(curves.std(axis=1))), 1.0) / max(float(np.sqrt(np.mean(slopes**2))), 1.0)
    points = core.build_points([np.column_stack((y, q * dy)) for y, dy in zip(curves, slopes)])
    location, scale = points.mean(axis=0), points.std(axis=0)
    scale[scale < 1e-8] = 1.0
    model, trace, converged = fit_gmm_logged(core, (points - location) / scale, components, 2000)
    mean, covariance = core.gmr(model, t, location, scale)
    state = {"components": components, "q": q, "weights": model.weights.tolist(),
             "means": model.means.tolist(), "covariances": model.covariances.tolist(),
             "location": location.tolist(), "scale": scale.tolist(),
             "converged": converged, "iterations": model.iterations,
             "last_trace": trace[-1], "reference_mean": mean.tolist(),
             "reference_covariance": covariance.tolist()}
    return mean, covariance, q, state, trace


def search(core, train, validation, t, output, raw_scale):
    rows, best = [], {}
    response, homogeneous = models.dmp_operators(t)

    def add(group, params, prediction, slope, state, eligible=True):
        if not np.isfinite(prediction).all():
            raise ValueError(f"Nonfinite candidate in {group}")
        scores = models.validation_scores(prediction, validation, t, raw_scale)
        candidate = len([r for r in rows if r["group"] == group])
        row = {"group": group, "candidate": candidate, "eligible": bool(eligible),
               "parameters_json": json.dumps(params, sort_keys=True), **scores}
        rows.append(row)
        if eligible and (group not in best or scores["objective"] < best[group]["row"]["objective"]):
            best[group] = {"row": row, "parameters": params, "prediction": prediction,
                           "slope": slope, "state": state}

    for h in old.WIDTHS:
        p = models.local_linear(train, t, h)
        add("B_LWR", {"bandwidth": h}, p, np.gradient(p, t, edge_order=2), {"bandwidth": h})

    for k in old.COMPONENTS:
        log(f"Training scalar GMM k={k}")
        mean, state, trace = fit_reference(core, train, t, k, 2000)
        save(output / "models" / f"train_scalar_k{k}.json", state)
        pd.DataFrame(trace).to_csv(output / "traces" / f"train_scalar_k{k}.csv", index=False)
        p, bp = models.fit_bpnn_dmp(mean, t, response, homogeneous, seed=old.SEED, hidden=4, max_nfev=30000)
        add("B_BPNN", {"components": k, "hidden": 4}, p, np.gradient(p, t, edge_order=2),
            {"gmm": state, "bpnn_dmp": bp}, state["converged"] and bp["chosen_success"])
        for length in old.KMP_LENGTH_SCALES:
            for lam in old.KMP_LAMBDAS:
                p, km = old.fit_kmp(t, mean, np.asarray(state["gmr_variance"]), t, length, lam)
                params = {"components": k, "length_scale": length, "lambda": lam}
                add("B_KMP", params, p, np.gradient(p, t, edge_order=2),
                    {"gmm": state, "kmp": km}, state["converged"])
        pd.DataFrame(rows).to_csv(output / "validation_search.csv", index=False)

    for k in old.COMPONENTS:
        log(f"Training joint force/derivative GMM k={k}")
        mean, covariance, q, state, trace = joint_reference(core, train, t, k)
        save(output / "models" / f"train_joint_k{k}.json", state)
        pd.DataFrame(trace).to_csv(output / "traces" / f"train_joint_k{k}.csv", index=False)
        for length in old.KMP_LENGTH_SCALES:
            for lam in old.KMP_LAMBDAS:
                for weight in (.25, 1.0, 4.0):
                    p, slope, km = wave.fit_derivative_kmp(t, mean, covariance, q, length, lam, weight)
                    params = {"components": k, "length_scale": length, "lambda": lam, "derivative_weight": weight}
                    add("C_FD_KMP", params, p, slope, {"gmm": state, "kmp": km}, state["converged"])
        pd.DataFrame(rows).to_csv(output / "validation_search.csv", index=False)

    base = best["C_FD_KMP"]
    for group, weights in (("D0_output", (0.0,)), ("D_waveform", (.25, 1.0, 4.0))):
        for weight in weights:
            for ridge in (.001, .01):
                log(f"Optimizing {group}: waveform_weight={weight}, ridge={ridge}")
                p, slope, state = wave.optimize_waveform(base["prediction"], base["slope"], train, t,
                    base["parameters"]["length_scale"], weight, ridge)
                params = {"waveform_weight": weight, "ridge": ridge}
                add(group, params, p, slope, state, state["success"])
                save(output / "models" / f"candidate_{group}_w{weight}_r{ridge}.json", state)
                log(f"Optimizer: success={state['success']}, steps={state['iterations']}, loss={state['final_loss']:.6f}")
                pd.DataFrame(rows).to_csv(output / "validation_search.csv", index=False)

    selected = {}
    for group in GROUPS[3:]:
        if group not in best:
            raise ValueError(f"No converged candidate for {group}; see saved traces")
        winner = best[group]
        selected[group] = {"parameters": winner["parameters"], "validation": winner["row"]}
        save(output / "models" / f"selected_train_{group}.json", {
            "prediction": winner["prediction"].tolist(), "slope": winner["slope"].tolist(),
            "parameters": winner["parameters"], "state": winner["state"]})
    return selected


def refit(core, pool, t, selected, output):
    pred, slope, states = {}, {}, {}
    response, homogeneous = models.dmp_operators(t)
    scalar = {}
    for group in ("B_BPNN", "B_KMP"):
        k = selected[group]["parameters"]["components"]
        if k not in scalar:
            mean, state, trace = fit_reference(core, pool, t, k, 2000)
            assert state["converged"], "Refit GMM did not converge"
            scalar[k] = (mean, state)
            pd.DataFrame(trace).to_csv(output / "traces" / f"refit_scalar_k{k}.csv", index=False)
    params = selected["B_LWR"]["parameters"]
    pred["B_LWR"] = models.local_linear(pool, t, params["bandwidth"])
    states["B_LWR"] = params
    params = selected["B_BPNN"]["parameters"]
    mean, gm = scalar[params["components"]]
    pred["B_BPNN"], bp = models.fit_bpnn_dmp(mean, t, response, homogeneous,
        seed=old.SEED, hidden=4, max_nfev=30000)
    assert bp["chosen_success"], "Refit BPNN did not converge"
    states["B_BPNN"] = {"gmm": gm, "bpnn_dmp": bp}
    params = selected["B_KMP"]["parameters"]
    mean, gm = scalar[params["components"]]
    pred["B_KMP"], km = old.fit_kmp(t, mean, np.asarray(gm["gmr_variance"]), t,
        params["length_scale"], params["lambda"])
    states["B_KMP"] = {"gmm": gm, "kmp": km}
    for group in pred:
        slope[group] = np.gradient(pred[group], t, edge_order=2)
    params = selected["C_FD_KMP"]["parameters"]
    mean, cov, q, gm, trace = joint_reference(core, pool, t, params["components"])
    assert gm["converged"], "Refit joint GMM did not converge"
    pd.DataFrame(trace).to_csv(output / "traces" / "refit_joint.csv", index=False)
    pred["C_FD_KMP"], slope["C_FD_KMP"], km = wave.fit_derivative_kmp(t, mean, cov, q,
        params["length_scale"], params["lambda"], params["derivative_weight"])
    states["C_FD_KMP"] = {"gmm": gm, "kmp": km}
    for group in ("D0_output", "D_waveform"):
        log(f"Refit {group} on 12 non-test records")
        opt = selected[group]["parameters"]
        pred[group], slope[group], state = wave.optimize_waveform(pred["C_FD_KMP"], slope["C_FD_KMP"],
            pool, t, params["length_scale"], opt["waveform_weight"], opt["ridge"])
        save(output / "models" / f"refit_{group}.json", state)
        assert state["success"], f"Refit optimizer did not converge: {group}"
        states[group] = state
    return pred, slope, states


def correlation(a, b):
    a, b = a - np.mean(a), b - np.mean(b)
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / denominator) if denominator > 1e-10 else float("nan")


def extrema(curve):
    separation = int(round(.08 * (len(curve) - 1)))
    return (find_peaks(curve, prominence=1.0, distance=separation)[0],
            find_peaks(-curve, prominence=1.0, distance=separation)[0])


def score(prediction, target, t):
    result = {k: float(v[0]) for k, v in models.curve_scores(prediction, target, t).items()}
    sigma = .08 * (len(t) - 1)
    lp = prediction - gaussian_filter1d(prediction, sigma, mode="reflect")
    ly = target - gaussian_filter1d(target, sigma, mode="reflect")
    slope_p = np.gradient(prediction, t, edge_order=2) / 100
    slope_y = np.gradient(target, t, edge_order=2) / 100
    central = (t >= .25) & (t <= .85)
    cost, length = wave.hard_dtw(prediction, target, int(round(.1 * (len(t) - 1))))
    peaks_p, troughs_p = extrema(prediction)
    peaks_y, troughs_y = extrema(target)
    result.update(slope_rmse_N_per_pct=float(np.sqrt(np.mean((slope_p - slope_y)**2))),
        local_wave_rmse_N=float(np.sqrt(np.mean((lp - ly)**2))), local_wave_r=correlation(lp, ly),
        central_rmse_N=float(np.sqrt(np.mean((prediction[central] - target[central])**2))),
        central_r=correlation(prediction[central], target[central]),
        dtw_shape_rmse_N=float(np.sqrt(cost / length)),
        central_range_error_N=float(abs(np.ptp(prediction[central]) - np.ptp(target[central]))),
        local_peak_count_error=abs(len(peaks_p) - len(peaks_y)),
        local_trough_count_error=abs(len(troughs_p) - len(troughs_y)))
    return result


def curve_description(y, t):
    central = (t >= .25) & (t <= .85)
    peaks, troughs = extrema(y)
    return {"central_range_N": float(np.ptp(y[central])), "peak_N": float(y.max()),
            "start_N": float(y[0]), "end_N": float(y[-1]),
            "local_peaks": len(peaks), "local_troughs": len(troughs),
            "peak_times_pct": json.dumps((t[peaks] * 100).tolist()),
            "trough_times_pct": json.dumps((t[troughs] * 100).tolist())}


def fit(args):
    dataset, out = args.dataset.resolve(), args.output.resolve()
    if out.exists():
        raise ValueError("Use a new output folder; previous runs will not be overwritten")
    data, manifest, idx = load_dataset(dataset)
    for folder in ("models", "traces", "qa", "figures", "reproduce", "data"):
        (out / folder).mkdir(parents=True, exist_ok=True)
    inputs = {"curves": digest(dataset / "curves.npz"), "manifest": digest(dataset / "manifest.csv"),
              "baseline": digest(args.baseline / "models/frozen_models.json"),
              "core": digest(args.core), "protocol": digest(HERE / "PROTOCOL.md")}
    save(out / "qa" / "inputs_before.json", inputs)
    for name in ("curves.npz", "manifest.csv"):
        shutil.copy2(dataset / name, out / "data" / name)
    shutil.copytree(dataset / "raw", out / "data" / "raw")
    source_paths = [Path(__file__), HERE / "wave_math.py", HERE / "test_wave_math.py", HERE / "PROTOCOL.md",
                    Path(models.__file__), Path(old.__file__), args.core]
    for name in ("check_fz_gmm_convergence.py", "run_fz_benchmark.py", "run_fz_wave_peak_benchmark.py"):
        path = HERE.parent / name
        source_paths.append(path if path.exists() else HERE / name)
    for path in source_paths:
        shutil.copy2(path, out / "reproduce" / path.name)
    source_hashes = {p.name: digest(p) for p in source_paths}
    save(out / "qa/source_hashes.json", source_hashes)
    original = json.loads((args.baseline / "models/frozen_models.json").read_text(encoding="utf-8"))
    t, ids = data["t"], data["sample_ids"].astype(str)
    np.testing.assert_array_equal(t, np.asarray(original["phase"]))
    assert set(original["test_ids"]) == set(ids[idx["test"]])
    expected_pool = np.sort(np.r_[idx["train"], idx["validation"]])
    assert set(original["training_ids"]) == set(ids[expected_pool])
    core = old.load_core(args.core.resolve())
    started = time.monotonic()
    log("Registering nine training records; no test-guided alignment")
    raw_train = data["curves"][idx["train"]]
    train, train_registration = wave.register_curves(raw_train, t, ids[idx["train"]])
    save(out / "models/train_registration.json", train_registration)
    raw_scale = max(float(np.median(raw_train.std(axis=1))), 1.0)
    selected = search(core, train, data["curves"][idx["validation"]], t, out, raw_scale)
    save(out / "selected_parameters.json", selected)
    log("Parameters frozen from validation; refitting on train+validation")
    pool, pool_registration = wave.register_curves(data["curves"][expected_pool], t, ids[expected_pool])
    save(out / "models/refit_registration.json", pool_registration)
    pred, slopes, states = refit(core, pool, t, selected, out)
    for group, name in OLD_NAMES.items():
        pred[group] = np.asarray(original["predictions"][name])
        slopes[group] = np.gradient(pred[group], t, edge_order=2)
        states[group] = {"origin": str(args.baseline), "frozen_sha256": inputs["baseline"], "name": name}
    assert set(pred) == set(GROUPS)
    assert all(p.shape == t.shape and np.isfinite(p).all() for p in pred.values())
    frozen_path = out / "models/frozen_predictions.json"
    save(frozen_path, {"frozen_at": stamp(), "training_ids": ids[expected_pool].tolist(),
        "test_ids": ids[idx["test"]].tolist(), "time": t.tolist(), "groups": list(GROUPS),
        "predictions": {g: pred[g].tolist() for g in GROUPS},
        "analytic_slopes": {g: slopes[g].tolist() for g in GROUPS}, "states": states})
    np.savez_compressed(out / "data/alignment.npz", t=t, train_original=raw_train, train_aligned=train,
                        train_ids=ids[idx["train"]], pool_original=data["curves"][expected_pool],
                        pool_aligned=pool, pool_ids=ids[expected_pool])
    assert inputs["curves"] == digest(dataset / "curves.npz")
    assert inputs["manifest"] == digest(dataset / "manifest.csv")
    assert inputs["baseline"] == digest(args.baseline / "models/frozen_models.json")
    save(out / "fit_manifest.json", {"status": "predictions_frozen_before_test_scoring", "frozen_at": stamp(),
        "frozen_predictions_sha256": digest(frozen_path), "inputs": inputs,
        "train_ids": ids[idx["train"]].tolist(), "validation_ids": ids[idx["validation"]].tolist(),
        "test_ids": ids[idx["test"]].tolist(), "fit_elapsed_s": time.monotonic() - started,
        "python": sys.version, "numpy": np.__version__, "scipy": scipy.__version__,
        "platform": platform.platform(), "test_targets_used_for_fitting_or_selection": False,
        "hardware_used": False, "new_blinded_test": False, "preprocessing": "unchanged 2 Hz; no augmentation"})
    log(f"FIT COMPLETE; frozen predictions: {frozen_path}")


def evaluate(args):
    out = args.output.resolve()
    if (out / "evaluation_manifest.json").exists():
        raise ValueError("Evaluation already exists; inspect it instead of overwriting")
    fit_manifest = json.loads((out / "fit_manifest.json").read_text(encoding="utf-8"))
    frozen_path = out / "models/frozen_predictions.json"
    assert digest(frozen_path) == fit_manifest["frozen_predictions_sha256"]
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    data, manifest, idx = load_dataset(out / "data")
    assert digest(out / "data/curves.npz") == fit_manifest["inputs"]["curves"]
    t = data["t"]
    metric_rows, prediction_rows, description_rows = [], [], []
    for group in GROUPS:
        prediction = np.asarray(frozen["predictions"][group])
        description_rows.append({"group": group, "sample_id": "reference", **curve_description(prediction, t)})
        for i in idx["test"]:
            target = data["curves"][i]
            sid = str(data["sample_ids"][i])
            metric_rows.append({"group": group, "sample_id": sid, **score(prediction, target, t)})
            prediction_rows.extend({"group": group, "sample_id": sid, "time_pct": float(x * 100),
                "prediction_N": float(p), "target_N": float(y)} for x, p, y in zip(t, prediction, target))
    for i in idx["test"]:
        description_rows.append({"group": "test", "sample_id": str(data["sample_ids"][i]),
                                 **curve_description(data["curves"][i], t)})
    metrics = pd.DataFrame(metric_rows)
    predictions = pd.DataFrame(prediction_rows)
    summary_rows = []
    for group in GROUPS:
        block = metrics[metrics.group == group]
        row = {"group": group, "n_test": len(block)}
        for metric in ALL_METRICS:
            row[metric + "_mean"] = float(block[metric].mean())
            row[metric + "_std"] = float(block[metric].std(ddof=1))
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    metrics.to_csv(out / "test_metrics.csv", index=False)
    predictions.to_csv(out / "test_predictions.csv", index=False)
    summary.to_csv(out / "test_summary.csv", index=False)
    pd.DataFrame(description_rows).to_csv(out / "curve_descriptions.csv", index=False)
    assert len(metrics) == 27 and np.isfinite(metrics[list(ALL_METRICS)].to_numpy()).all()
    baseline = pd.read_csv(args.baseline / "test_metrics.csv")
    for group, name in OLD_NAMES.items():
        for sid in fit_manifest["test_ids"]:
            a = metrics[(metrics.group == group) & (metrics.sample_id == sid)].iloc[0]
            b = baseline[(baseline.method == name) & (baseline.sample_id == sid)].iloc[0]
            for metric in old.METRICS:
                np.testing.assert_allclose(a[metric], b[metric], atol=1e-10, rtol=0)
    for (group, sid), block in predictions.groupby(["group", "sample_id"]):
        row = metrics[(metrics.group == group) & (metrics.sample_id == sid)].iloc[0]
        error = block.prediction_N.to_numpy() - block.target_N.to_numpy()
        np.testing.assert_allclose(row.rmse_N, np.sqrt(np.mean(error**2)), atol=1e-12)
        np.testing.assert_allclose(row.mae_N, abs(error).mean(), atol=1e-12)
    registration_checks = {}
    for name in ("train", "refit"):
        state = json.loads((out / f"models/{name}_registration.json").read_text(encoding="utf-8"))
        maps = np.asarray(state["time_maps"])
        assert not set(state["ids"]) & set(fit_manifest["test_ids"])
        assert np.all(np.diff(maps, axis=1) > 0)
        assert np.max(abs(maps - t)) <= .1 + 1e-9
        np.testing.assert_allclose(maps[:, 0], 0, atol=1e-12)
        np.testing.assert_allclose(maps[:, -1], 1, atol=1e-12)
        registration_checks[name] = {"medoid": state["medoid_id"],
            "mean_abs_shift_pct": state["mean_abs_shift_pct"],
            "max_abs_shift_pct": state["maximum_abs_shift_pct"]}
    assert digest(frozen_path) == fit_manifest["frozen_predictions_sha256"]
    save(out / "evaluation_manifest.json", {"status": "computed_and_verified", "evaluated_at": stamp(),
        "frozen_predictions_sha256": digest(frozen_path), "all_27_scores_finite": True,
        "old_baselines_reproduced_exactly": True, "raw_axis_rmse_mae_recomputed": True,
        "test_targets_not_warped": True, "registration_checks": registration_checks,
        "new_blinded_external_test": False, "hardware_used": False})
    log("EVALUATION COMPLETE")
    print(summary[["group", "rmse_N_mean", "peak_error_N_mean", "slope_rmse_N_per_pct_mean",
                   "central_r_mean", "local_wave_r_mean"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("fit", "evaluate"))
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--core", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    (fit if args.mode == "fit" else evaluate)(args)
