#!/usr/bin/env python3
"""Compare three literature-derived force-reference learners on a fixed split.

This script is offline only. It never imports ROS, robot SDKs, or control code.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import platform
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy


HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(PARENT))

import models
from check_fz_gmm_convergence import fit_reference


METHODS = ("LWR", "GMR+BPNN-DMP", "GMR+KMP")
WIDTHS = (0.01, 0.02, 0.035, 0.05, 0.075, 0.10, 0.15, 0.20)
COMPONENTS = (2, 3, 4, 6)
KMP_LENGTH_SCALES = (0.02, 0.04, 0.08, 0.12, 0.20)
KMP_LAMBDAS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
METRICS = ("rmse_N", "mae_N", "peak_error_N", "correlation", "peak_time_error_pct")
SEED = 20260909


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, payload: object) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )


def load_core(path: Path):
    spec = importlib.util.spec_from_file_location("reference_force_legacy_core", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import legacy core: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def rbf_kernel(left: np.ndarray, right: np.ndarray, length_scale: float) -> np.ndarray:
    left = np.asarray(left, dtype=float).reshape(-1, 1)
    right = np.asarray(right, dtype=float).reshape(1, -1)
    if length_scale <= 0:
        raise ValueError("KMP length scale must be positive")
    return np.exp(-0.5 * ((left - right) / length_scale) ** 2)


def fit_kmp(
    reference_time: np.ndarray,
    reference_mean: np.ndarray,
    reference_variance: np.ndarray,
    query_time: np.ndarray,
    length_scale: float,
    regularization: float,
) -> tuple[np.ndarray, dict[str, object]]:
    """Fit scalar KMP mean using a GMR probabilistic reference database."""
    x = np.asarray(reference_time, dtype=float)
    mean = np.asarray(reference_mean, dtype=float)
    variance = np.asarray(reference_variance, dtype=float)
    if not (x.ndim == mean.ndim == variance.ndim == 1 and len(x) == len(mean) == len(variance)):
        raise ValueError("KMP reference arrays must be one-dimensional and aligned")
    if regularization <= 0 or not np.isfinite([x, mean, variance]).all():
        raise ValueError("Invalid KMP inputs")
    variance_floor = max(1e-8, float(np.median(np.maximum(variance, 0.0))) * 1e-6)
    effective_variance = np.maximum(variance, variance_floor)
    kernel = rbf_kernel(x, x, length_scale)
    system = kernel + regularization * np.diag(effective_variance)
    jitter = 1e-10
    system.flat[:: len(system) + 1] += jitter
    coefficients = np.linalg.solve(system, mean)
    prediction = rbf_kernel(np.asarray(query_time, dtype=float), x, length_scale) @ coefficients
    condition_number = float(np.linalg.cond(system))
    if not np.isfinite(prediction).all():
        raise ValueError("KMP produced non-finite values")
    return prediction, {
        "length_scale": float(length_scale),
        "lambda": float(regularization),
        "variance_floor_N2": variance_floor,
        "jitter": jitter,
        "condition_number": condition_number,
        "kernel": "RBF exp(-0.5 * squared_distance / length_scale^2)",
        "input": "normalized_action_time",
    }


def score_rows(method: str, prediction: np.ndarray, targets: np.ndarray, sample_ids: np.ndarray,
               phase: np.ndarray, split: str) -> list[dict[str, object]]:
    scores = models.curve_scores(prediction, targets, phase)
    rows = []
    for index, sample_id in enumerate(sample_ids):
        rows.append({
            "split": split,
            "sample_id": str(sample_id),
            "method": method,
            **{metric: float(scores[metric][index]) for metric in METRICS},
        })
    return rows


def validation_row(method: str, candidate: int, parameters: dict[str, object],
                   prediction: np.ndarray, targets: np.ndarray, phase: np.ndarray,
                   scale: float, state: dict[str, object] | None = None) -> dict[str, object]:
    metrics = models.validation_scores(prediction, targets, phase, scale)
    return {
        "method": method,
        "candidate": candidate,
        "parameters_json": json.dumps(parameters, sort_keys=True),
        **metrics,
        "fit_state_json": json.dumps(state or {}, sort_keys=True),
    }


def select_candidate(rows: list[dict[str, object]]) -> dict[str, object]:
    finite = [row for row in rows if np.isfinite(float(row["objective"]))]
    if not finite:
        raise ValueError("No finite validation candidate")
    return min(finite, key=lambda row: (float(row["objective"]), int(row["candidate"])))


def fit_lwr(train: np.ndarray, phase: np.ndarray, width: float) -> tuple[np.ndarray, dict[str, object]]:
    return models.local_linear(train, phase, width), {"bandwidth": float(width)}


def fit_bpnn_dmp(core, train: np.ndarray, phase: np.ndarray, components: int,
                 response: np.ndarray, homogeneous: np.ndarray) -> tuple[np.ndarray, dict[str, object]]:
    reference, gmr_state, trace = fit_reference(core, train, phase, components, 2000)
    prediction, dmp_state = models.fit_bpnn_dmp(
        reference, phase, response, homogeneous, seed=SEED, hidden=4, max_nfev=30000
    )
    return prediction, {
        "components": int(components),
        "gmm": gmr_state,
        "gmm_trace_last": trace[-1],
        "bpnn_dmp": dmp_state,
    }


def gmr_cache_entry(core, train: np.ndarray, phase: np.ndarray, components: int):
    mean, state, trace = fit_reference(core, train, phase, components, 2000)
    variance = np.asarray(state["gmr_variance"], dtype=float)
    return np.asarray(mean, dtype=float), variance, state, trace[-1]


def search_validation(core, train: np.ndarray, validation: np.ndarray,
                      phase: np.ndarray) -> tuple[pd.DataFrame, dict[str, dict[str, object]]]:
    scale = max(float(np.median(np.std(train, axis=1))), 1.0)
    response, homogeneous = models.dmp_operators(phase)
    rows: list[dict[str, object]] = []

    for candidate, width in enumerate(WIDTHS):
        prediction, state = fit_lwr(train, phase, width)
        rows.append(validation_row("LWR", candidate, {"bandwidth": width}, prediction,
                                   validation, phase, scale, state))

    for candidate, components in enumerate(COMPONENTS):
        prediction, state = fit_bpnn_dmp(core, train, phase, components, response, homogeneous)
        if not state["gmm"]["converged"]:
            continue
        rows.append(validation_row("GMR+BPNN-DMP", candidate,
                                   {"components": components, "hidden": 4}, prediction,
                                   validation, phase, scale, state))

    gmr_cache = {k: gmr_cache_entry(core, train, phase, k) for k in COMPONENTS}
    candidate = 0
    for components in COMPONENTS:
        mean, variance, gmr_state, trace_last = gmr_cache[components]
        if not gmr_state["converged"]:
            continue
        for length_scale in KMP_LENGTH_SCALES:
            for regularization in KMP_LAMBDAS:
                prediction, kmp_state = fit_kmp(
                    phase, mean, variance, phase, length_scale, regularization
                )
                params = {
                    "components": components,
                    "length_scale": length_scale,
                    "lambda": regularization,
                }
                state = {"gmm": gmr_state, "gmm_trace_last": trace_last, "kmp": kmp_state}
                rows.append(validation_row("GMR+KMP", candidate, params, prediction,
                                           validation, phase, scale, state))
                candidate += 1

    frame = pd.DataFrame(rows)
    selected = {}
    for method in METHODS:
        winner = select_candidate(frame[frame.method == method].to_dict("records"))
        selected[method] = {
            "candidate": int(winner["candidate"]),
            "parameters": json.loads(str(winner["parameters_json"])),
            "validation_metrics": {key: float(winner[key]) for key in (*METRICS, "objective")},
        }
    return frame, selected


def refit_selected(core, pool: np.ndarray, phase: np.ndarray,
                   selected: dict[str, dict[str, object]]) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    predictions: dict[str, np.ndarray] = {}
    states: dict[str, object] = {}
    response, homogeneous = models.dmp_operators(phase)

    width = float(selected["LWR"]["parameters"]["bandwidth"])
    predictions["LWR"], states["LWR"] = fit_lwr(pool, phase, width)

    components = int(selected["GMR+BPNN-DMP"]["parameters"]["components"])
    predictions["GMR+BPNN-DMP"], states["GMR+BPNN-DMP"] = fit_bpnn_dmp(
        core, pool, phase, components, response, homogeneous
    )

    params = selected["GMR+KMP"]["parameters"]
    mean, variance, gmr_state, trace_last = gmr_cache_entry(
        core, pool, phase, int(params["components"])
    )
    predictions["GMR+KMP"], kmp_state = fit_kmp(
        phase, mean, variance, phase,
        float(params["length_scale"]), float(params["lambda"]),
    )
    states["GMR+KMP"] = {
        "gmm": gmr_state,
        "gmm_trace_last": trace_last,
        "kmp": kmp_state,
        "gmr_reference": mean.tolist(),
        "gmr_variance": variance.tolist(),
    }
    for method, prediction in predictions.items():
        if prediction.shape != phase.shape or not np.isfinite(prediction).all():
            raise ValueError(f"Invalid final prediction: {method}")
    return predictions, states


def summarize(metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for method in METHODS:
        part = metrics[metrics.method == method]
        row: dict[str, object] = {"method": method, "n_test": len(part)}
        for metric in METRICS:
            row[f"{metric}_mean"] = float(part[metric].mean())
            row[f"{metric}_std"] = float(part[metric].std(ddof=1)) if len(part) > 1 else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def write_report(out: Path, selected: dict[str, dict[str, object]], summary: pd.DataFrame,
                 train_ids: np.ndarray, validation_ids: np.ndarray, test_ids: np.ndarray) -> None:
    lines = [
        "# 三种力度曲线学习方法的固定划分实验",
        "",
        "## 数据与评测口径",
        "",
        f"- 训练集：{len(train_ids)} 条（{', '.join(train_ids)}）",
        f"- 验证集：{len(validation_ids)} 条（{', '.join(validation_ids)}）",
        f"- 测试集：{len(test_ids)} 条（{', '.join(test_ids)}）",
        "- 全部输入均为 2 Hz 低通滤波后的正向按压力，并归一化到 201 个时间点。",
        "- 验证集只用于选参数；选定后用训练集和验证集合并重拟合，测试集只评价一次。",
        "- 当前只有归一化时间和 Fz，因此 KMP 是“动作时间到力度”的适配实验，不是原论文的位置到力度完整复现。",
        "",
        "## 验证集选定参数",
        "",
    ]
    for method in METHODS:
        lines.append(f"- **{method}**：`{json.dumps(selected[method]['parameters'], ensure_ascii=False)}`")
    lines.extend(["", "## 测试集结果（均值 ± 样本标准差，n=3）", ""])
    lines.append("| 方法 | RMSE/N | MAE/N | 峰值误差/N | 相关系数 | 峰值时刻误差/% |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    for row in summary.itertuples():
        lines.append(
            f"| {row.method} | {row.rmse_N_mean:.3f} ± {row.rmse_N_std:.3f} | "
            f"{row.mae_N_mean:.3f} ± {row.mae_N_std:.3f} | "
            f"{row.peak_error_N_mean:.3f} ± {row.peak_error_N_std:.3f} | "
            f"{row.correlation_mean:.3f} ± {row.correlation_std:.3f} | "
            f"{row.peak_time_error_pct_mean:.2f} ± {row.peak_time_error_pct_std:.2f} |"
        )
    lines.extend([
        "",
        "## 解释边界",
        "",
        "三种方法在当前输入下都输出一条群体参考力度曲线，再与每条未见测试记录比较。",
        "测试集只有同一受试者、同一天的 3 条内部记录，结果仅用于开发比较，不能据此宣称跨受试者泛化或临床有效。",
        "本实验未调用机器人，也未评价闭环力控制的实际跟踪误差。",
    ])
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(dataset: Path, output: Path, core_path: Path) -> None:
    dataset = dataset.resolve()
    output = output.resolve()
    core_path = core_path.resolve()
    if output.exists():
        raise ValueError("Output directory already exists; use a new path")
    for folder in ("data", "models", "reproduce", "qa", "figures"):
        (output / folder).mkdir(parents=True, exist_ok=True)

    arrays = np.load(dataset / "curves.npz")
    manifest = pd.read_csv(dataset / "manifest.csv")
    curves = np.asarray(arrays["curves"], dtype=float)
    phase = np.asarray(arrays["t"], dtype=float)
    sample_ids = arrays["sample_ids"].astype(str)
    splits = arrays["split"].astype(str)
    if curves.shape != (15, 201) or phase.shape != (201,):
        raise ValueError("Unexpected dataset shape")
    if not np.array_equal(sample_ids, manifest.sample_id.to_numpy(str)):
        raise ValueError("Manifest and array order differ")
    if not np.array_equal(splits, manifest.split.to_numpy(str)):
        raise ValueError("Manifest and split array differ")
    if manifest.raw_sha256.nunique() != 15 or not manifest.complete.all():
        raise ValueError("Dataset must contain 15 unique complete recordings")
    if not (manifest.data_origin == "recorded").all():
        raise ValueError("Synthetic data are not permitted in this benchmark")
    for item in manifest.itertuples():
        if sha256(dataset / item.raw_file) != item.raw_sha256:
            raise ValueError(f"Raw data hash mismatch: {item.sample_id}")
    split_indices = {name: np.flatnonzero(splits == name) for name in ("train", "validation", "test")}
    if [len(split_indices[name]) for name in ("train", "validation", "test")] != [9, 3, 3]:
        raise ValueError("Expected fixed 9/3/3 split")
    if set(split_indices["train"]) & set(split_indices["validation"]) or \
            set(split_indices["train"]) & set(split_indices["test"]) or \
            set(split_indices["validation"]) & set(split_indices["test"]):
        raise ValueError("Split leakage")

    shutil.copy2(dataset / "curves.npz", output / "data" / "curves.npz")
    shutil.copy2(dataset / "manifest.csv", output / "data" / "manifest.csv")
    shutil.copy2(Path(__file__), output / "reproduce" / Path(__file__).name)
    shutil.copy2(HERE / "models.py", output / "reproduce" / "models.py")
    shutil.copy2(PARENT / "check_fz_gmm_convergence.py", output / "reproduce" / "check_fz_gmm_convergence.py")
    shutil.copy2(PARENT / "run_fz_benchmark.py", output / "reproduce" / "run_fz_benchmark.py")
    shutil.copy2(core_path, output / "reproduce" / core_path.name)

    core = load_core(core_path)
    train, validation, test = (split_indices[name] for name in ("train", "validation", "test"))
    started = time.time()
    validation_table, selected = search_validation(core, curves[train], curves[validation], phase)
    validation_table.to_csv(output / "validation_search.csv", index=False)
    write_json(output / "selected_parameters.json", selected)

    pool = np.sort(np.r_[train, validation])
    if set(pool) & set(test):
        raise ValueError("Test records entered refit pool")
    predictions, states = refit_selected(core, curves[pool], phase, selected)
    write_json(output / "models" / "frozen_models.json", {
        "training_ids": sample_ids[pool].tolist(),
        "test_ids": sample_ids[test].tolist(),
        "phase": phase.tolist(),
        "predictions": {key: value.tolist() for key, value in predictions.items()},
        "states": states,
    })

    metric_rows: list[dict[str, object]] = []
    prediction_rows: list[dict[str, object]] = []
    for method in METHODS:
        prediction = predictions[method]
        metric_rows.extend(score_rows(method, prediction, curves[test], sample_ids[test], phase, "test"))
        for sample_index in test:
            prediction_rows.extend({
                "sample_id": str(sample_ids[sample_index]),
                "method": method,
                "normalized_time": float(t),
                "prediction_N": float(p),
                "target_N": float(y),
            } for t, p, y in zip(phase, prediction, curves[sample_index]))
    metrics = pd.DataFrame(metric_rows)
    prediction_frame = pd.DataFrame(prediction_rows)
    summary = summarize(metrics)
    metrics.to_csv(output / "test_metrics.csv", index=False)
    prediction_frame.to_csv(output / "test_predictions.csv", index=False)
    summary.to_csv(output / "test_summary.csv", index=False)

    if len(metrics) != 9 or not metrics.groupby("method").size().eq(3).all():
        raise AssertionError("Each method must be tested on exactly three records")
    if not np.isfinite(metrics[list(METRICS)].to_numpy()).all():
        raise AssertionError("Non-finite test metric")
    for (method, sample_id), block in prediction_frame.groupby(["method", "sample_id"], sort=False):
        row = metrics[(metrics.method == method) & (metrics.sample_id == sample_id)].iloc[0]
        error = block.prediction_N.to_numpy() - block.target_N.to_numpy()
        np.testing.assert_allclose(row.rmse_N, np.sqrt(np.mean(error**2)), atol=1e-12)
    write_report(output, selected, summary, sample_ids[train], sample_ids[validation], sample_ids[test])

    write_json(output / "qa" / "numerical_checks.json", {
        "status": "PASS",
        "dataset_shape": list(curves.shape),
        "split_counts": {key: len(value) for key, value in split_indices.items()},
        "split_disjoint": True,
        "unique_raw_hashes": int(manifest.raw_sha256.nunique()),
        "all_recorded": bool((manifest.data_origin == "recorded").all()),
        "test_used_for_parameter_selection": False,
        "test_metrics_recomputed": True,
    })
    write_json(output / "run_metadata.json", {
        "status": "computed_and_verified",
        "dataset": str(dataset),
        "dataset_curves_sha256": sha256(dataset / "curves.npz"),
        "dataset_manifest_sha256": sha256(dataset / "manifest.csv"),
        "script_sha256": sha256(Path(__file__)),
        "core_sha256": sha256(core_path),
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "seed": SEED,
        "cutoff_hz": 2,
        "normalized_points": len(phase),
        "methods": list(METHODS),
        "validation_only_for_parameter_selection": True,
        "test_used_once_after_refit": True,
        "hardware_used": False,
        "new_blinded_external_test": False,
        "kmp_adaptation": "normalized action time to Fz; no scanning position is present",
        "elapsed_s": time.time() - started,
    })
    print(summary.to_string(index=False), flush=True)
    print(f"Output: {output}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--core", type=Path, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(args.dataset, args.output, args.core)
