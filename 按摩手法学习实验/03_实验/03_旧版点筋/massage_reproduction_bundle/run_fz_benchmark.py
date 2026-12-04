#!/usr/bin/env python3
"""Reproducible Fz-only comparison; no robot, ROS, IMU or augmentation calls."""
from __future__ import annotations

import argparse
import hashlib
import html
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

METHODS = ("Mean", "LWR", "GMR+DMP")
LABELS = {"Mean": "相位平均", "LWR": "LWR", "GMR+DMP": "GMR + DMP"}
COLORS = {"Mean": "#697681", "LWR": "#176A9B", "GMR+DMP": "#C46632"}
WIDTHS = (0.025, 0.05, 0.10, 0.20)
COMPONENTS = (2, 3, 4, 5)
BASES = (15, 35, 55)
SEED = 20260908


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, payload):
    Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2,
                                    allow_nan=False), encoding="utf-8")


def load_core(path):
    spec = importlib.util.spec_from_file_location("fz_legacy_core", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def make_splits(group_ids, seed=SEED):
    groups = np.asarray(group_ids)
    if len(groups) != 20 or len(set(groups)) != 20:
        raise ValueError("Expected twenty distinct source-file groups")
    blocks = np.random.default_rng(seed).permutation(20).reshape(5, 4)
    output = []
    for k in range(5):
        test = sorted(blocks[k].tolist())
        validation = sorted(blocks[(k + 1) % 5].tolist())
        training = sorted(set(range(20)) - set(test) - set(validation))
        output.append({"fold": k + 1, "train": training, "validation": validation,
                       "test": test, "refit": sorted(training + validation)})
    return output


def force_filter(t, fz, cutoff=10.0):
    if not np.isfinite(t).all() or not np.isfinite(fz).all():
        raise ValueError("Nonfinite force observations require review")
    delta = np.diff(t)
    if len(t) < 40 or np.any(delta <= 0):
        raise ValueError("Short recording or nonmonotonic force clock")
    step = float(np.median(delta))
    if delta.max() > 0.050 or 1 / step <= 2 * cutoff:
        raise ValueError("Force sampling gap or frequency requires review")
    grid = np.linspace(t[0], t[-1], int(round((t[-1] - t[0]) / step)) + 1)
    fs = 1 / float(grid[1] - grid[0])
    filtered = sosfiltfilt(butter(4, cutoff, fs=fs, output="sos"),
                         np.interp(grid, t, fz))
    return np.interp(t, grid, filtered), fs, float(delta.max())


def prepare(source, prior, output, sign):
    manifest = pd.read_csv(source / "manifest.csv")
    boundaries = pd.read_csv(prior / "cleaning_manifest.csv").set_index("sample_id")
    if len(manifest) != 20 or not (manifest.data_origin == "recorded").all():
        raise ValueError("Only the twenty genuine point records are permitted")
    if manifest.group_id.nunique() != 20 or manifest.raw_sha256.nunique() != 20:
        raise ValueError("Duplicate source groups or hashes")
    phase = np.linspace(0, 1, 101)
    curves, raw_curves, records, rows = [], [], [], []
    for item in manifest.itertuples():
        path = source / item.raw_copy
        if digest(path) != item.raw_sha256:
            raise ValueError(f"Source hash changed: {item.sample_id}")
        raw = pd.read_csv(path)
        old = boundaries.loc[item.sample_id]
        if old.raw_sha256 != item.raw_sha256 or old.nonfinite_rows_removed != 0:
            raise ValueError("Historical row mapping is not valid")
        if len(raw) != old.raw_rows or old.raw_rows != old.clean_rows:
            raise ValueError("Historical boundary indices require remapping")
        t = (raw.force_timestamp_us.to_numpy(float) - raw.force_timestamp_us.iloc[0]) / 1e6
        original = raw.Fz.to_numpy(float)
        filtered, fs, max_gap = force_filter(t, original)
        low, high = int(old.start_row), int(old.stop_row_exclusive)
        if not (0 <= low < high <= len(raw)):
            raise ValueError("Invalid historical interval")
        selected_t = t[low:high]
        local_phase = (selected_t - selected_t[0]) / (selected_t[-1] - selected_t[0])
        if not np.all(np.diff(local_phase) > 0):
            raise ValueError("Nonmonotonic normalized time")
        curve = np.interp(phase, local_phase, filtered[low:high]) * sign
        raw_curve = np.interp(phase, local_phase, original[low:high]) * sign
        curves.append(curve)
        raw_curves.append(raw_curve)
        initial = float(np.median(original[t <= 0.25]))
        record = {"sample_id": item.sample_id, "group_id": item.group_id,
                  "raw_file": path.name, "raw_sha256": item.raw_sha256,
                  "rows": len(raw), "removed_rows": 0, "sample_rate_hz": fs,
                  "max_force_gap_s": max_gap, "raw_initial_median_N": initial,
                  "raw_min_N": float(original.min()), "raw_max_N": float(original.max()),
                  "raw_end_median_N": float(np.median(original[-25:])),
                  "start_row": low, "stop_row_exclusive": high,
                  "local_start_s": float(selected_t[0]), "local_end_s": float(selected_t[-1]),
                  "local_duration_s": float(selected_t[-1] - selected_t[0]),
                  "interval_reaches_record_end": high == len(raw),
                  "historical_record_end_loaded": bool(old.record_end_loaded),
                  "output_sign": sign, "offset_subtracted_N": 0.0}
        records.append(record)
        full = pd.DataFrame({"time_s": t, "Fz_raw_N": original,
                             "Fz_filtered_N": filtered, "analysis_force_N": sign * filtered,
                             "selected_interval": (np.arange(len(t)) >= low) & (np.arange(len(t)) < high)})
        full.to_csv(output / "data" / f"{item.sample_id}_full.csv", index=False)
        shutil.copy2(path, output / "raw" / path.name)
        for j, p in enumerate(phase):
            rows.append({"sample_id": item.sample_id, "phase": p,
                         "force_N": curve[j], "unfiltered_force_N": raw_curve[j]})
    frame = pd.DataFrame(records)
    frame.to_csv(output / "data_audit.csv", index=False)
    pd.DataFrame(rows).to_csv(output / "normalized_fz.csv", index=False)
    np.savez_compressed(output / "data" / "fz_curves.npz", phase=phase,
                        curves=np.asarray(curves), raw_curves=np.asarray(raw_curves),
                        sample_ids=manifest.sample_id.to_numpy(str))
    return np.asarray(curves), np.asarray(raw_curves), frame, phase


def lwr(curves, phase, bandwidth, query=None):
    query = phase if query is None else np.asarray(query)
    target = np.mean(curves, axis=0)
    result = []
    # Equal phase grids give equal trial weights; averaging here preserves the
    # exact local-linear normal equations of the full stacked training set.
    for x in query:
        dx = phase - x
        weights = np.exp(-0.5 * (dx / bandwidth) ** 2)
        design = np.column_stack((np.ones(len(phase)), dx))
        lhs = design.T @ (weights[:, None] * design)
        rhs = design.T @ (weights * target)
        coefficients = np.linalg.solve(lhs + np.eye(2) * 1e-10, rhs)
        result.append(coefficients[0])
    return np.asarray(result)


def gmr_fit(core, curves, phase, k):
    points = core.build_points([c[:, None] for c in curves])
    location, scale = points.mean(axis=0), points.std(axis=0)
    scale[scale < 1e-8] = 1.0
    model = core.fit_gmm((points - location) / scale, k)
    reference, covariance = core.gmr(model, phase, location, scale)
    state = {"weights": model.weights.tolist(), "means": model.means.tolist(),
             "covariances": model.covariances.tolist(), "location": location.tolist(),
             "scale": scale.tolist(), "iterations": int(model.iterations),
             "reached_iteration_limit": model.iterations >= 160,
             "gmr_reference": reference[:, 0].tolist(),
             "gmr_conditional_variance": covariance[:, 0, 0].tolist()}
    return reference[:, 0], state


def mean_record_rmse(prediction, targets):
    return float(np.sqrt(np.mean((targets - prediction) ** 2, axis=1)).mean())


def select_and_refit(core, train, validation, phase):
    candidates = []
    candidates.append({"method": "Mean", "bandwidth": None, "components": None,
                       "basis_count": None,
                       "validation_rmse_N": mean_record_rmse(train.mean(axis=0), validation)})
    for bandwidth in WIDTHS:
        prediction = lwr(train, phase, bandwidth)
        candidates.append({"method": "LWR", "bandwidth": bandwidth,
                           "components": None, "basis_count": None,
                           "validation_rmse_N": mean_record_rmse(prediction, validation)})
    for k in COMPONENTS:
        mean, state = gmr_fit(core, train, phase, k)
        for basis in BASES:
            model = core.fit_dmp(mean, basis_count=basis)
            prediction = core.rollout_dmp(model, len(phase))[:, 0]
            candidates.append({"method": "GMR+DMP", "bandwidth": None,
                               "components": k, "basis_count": basis,
                               "validation_rmse_N": mean_record_rmse(prediction, validation),
                               "gmm_iterations": state["iterations"],
                               "gmm_reached_iteration_limit": state["reached_iteration_limit"]})
    selected = {}
    for method in METHODS:
        selected[method] = min((r for r in candidates if r["method"] == method),
                               key=lambda r: (r["validation_rmse_N"], r["components"] or 0,
                                              r["basis_count"] or 0, r["bandwidth"] or 0))
    pool = np.concatenate((train, validation), axis=0)
    ref_mean = pool.mean(axis=0)
    ref_lwr = lwr(pool, phase, selected["LWR"]["bandwidth"])
    gmr, state = gmr_fit(core, pool, phase, selected["GMR+DMP"]["components"])
    dmp_model = core.fit_dmp(gmr, basis_count=selected["GMR+DMP"]["basis_count"])
    ref_dmp = core.rollout_dmp(dmp_model, len(phase))[:, 0]
    predictions = {"Mean": ref_mean, "LWR": ref_lwr, "GMR+DMP": ref_dmp}
    if not all(np.isfinite(p).all() for p in predictions.values()):
        raise ValueError("Nonfinite fitted reference")
    state.update({"dmp": core.serialize_dmp(dmp_model),
                  "gmr_to_dmp_rmse_N": float(np.sqrt(np.mean((ref_dmp - gmr) ** 2))),
                  "mean_reference": ref_mean.tolist(), "lwr_bandwidth": selected["LWR"]["bandwidth"],
                  "references": {key: val.tolist() for key, val in predictions.items()}})
    return predictions, candidates, selected, state


def metrics(prediction, truth, raw_truth, phase, sign):
    error = prediction - truth
    peak = np.argmin if sign == 1 else np.argmax
    pi, ti = int(peak(prediction)), int(peak(truth))
    result = {"rmse_N": float(np.sqrt(np.mean(error ** 2))),
              "mae_N": float(np.mean(np.abs(error))),
              "peak_error_N": float(abs(prediction[pi] - truth[ti])),
              "peak_phase_error_pp": float(abs(phase[pi] - phase[ti]) * 100),
              "true_peak_phase": float(phase[ti]), "predicted_peak_phase": float(phase[pi]),
              "true_peak_N": float(truth[ti]), "predicted_peak_N": float(prediction[pi]),
              "unfiltered_rmse_N": float(np.sqrt(np.mean((prediction - raw_truth) ** 2)))}
    for q in range(4):
        selected = (phase >= q / 4) & ((phase < (q + 1) / 4) if q < 3 else (phase <= 1))
        result[f"quarter_{q + 1}_rmse_N"] = float(np.sqrt(np.mean(error[selected] ** 2)))
    return result


def run_benchmark(core, curves, raw, audit, phase, splits, output, sign):
    metric_rows, prediction_rows, search_rows, selections, states = [], [], [], [], []
    for split in splits:
        start = time.perf_counter()
        train, validation, test = (np.asarray(split[key]) for key in ("train", "validation", "test"))
        predictions, searches, selected, state = select_and_refit(core, curves[train], curves[validation], phase)
        # Freeze model and references on disk before accessing held-out targets.
        state.update({"fold": split["fold"], "split": split, "phase": phase.tolist(),
                      "selected_parameters": selected, "offline_only": True})
        write_json(output / "models" / f"fold_{split['fold']}.json", state)
        states.append(state)
        search_rows.extend({"fold": split["fold"], **r} for r in searches)
        selections.append({"fold": split["fold"], "lwr_bandwidth": selected["LWR"]["bandwidth"],
                           "gmm_components": selected["GMR+DMP"]["components"],
                           "dmp_basis_count": selected["GMR+DMP"]["basis_count"],
                           "refit_gmm_iterations": state["iterations"],
                           "gmr_to_dmp_rmse_N": state["gmr_to_dmp_rmse_N"]})
        for index in test:
            for method, pred in predictions.items():
                metric_rows.append({"fold": split["fold"], "sample_id": audit.sample_id.iloc[index],
                                    "group_id": audit.group_id.iloc[index], "method": method,
                                    **metrics(pred, curves[index], raw[index], phase, sign)})
                for j, p in enumerate(phase):
                    prediction_rows.append({"fold": split["fold"], "sample_id": audit.sample_id.iloc[index],
                                            "method": method, "phase": p, "target_N": curves[index, j],
                                            "prediction_N": pred[j], "unfiltered_target_N": raw[index, j]})
        print(f"Fold {split['fold']}: train=12, validation=4, test=4; "
              f"LWR h={selected['LWR']['bandwidth']}, "
              f"GMM K={selected['GMR+DMP']['components']}, "
              f"DMP bases={selected['GMR+DMP']['basis_count']}; "
              f"{time.perf_counter() - start:.1f}s", flush=True)
    scores = pd.DataFrame(metric_rows)
    predictions = pd.DataFrame(prediction_rows)
    scores.to_csv(output / "test_metrics.csv", index=False)
    predictions.to_csv(output / "test_predictions.csv", index=False)
    pd.DataFrame(search_rows).to_csv(output / "validation_search.csv", index=False)
    pd.DataFrame(selections).to_csv(output / "selected_parameters.csv", index=False)
    summary = []
    for method in METHODS:
        subset = scores[scores.method == method]
        row = {"method": method, "test_record_count": len(subset)}
        for metric in ("rmse_N", "mae_N", "peak_error_N", "peak_phase_error_pp", "unfiltered_rmse_N"):
            row[f"{metric}_mean"] = float(subset[metric].mean())
            row[f"{metric}_sd"] = float(subset[metric].std(ddof=1))
        summary.append(row)
    summary = pd.DataFrame(summary)
    summary.to_csv(output / "summary.csv", index=False)
    pivot = scores.pivot(index="sample_id", columns="method", values="rmse_N")
    paired = pd.DataFrame({"sample_id": pivot.index,
                           "LWR_minus_Mean_N": pivot.LWR - pivot.Mean,
                           "GMR_DMP_minus_Mean_N": pivot["GMR+DMP"] - pivot.Mean,
                           "GMR_DMP_minus_LWR_N": pivot["GMR+DMP"] - pivot.LWR})
    paired.to_csv(output / "paired_rmse_differences.csv", index=False)
    return scores, predictions, summary, selections, states


def verify_outputs(output, curves, audit, splits, scores, predictions, states, core, phase):
    checks = {}
    checks["twenty_unique_raw_recordings"] = len(audit) == audit.raw_sha256.nunique() == 20
    checks["all_sources_hash_verified"] = all(digest(output / "raw" / r.raw_file) == r.raw_sha256 for r in audit.itertuples())
    checks["no_amplitude_or_offset_change"] = bool((audit.offset_subtracted_N == 0).all())
    checks["no_record_exclusion"] = len(curves) == 20 and int(audit.removed_rows.sum()) == 0
    checks["disjoint_source_splits"] = all(not(set(s["train"]) & set(s["validation"]) or set(s["train"]) & set(s["test"]) or set(s["validation"]) & set(s["test"])) for s in splits)
    checks["each_record_tested_once"] = sorted(i for s in splits for i in s["test"]) == list(range(20))
    checks["each_method_has_twenty_tests"] = scores.groupby("method").sample_id.nunique().to_dict() == {m: 20 for m in METHODS}
    checks["sixty_scores_and_6060_predictions"] = len(scores) == 60 and len(predictions) == 6060
    checks["test_predictions_finite"] = bool(np.isfinite(predictions[["target_N", "prediction_N"]].to_numpy()).all())
    differences = []
    for row in scores.itertuples():
        points = predictions[(predictions.sample_id == row.sample_id) & (predictions.method == row.method)]
        differences.append(abs(float(np.sqrt(np.mean((points.prediction_N - points.target_N) ** 2))) - row.rmse_N))
    checks["independent_rmse_recalculation"] = max(differences) < 1e-10
    scaler_ok, mean_ok = True, True
    for split, state in zip(splits, states):
        pool = curves[split["refit"]]
        points = core.build_points([c[:, None] for c in pool])
        scaler_ok &= np.allclose(points.mean(axis=0), state["location"])
        mean_ok &= np.allclose(pool.mean(axis=0), state["mean_reference"])
    checks["final_scalers_use_non_test_only"] = bool(scaler_ok)
    checks["mean_references_use_non_test_only"] = bool(mean_ok)
    report = {"checks": checks, "all_passed": all(checks.values()),
              "max_recomputed_rmse_difference_N": max(differences)}
    write_json(output / "qa" / "numerical_checks.json", report)
    if not report["all_passed"]:
        raise AssertionError(report)


def make_figures(output, curves, audit, phase, scores, predictions, summary, sign, qa_scripts):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.lines import Line2D
    from export_balanced_dataset import configure_fonts
    sys.path.insert(0, str(qa_scripts))
    from audit_panel_alignment import require_matplotlib_panel_alignment
    configure_fonts()
    plt.rcParams.update({"font.size": 12, "axes.titlesize": 14, "axes.labelsize": 12,
                         "xtick.labelsize": 11, "ytick.labelsize": 11,
                         "svg.fonttype": "none", "pdf.fonttype": 42})
    force_label = "原始符号 Fz / N" if sign == 1 else "轴向压力 -Fz / N"
    stems = []

    def canvas(title, subtitle, rows=1, cols=2):
        fig, axes = plt.subplots(rows, cols, figsize=(16, 9), squeeze=False)
        fig.subplots_adjust(left=.075, right=.96, bottom=.19, top=.77,
                            wspace=.32, hspace=.55)
        fig.text(.055, .935, title, fontsize=25, weight="bold", color="#173650")
        fig.text(.055, .875, subtitle, fontsize=13, color="#52616C")
        for ax in axes.flat:
            ax.grid(axis="y", color="#E5E9EC", lw=.7)
            ax.set_axisbelow(True)
        return fig, axes

    def footer(fig, line1, line2="仅离线曲线学习；未使用 IMU，未连接机械臂。"):
        fig.text(.055, .092, line1, fontsize=12, color="#52616C")
        fig.text(.055, .05, line2, fontsize=11, color="#52616C")

    def save(fig, stem, pdf):
        require_matplotlib_panel_alignment(fig, json_out=output/"qa"/f"{stem}.alignment.json",
                                           tolerance_pt=1.5, gutter_tolerance_pt=1.5, strict=True)
        fig.savefig(output/"figures"/f"{stem}.png", dpi=300)
        fig.savefig(output/"figures"/f"{stem}.svg")
        fig.savefig(output/"figures"/f"{stem}.pdf")
        pdf.savefig(fig)
        stems.append(stem)
        plt.close(fig)

    with PdfPages(output / "fz_benchmark_report.pdf") as pdf:
        fig, axes = canvas("按压力学习：三种方法的留出测试结果",
                           "20 条真实点筋记录 / 5 轮测试 / 每条记录只测试一次 / 点为单条记录，线连接同一记录")
        ax = axes[0, 0]
        pivot = scores.pivot(index="sample_id", columns="method", values="rmse_N")[list(METHODS)]
        for values in pivot.to_numpy():
            ax.plot(np.arange(3), values, color="#C7CDD2", lw=.7, alpha=.65, zorder=1)
        for i, method in enumerate(METHODS):
            vals = pivot[method].to_numpy()
            ax.scatter(np.full(len(vals), i), vals, color=COLORS[method], s=24, alpha=.8, zorder=2)
            ax.errorbar(i+.13, vals.mean(), yerr=vals.std(ddof=1), fmt="s", color=COLORS[method],
                        capsize=4, markersize=6, lw=1.6, zorder=3)
        ax.set(xticks=range(3), xticklabels=[LABELS[m] for m in METHODS], ylabel="单条测试记录 RMSE / N", xlim=(-.4, 2.5))
        ax.set_title("a  三种方法的误差与记录间波动", loc="left")
        ax = axes[0, 1]
        for method in METHODS:
            subset = predictions[predictions.method == method].copy()
            subset["squared_error"] = (subset.prediction_N - subset.target_N) ** 2
            phase_rmse = np.sqrt(subset.groupby("phase").squared_error.mean())
            ax.plot(phase_rmse.index * 100, phase_rmse, lw=2, color=COLORS[method], label=LABELS[method])
        for boundary in (25, 50, 75):
            ax.axvline(boundary, color="#B9C3CA", ls=":", lw=1)
        ax.set(xlabel="候选片段归一化时间 / %", ylabel="跨记录逐相位 RMSE / N", xlim=(0, 100))
        ax.set_title("b  误差主要出现在哪段时间", loc="left")
        fig.legend(handles=[Line2D([], [], color=COLORS[m], lw=2, label=LABELS[m]) for m in METHODS],
                   loc="center", bbox_to_anchor=(.52,.135), ncol=3, fontsize=12)
        means = summary.set_index("method")
        result_line = "平均 RMSE：" + "；".join(f"{LABELS[m]} {means.loc[m,'rmse_N_mean']:.3f} N" for m in METHODS)
        footer(fig, result_line, "方块为均值，误差条为记录间标准差，不是置信区间；等时分段尚未验证为真实运动阶段。")
        save(fig, "01_results", pdf)

        fig, axes = canvas("数据与相位：保留原始幅值的离线预实验",
                           "固定 10 Hz 低通；沿用历史候选片段；不扣初始基线、不缩放峰值、不补造卸力")
        full = pd.read_csv(output / "data" / "D01_full.csv")
        ax = axes[0, 0]
        ax.plot(full.time_s, sign * full.Fz_raw_N, color="#B4BEC6", lw=1, label="原始记录")
        ax.plot(full.time_s, full.analysis_force_N, color="#176A9B", lw=1.7, label="10 Hz低通")
        first = audit.iloc[0]
        ax.axvspan(first.local_start_s, first.local_end_s, color="#176A9B", alpha=.12)
        ax.set(xlabel="记录时间 / s", ylabel=force_label)
        ax.set_title("a  D01：阴影为沿用的候选区间", loc="left")
        ax = axes[0, 1]
        for curve in curves:
            ax.plot(phase * 100, curve, color="#7B8E9D", alpha=.45, lw=1)
        for boundary in (25, 50, 75):
            ax.axvline(boundary, color="#B9C3CA", ls=":", lw=1)
        ax.set(xlabel="候选片段归一化时间 / %", ylabel=force_label, xlim=(0,100))
        ax.set_title("b  全部 20 条记录，未按效果筛选", loc="left")
        footer(fig, "历史原始 Fz 受压为负，初始值多数约 +2～3 N；本轮不将其擅自当作零偏扣除。",
               f"{int(audit.interval_reaches_record_end.sum())} 条候选片段抵达文件末尾；不能证明已覆盖完整拨动和卸力。")
        save(fig, "02_data_scope", pdf)

        for fold in range(1, 6):
            ids = sorted(predictions[predictions.fold == fold].sample_id.unique())
            fig, axes = canvas(f"第 {fold} 轮：4 条从未参与本轮拟合的测试记录",
                               "黑线为留出医生记录，彩色线为三种方法预测；全部测试记录均展示", rows=2, cols=2)
            for index, (sid, ax) in enumerate(zip(ids, axes.flat)):
                data = predictions[(predictions.fold == fold) & (predictions.sample_id == sid)]
                truth = data[data.method == "Mean"]
                ax.plot(truth.phase * 100, truth.target_N, color="#171D23", lw=1.8)
                for method in METHODS:
                    p = data[data.method == method]
                    ax.plot(p.phase * 100, p.prediction_N, color=COLORS[method], lw=1.7,
                            ls="--" if method == "Mean" else "-")
                for boundary in (25, 50, 75):
                    ax.axvline(boundary, color="#CFD6DC", lw=.7, ls=":")
                ax.set(xlim=(0,100), xlabel="归一化时间 / %", ylabel=force_label)
                duration = audit.loc[audit.sample_id == sid, "local_duration_s"].iloc[0]
                ax.set_title(f"{'abcd'[index]}  {sid} / 候选片段 {duration:.2f} s", loc="left")
            handles = [Line2D([], [], color="#171D23", lw=1.8, label="留出医生记录")]
            handles += [Line2D([], [], color=COLORS[m], lw=1.8, label=LABELS[m],
                               ls="--" if m == "Mean" else "-") for m in METHODS]
            fig.legend(handles=handles, loc="center", bbox_to_anchor=(.52,.12), ncol=4, fontsize=12)
            fig.text(.055, .05, "只输入相位，所以同一轮的各条测试记录使用同一条预测参考；没有读取测试记录的起点或峰值。", fontsize=11, color="#52616C")
            save(fig, f"{fold+2:02d}_test_fold_{fold}", pdf)
    return stems


def write_report(output, summary, audit, selections, stems, sign):
    indexed = summary.set_index("method")
    winner = summary.loc[summary.rmse_N_mean.idxmin(), "method"]
    lines = ["# 点筋 Fz 学习对比：第一轮离线预实验", "",
             "## 结果", "", "| 方法 | 测试 RMSE / N | 峰值误差 / N | 峰值相位误差 / 百分点 |",
             "|---|---:|---:|---:|"]
    for method in METHODS:
        row = indexed.loc[method]
        lines.append(f"| {LABELS[method]} | {row.rmse_N_mean:.3f} ± {row.rmse_N_sd:.3f} | "
                     f"{row.peak_error_N_mean:.3f} ± {row.peak_error_N_sd:.3f} | "
                     f"{row.peak_phase_error_pp_mean:.2f} ± {row.peak_phase_error_pp_sd:.2f} |")
    lines += ["", f"本轮平均测试 RMSE 最低：**{LABELS[winner]}**。这只是当前数据和预设参数搜索范围内的结果。",
              "均值 ± 标准差来自 20 条留出记录。标准差反映记录间波动，不是置信区间。",
              "没有进行显著性检验，也没有证实某方法在其他受试者、批次或真机上更优。", "",
              "## 如何读图", "", "- `01_results`：左图连接同一条记录的三种方法误差，右图显示误差所在时间阶段。",
              "- `02_data_scope`：原始数据、候选区间和全部 20 条归一化曲线。",
              "- 后五页：每轮 4 条测试记录，共 20 条，全部展示而非挑选最好案例。",
              "- 同一轮预测曲线相同是正常现象：模型输入只有相位，不知道当前是哪一条医生记录。", "",
              "## 方法与数据", "",
              "20 条真实记录来自同一受试者同日采集，使用原始文件 SHA256 逐条核验。没有增强数据。",
              "每轮 12 条训练、4 条验证、4 条测试。验证集按 RMSE 选择参数，随后 16 条非测试记录重新拟合。",
              "5 轮测试使每条记录恰好测试一次。三种方法使用同一分组。没有用测试曲线设置起点、终点、峰值或标准化参数。",
              "相位平均不调参；LWR 带宽为 0.025/0.05/0.10/0.20；GMM 分量为 2/3/4/5，DMP 基函数为 15/35/55。",
              "GMM、GMR 与 DMP 复用现有数学实现，仅将输入缩减为相位和单通道 Fz。没有额外残差修正。",
              "10 Hz 四阶双向低通逐条处理。保留原始幅值，不扣零偏、不缩放峰值、不生成卸力尾段。",
              "历史候选边界在本轮模型比较前已固定。本轮不重新根据效果选区间。", "",
              "## 必须保留的限制", "",
              ("本轮保留原始有符号 Fz（受压向负），峰值取最小值。" if sign == 1 else
               "本轮使用 -Fz 将历史受压方向表示为正，未扣基线；峰值取最大值。"),
              "单位 N 来自用户确认，未做硬件计量校准。历史数据与口述正向受压、无零偏存在差异。",
              "开头读数多数约 +2～3 N，是否包含重力或初始接触尚未证实。本轮结果是轴向传感器曲线比较，不能称为已补偿人体法向力。",
              f"{int(audit.interval_reaches_record_end.sum())} 条候选区间抵达文件末尾；{int(audit.historical_record_end_loaded.sum())} 条历史审查标记末尾仍有负载。",
              "四等分仅是候选片段的归一化时间，未验证为真实拨动相位。阶段边界本身仍可能影响学习结果。",
              "峰值相位对平坦平台或多峰敏感，仅作辅助指标，不能据此判断真实换向时刻。",
              "旧 GMM 最大迭代次数保持 160。候选模型是否触及上限记录在 validation_search.csv，最终重拟合次数记录在 selected_parameters.csv。",
              "达到迭代上限的候选不等于已经收敛；正式算法比较前需要在训练/验证阶段检查这一限制。",
              "20 条记录的来源已经在此前工作中探索，本轮是开发预实验，不是全新独立确认实验。",
              "没有学习姿态、没有执行位移、没有接触仿真、没有连接机械臂。不能把误差写为真机跟踪误差或临床效果。", "",
              "## 数据文件", "",
              "- `summary.csv`：三种方法的汇总指标。",
              "- `test_metrics.csv`：60 组逐记录指标。",
              "- `test_predictions.csv`：每个测试点的目标值与预测值。",
              "- `validation_search.csv`、`selected_parameters.csv`：完整调参与选择记录。",
              "- `data_audit.csv`、`splits.json`、`run_metadata.json`：来源、边界、划分与环境。",
              "- `models/`：五轮只用非测试记录训练的模型，无全数据展示模型混入测试。", "",
              "## 复现入口", "",
              "在项目目录的 PowerShell 中运行 `research/massage_action_learning/run_fz_benchmark.ps1`。",
              "入口只运行本地 Python 离线脚本，每次建立带时间戳的新结果目录，不调用 WSL 或机器人。",
              "本次原始运行代码保存在 `reproduce/run_fz_benchmark.py`；报告重绘代码另存，不覆盖原始运行快照。", "",
              "## 下一步", "",
              "先检查误差分布和候选片段是否合理。只根据训练/验证问题设计改进，不为了测试排名反复调整参数。",
              "先解决传感器符号和基线解释，再讨论相位规范采集及学习参考的真机部署。"]
    (output / "README.md").write_text("\n".join(lines), encoding="utf-8")
    rows = "".join(f"<tr><td>{LABELS[m]}</td><td>{indexed.loc[m,'rmse_N_mean']:.3f} ± {indexed.loc[m,'rmse_N_sd']:.3f}</td>"
                   f"<td>{indexed.loc[m,'peak_error_N_mean']:.3f}</td><td>{indexed.loc[m,'peak_phase_error_pp_mean']:.2f}</td></tr>" for m in METHODS)
    sections = "".join(f'<section><img src="figures/{stem}.png" alt="{html.escape(stem)}"></section>' for stem in stems)
    page = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>点筋 Fz 离线对比实验</title>
<style>body{{margin:0;background:#f5f7f9;color:#172d3d;font:16px/1.7 "Microsoft YaHei",sans-serif}}main{{max-width:1200px;margin:auto;padding:28px 20px}}h1{{font-size:28px}}table{{border-collapse:collapse;width:100%;background:white}}td,th{{padding:10px 16px;border-bottom:1px solid #dbe2e8;text-align:left}}th{{background:#e6edf3}}a{{color:#176a9b}}section{{margin-top:24px}}img{{display:block;width:100%;height:auto}}.note{{border-left:4px solid #c46632;padding:10px 16px;background:#fff}}@media(max-width:600px){{main{{padding:16px}}td,th{{padding:8px;font-size:13px}}}}</style>
<main><h1>点筋 Fz 学习对比：第一轮结果</h1><p>20 条真实记录 · 5 轮留出测试 · 相位平均 / LWR / GMR + DMP</p>
<p class="note">本轮为离线预实验。原始受压 Fz 为负，基线未扣除，真实拨动相位仍待确认。没有操作机械臂。</p>
<table><tr><th>方法</th><th>RMSE 均值 ± 标准差 / N</th><th>平均峰值误差 / N</th><th>平均峰值相位误差 / 百分点</th></tr>{rows}</table>
<p>标准差反映记录间波动，不是置信区间。当前平均 RMSE 最低为 {LABELS[winner]}，不代表跨受试者或真机结论。</p>
<p><a href="fz_benchmark_report.pdf">完整图表 PDF</a>　<a href="README.md">实验说明</a>　<a href="test_metrics.csv">逐条指标 CSV</a></p>{sections}</main></html>'''
    (output / "index.html").write_text(page, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[2]
    parser.add_argument("--source", type=Path, default=root/"exports/dianjin_real20_2026-09-05")
    parser.add_argument("--prior", type=Path, default=root/"exports/point20_learning_2026-09-05")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sign", type=int, choices=(-1, 1), default=1)
    parser.add_argument("--qa-scripts", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a new output directory; existing experiments are immutable")
    for folder in ("data", "raw", "models", "figures", "qa", "reproduce"):
        (args.output/folder).mkdir(parents=True, exist_ok=True)
    core_path = args.prior/"reproduce/train_formal_imitation.py"
    core = load_core(core_path)
    protocol = Path(__file__).with_name("FZ_BENCHMARK_PROTOCOL.md")
    metadata = {"status": "offline_pilot", "seed": SEED, "subject_count": 1,
                "raw_record_count": 20, "synthetic_count": 0, "sign": args.sign,
                "force_units": "N, user confirmed", "zero_bias_or_gravity_compensation": False,
                "phase_status": "normalized_loaded_candidate_time_not_observed_motion_phase",
                "core_sha256": digest(core_path), "source_manifest_sha256": digest(args.source/"manifest.csv"),
                "boundary_manifest_sha256": digest(args.prior/"cleaning_manifest.csv"),
                "script_sha256": digest(__file__), "protocol_sha256": digest(protocol),
                "argv": sys.argv, "versions": {"python": sys.version, "numpy": np.__version__, "pandas": pd.__version__}}
    import scipy
    import matplotlib
    metadata["versions"].update({"scipy": scipy.__version__, "matplotlib": matplotlib.__version__})
    write_json(args.output/"run_metadata.json", metadata)
    shutil.copy2(__file__, args.output/"reproduce/run_fz_benchmark.py")
    shutil.copy2(core_path, args.output/"reproduce/train_formal_imitation.py")
    shutil.copy2(protocol, args.output/"reproduce/FZ_BENCHMARK_PROTOCOL.md")
    shutil.copy2(Path(__file__).with_name("export_balanced_dataset.py"), args.output/"reproduce/export_balanced_dataset.py")
    curves, raw, audit, phase = prepare(args.source, args.prior, args.output, args.sign)
    splits = make_splits(audit.group_id.to_numpy())
    named = [{**s, **{key+"_ids": audit.sample_id.iloc[s[key]].tolist() for key in ("train","validation","test","refit")}} for s in splits]
    write_json(args.output/"splits.json", {"seed": SEED, "splits": named})
    print("Protocol, sources and splits frozen before model fitting.", flush=True)
    scores, predictions, summary, selections, states = run_benchmark(core, curves, raw, audit, phase, splits, args.output, args.sign)
    verify_outputs(args.output, curves, audit, splits, scores, predictions, states, core, phase)
    stems = make_figures(args.output, curves, audit, phase, scores, predictions, summary, args.sign, args.qa_scripts)
    write_report(args.output, summary, audit, selections, stems, args.sign)
    print(summary.to_string(index=False), flush=True)
    print(f"Completed: {args.output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
