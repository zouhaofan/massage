#!/usr/bin/env python3
"""Train the provisional GMM/GMR + DMP massage imitation pipeline.

The current demonstrations contain wrench and IMU measurements but no
millimetre-accurate tool translation. Consequently, learned references cover
wrench and relative orientation, while the transverse displacement amplitude
remains an explicit, reviewable configuration parameter.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
from scipy.special import logsumexp


TECHNIQUES = ("dianjin", "fenjin")
TECHNIQUE_LABELS = {"dianjin": "点筋", "fenjin": "分筋"}
COLORS = {"dianjin": "#1473E6", "fenjin": "#E35B24"}
FEATURES = (
    "Fx_rel_lp",
    "Fy_rel_lp",
    "Fz_rel_lp",
    "Mx_rel_lp",
    "My_rel_lp",
    "Mz_rel_lp",
    "imu_rx",
    "imu_ry",
    "imu_rz",
)
DEFAULT_AMPLITUDE_MM = {"dianjin": 6.0, "fenjin": 12.0}


@dataclass
class GaussianMixture:
    weights: np.ndarray
    means: np.ndarray
    covariances: np.ndarray
    log_likelihood: float
    iterations: int


@dataclass
class DMPModel:
    y0: np.ndarray
    goal: np.ndarray
    centers: np.ndarray
    widths: np.ndarray
    weights: np.ndarray
    alpha_z: float
    beta_z: float
    alpha_s: float


def interpolate(values: np.ndarray, samples: int) -> np.ndarray:
    source = np.linspace(0.0, 1.0, len(values))
    target = np.linspace(0.0, 1.0, samples)
    if values.ndim == 1:
        return np.interp(target, source, values)
    return np.column_stack(
        [np.interp(target, source, values[:, index]) for index in range(values.shape[1])]
    )


def relative_rotvec(frame: pd.DataFrame) -> np.ndarray:
    quaternion = frame[["q1", "q2", "q3", "q0"]].to_numpy(dtype=float)
    norms = np.linalg.norm(quaternion, axis=1, keepdims=True)
    if np.any(norms[:, 0] < 1e-9):
        raise ValueError("IMU quaternion contains a zero norm")
    quaternion /= norms
    for index in range(1, len(quaternion)):
        if float(np.dot(quaternion[index - 1], quaternion[index])) < 0.0:
            quaternion[index] *= -1.0
    orientation = Rotation.from_quat(quaternion)
    return (orientation[0].inv() * orientation).as_rotvec()


def load_demonstrations(root: Path, technique: str, samples: int) -> list[np.ndarray]:
    curves: list[np.ndarray] = []
    for path in sorted((root / technique).glob("*_processed.csv")):
        frame = pd.read_csv(path)
        if frame.empty:
            continue
        start_count = min(25, len(frame))
        if float(frame["Fz"].iloc[:start_count].median()) < -5.0:
            continue
        for _, segment in frame.groupby("segment_id"):
            segment = segment.reset_index(drop=True)
            if len(segment) < 80:
                continue
            contact = segment["Fz_rel_lp"].to_numpy(dtype=float) < -3.0
            indices = np.flatnonzero(contact)
            if len(indices) < 20:
                continue
            low = max(0, int(indices[0]) - 12)
            high = min(len(segment), int(indices[-1]) + 13)
            action = segment.iloc[low:high].reset_index(drop=True)
            if len(action) < 40:
                continue
            wrench = action[list(FEATURES[:6])].to_numpy(dtype=float)
            try:
                orientation = relative_rotvec(action)
            except ValueError:
                continue
            curves.append(interpolate(np.column_stack((wrench, orientation)), samples))
    if not curves:
        raise RuntimeError(f"No usable demonstrations found for {technique} in {root}")
    return curves


def augment_curve(curve: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply bounded time, gain, and smooth-noise perturbations."""
    phase = np.linspace(0.0, 1.0, len(curve))
    warped_phase = phase ** float(rng.uniform(0.88, 1.12))
    warped = np.column_stack(
        [np.interp(warped_phase, phase, curve[:, index]) for index in range(curve.shape[1])]
    )
    scales = np.ones(curve.shape[1])
    scales[:3] *= rng.uniform(0.93, 1.07, 3)
    scales[3:6] *= rng.uniform(0.92, 1.08, 3)
    scales[6:] *= rng.uniform(0.94, 1.06, 3)
    augmented = warped * scales
    envelope = np.sin(np.pi * phase)[:, None]
    for index in range(curve.shape[1]):
        channel_scale = max(float(np.std(curve[:, index])), 1e-5)
        smooth_noise = gaussian_filter1d(rng.normal(size=len(curve)), sigma=5.0)
        smooth_noise /= max(float(np.std(smooth_noise)), 1e-9)
        augmented[:, index] += smooth_noise * channel_scale * 0.025 * envelope[:, 0]
    augmented[0, 6:] = 0.0
    return augmented


def build_points(curves: list[np.ndarray]) -> np.ndarray:
    phase = np.linspace(0.0, 1.0, len(curves[0]))[:, None]
    return np.vstack([np.column_stack((phase, curve)) for curve in curves])


def log_gaussian(x: np.ndarray, mean: np.ndarray, covariance: np.ndarray) -> np.ndarray:
    dimension = x.shape[1]
    chol = np.linalg.cholesky(covariance)
    solved = np.linalg.solve(chol, (x - mean).T)
    squared = np.sum(solved * solved, axis=0)
    log_det = 2.0 * float(np.sum(np.log(np.diag(chol))))
    return -0.5 * (dimension * math.log(2.0 * math.pi) + log_det + squared)


def fit_gmm(
    x: np.ndarray,
    components: int,
    regularization: float = 1e-5,
    max_iterations: int = 160,
) -> GaussianMixture:
    count, dimension = x.shape
    order = np.argsort(x[:, 0])
    groups = np.array_split(order, components)
    means = np.vstack([np.mean(x[group], axis=0) for group in groups])
    global_covariance = np.cov(x, rowvar=False) + np.eye(dimension) * regularization
    covariances = np.stack(
        [
            (np.cov(x[group], rowvar=False) if len(group) > dimension else global_covariance)
            + np.eye(dimension) * regularization
            for group in groups
        ]
    )
    weights = np.full(components, 1.0 / components)
    previous = -np.inf
    log_likelihood = previous
    for iteration in range(1, max_iterations + 1):
        weighted_log = np.column_stack(
            [
                np.log(max(weights[index], 1e-12))
                + log_gaussian(x, means[index], covariances[index])
                for index in range(components)
            ]
        )
        normalizer = logsumexp(weighted_log, axis=1)
        log_likelihood = float(np.sum(normalizer))
        responsibilities = np.exp(weighted_log - normalizer[:, None])
        effective = np.maximum(np.sum(responsibilities, axis=0), 1e-9)
        weights = effective / count
        means = responsibilities.T @ x / effective[:, None]
        for index in range(components):
            difference = x - means[index]
            covariance = (
                difference.T @ (difference * responsibilities[:, index, None])
                / effective[index]
            )
            covariances[index] = covariance + np.eye(dimension) * regularization
        if iteration > 2 and abs(log_likelihood - previous) <= 1e-5 * (1.0 + abs(previous)):
            break
        previous = log_likelihood
    return GaussianMixture(weights, means, covariances, log_likelihood, iteration)


def gmm_bic(model: GaussianMixture, x: np.ndarray) -> float:
    components, dimension = model.means.shape
    weighted_log = np.column_stack(
        [
            np.log(max(model.weights[index], 1e-12))
            + log_gaussian(x, model.means[index], model.covariances[index])
            for index in range(components)
        ]
    )
    likelihood = float(np.sum(logsumexp(weighted_log, axis=1)))
    parameters = (
        components - 1
        + components * dimension
        + components * dimension * (dimension + 1) // 2
    )
    return -2.0 * likelihood + parameters * math.log(len(x))


def gmr(
    model: GaussianMixture,
    phase: np.ndarray,
    location: np.ndarray,
    scale: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    query = (np.asarray(phase, dtype=float) - location[0]) / scale[0]
    output_dimension = model.means.shape[1] - 1
    means = np.zeros((len(query), output_dimension))
    covariances = np.zeros((len(query), output_dimension, output_dimension))
    for row, x_value in enumerate(query):
        conditional_means = []
        conditional_covariances = []
        log_weights = []
        for index in range(len(model.weights)):
            component_mean = model.means[index]
            component_covariance = model.covariances[index]
            mean_x = component_mean[0]
            mean_y = component_mean[1:]
            variance_x = max(float(component_covariance[0, 0]), 1e-9)
            covariance_yx = component_covariance[1:, 0]
            covariance_yy = component_covariance[1:, 1:]
            difference = x_value - mean_x
            conditional_means.append(mean_y + covariance_yx * difference / variance_x)
            conditional_covariances.append(
                covariance_yy - np.outer(covariance_yx, covariance_yx) / variance_x
            )
            log_weights.append(
                math.log(max(float(model.weights[index]), 1e-12))
                - 0.5
                * (math.log(2.0 * math.pi * variance_x) + difference * difference / variance_x)
            )
        probability = np.exp(np.asarray(log_weights) - logsumexp(log_weights))
        conditional_means_array = np.asarray(conditional_means)
        mixture_mean = probability @ conditional_means_array
        mixture_covariance = np.zeros((output_dimension, output_dimension))
        for weight, component_mean, component_covariance in zip(
            probability, conditional_means_array, conditional_covariances
        ):
            difference = component_mean - mixture_mean
            mixture_covariance += weight * (
                component_covariance + np.outer(difference, difference)
            )
        means[row] = mixture_mean
        covariances[row] = mixture_covariance
    means = means * scale[1:] + location[1:]
    output_scale = np.diag(scale[1:])
    covariances = np.asarray(
        [output_scale @ covariance @ output_scale for covariance in covariances]
    )
    return means, covariances


def fit_dmp(reference: np.ndarray, basis_count: int = 35, ridge: float = 1e-6) -> DMPModel:
    reference = np.asarray(reference, dtype=float)
    if reference.ndim == 1:
        reference = reference[:, None]
    samples = len(reference)
    time_axis = np.linspace(0.0, 1.0, samples)
    step = 1.0 / (samples - 1)
    velocity = np.gradient(reference, step, axis=0)
    acceleration = np.gradient(velocity, step, axis=0)
    alpha_z = 25.0
    beta_z = alpha_z / 4.0
    alpha_s = 4.0
    canonical = np.exp(-alpha_s * time_axis)
    centers = np.exp(-alpha_s * np.linspace(0.0, 1.0, basis_count))
    spacing = np.diff(centers)
    width = 1.0 / max(float(np.mean(spacing * spacing)), 1e-8)
    widths = np.full(basis_count, width)
    activation = np.exp(-widths[None, :] * (canonical[:, None] - centers[None, :]) ** 2)
    design = activation / np.maximum(np.sum(activation, axis=1, keepdims=True), 1e-12)
    design *= canonical[:, None]
    goal = reference[-1]
    target_force = acceleration - alpha_z * (beta_z * (goal - reference) - velocity)
    lhs = design.T @ design + np.eye(basis_count) * ridge
    weights = np.linalg.solve(lhs, design.T @ target_force)
    return DMPModel(reference[0], goal, centers, widths, weights, alpha_z, beta_z, alpha_s)


def rollout_dmp(model: DMPModel, samples: int, integration_substeps: int = 10) -> np.ndarray:
    interval = 1.0 / (samples - 1)
    step = interval / integration_substeps
    position = model.y0.copy()
    velocity = np.zeros_like(position)
    output = [position.copy()]
    for index in range(1, samples):
        for substep in range(integration_substeps):
            phase = (index - 1 + (substep + 1) / integration_substeps) / (samples - 1)
            canonical = math.exp(-model.alpha_s * phase)
            activation = np.exp(-model.widths * (canonical - model.centers) ** 2)
            forcing = canonical * (activation @ model.weights) / max(
                float(np.sum(activation)), 1e-12
            )
            acceleration = model.alpha_z * (
                model.beta_z * (model.goal - position) - velocity
            ) + forcing
            velocity += acceleration * step
            position += velocity * step
        output.append(position.copy())
    return np.asarray(output)


def apply_execution_boundaries(reference: np.ndarray) -> np.ndarray:
    """Make approach and release explicit before encoding an execution reference."""
    reference = np.asarray(reference, dtype=float).copy()
    samples = len(reference)
    ramp_samples = max(8, samples // 10)
    ramp = np.linspace(0.0, 1.0, ramp_samples)
    smooth = ramp**3 * (10.0 - 15.0 * ramp + 6.0 * ramp**2)
    envelope = np.ones(samples)
    envelope[:ramp_samples] = smooth
    envelope[-ramp_samples:] = smooth[::-1]
    reference[:, :6] *= envelope[:, None]
    reference[:, 6:] -= reference[0, 6:]
    reference[:, 6:] *= envelope[:, None]
    return reference


def primitive_reference(samples: int, repeats: int = 3) -> np.ndarray:
    phase = np.linspace(0.0, 1.0, samples)
    start, end = 0.16, 0.84
    normal = np.ones(samples)
    approach = phase < start
    retract = phase > end
    u = np.clip(phase[approach] / start, 0.0, 1.0)
    normal[approach] = u**3 * (10.0 - 15.0 * u + 6.0 * u**2)
    u = np.clip((1.0 - phase[retract]) / (1.0 - end), 0.0, 1.0)
    normal[retract] = u**3 * (10.0 - 15.0 * u + 6.0 * u**2)
    split = np.zeros(samples)
    active = (phase >= start) & (phase <= end)
    local_phase = (phase[active] - start) / (end - start)
    split[active] = np.sin(2.0 * math.pi * repeats * local_phase)
    return np.column_stack((normal, split))


def serialize_dmp(model: DMPModel) -> dict[str, object]:
    return {
        "y0": model.y0.tolist(),
        "goal": model.goal.tolist(),
        "centers": model.centers.tolist(),
        "widths": model.widths.tolist(),
        "weights": model.weights.tolist(),
        "alpha_z": model.alpha_z,
        "beta_z": model.beta_z,
        "alpha_s": model.alpha_s,
    }


def configure_fonts() -> None:
    for path in (
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    ):
        if Path(path).is_file():
            font_manager.fontManager.addfont(path)
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Noto Sans CJK JP", "DejaVu Sans"],
            "axes.unicode_minus": False,
        }
    )


def write_report(output: Path, payload: dict[str, object], curves: dict[str, list[np.ndarray]]) -> None:
    configure_fonts()
    fig, axes = plt.subplots(3, 2, figsize=(16, 10), dpi=120, sharex="col")
    fig.patch.set_facecolor("#F6F8FB")
    phase = np.asarray(payload["phase"], dtype=float) * 100.0
    for column, technique in enumerate(TECHNIQUES):
        model = payload["techniques"][technique]
        gmr_mean = np.asarray(model["gmr_mean"], dtype=float)
        gmr_std = np.asarray(model["gmr_std"], dtype=float)
        dmp = np.asarray(model["dmp_reference"], dtype=float)
        primitive = np.asarray(model["primitive_dmp"], dtype=float)
        color = COLORS[technique]
        for curve in curves[technique]:
            axes[0, column].plot(phase, curve[:, 2], color=color, alpha=0.12, linewidth=0.8)
        axes[0, column].fill_between(
            phase,
            gmr_mean[:, 2] - gmr_std[:, 2],
            gmr_mean[:, 2] + gmr_std[:, 2],
            color=color,
            alpha=0.18,
        )
        axes[0, column].plot(phase, gmr_mean[:, 2], color=color, linewidth=2.4, label="GMR均值")
        axes[0, column].plot(phase, dmp[:, 2], color="#172B4D", linestyle="--", linewidth=1.5, label="DMP重构")
        axes[0, column].set_title(
            f"{TECHNIQUE_LABELS[technique]}：暂定Fz参考 | GMM K={model['selected_components']}"
        )
        axes[0, column].set_ylabel("相对原始读数")
        axes[0, column].legend(loc="best")

        for curve in curves[technique]:
            angle = np.linalg.norm(curve[:, 6:9], axis=1) * 180.0 / math.pi
            axes[1, column].plot(phase, angle, color=color, alpha=0.12, linewidth=0.8)
        axes[1, column].plot(
            phase,
            np.linalg.norm(gmr_mean[:, 6:9], axis=1) * 180.0 / math.pi,
            color=color,
            linewidth=2.4,
            label="GMR相对姿态",
        )
        axes[1, column].plot(
            phase,
            np.linalg.norm(dmp[:, 6:9], axis=1) * 180.0 / math.pi,
            color="#172B4D",
            linestyle="--",
            linewidth=1.5,
            label="DMP重构",
        )
        axes[1, column].set_ylabel("相对姿态角（°）")

        axes[2, column].plot(phase, primitive[:, 0], color="#0E7C66", linewidth=2.2, label="接触包络")
        axes[2, column].plot(phase, primitive[:, 1], color="#6B46C1", linewidth=2.2, label="归一化拨动")
        axes[2, column].axhline(0.0, color="#718096", linewidth=0.7)
        axes[2, column].set_ylabel("归一化输出")
        axes[2, column].set_xlabel("动作阶段（%）")
        axes[2, column].legend(loc="best")
        for row in range(3):
            axes[row, column].grid(True, color="#D9E2EC", alpha=0.8)
            axes[row, column].spines[["top", "right"]].set_visible(False)

    fig.suptitle("GMM/GMR + DMP 正式模仿学习链路（阶段性验证）", fontsize=22, weight="bold")
    fig.text(
        0.5,
        0.012,
        "注意：增强样本仅用于跑通算法；Fz轴、力/力矩单位及IMU到按摩头安装变换尚未标定，局部拨动幅度仍为人工配置。",
        ha="center",
        color="#9C2C14",
        fontsize=10.5,
    )
    fig.tight_layout(rect=(0.03, 0.04, 0.98, 0.94))
    fig.savefig(output, facecolor=fig.get_facecolor())
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--processed-root",
        type=Path,
        default=directory / "data/processed/2026-08-03/subject_07/back",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=directory / "reports/generated/formal_imitation_2026-08-03_subject_07_back",
    )
    parser.add_argument("--samples", type=int, default=101)
    parser.add_argument("--augment-per-real", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20260803)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.samples < 51:
        raise ValueError("--samples must be at least 51")
    if args.augment_per_real < 0:
        raise ValueError("--augment-per-real cannot be negative")
    rng = np.random.default_rng(args.seed)
    real_curves = {
        technique: load_demonstrations(args.processed_root, technique, args.samples)
        for technique in TECHNIQUES
    }
    payload: dict[str, object] = {
        "schema_version": 1,
        "model_type": "gmm_gmr_dmp",
        "status": "research_pipeline_validation_only",
        "source": str(args.processed_root.resolve()),
        "seed": args.seed,
        "phase": np.linspace(0.0, 1.0, args.samples).tolist(),
        "feature_names": list(FEATURES),
        "unresolved_calibration": [
            "wrench_units",
            "sensor_axes_to_tool_frame",
            "imu_to_tool_rotation",
            "tool_gravity_and_center_of_mass",
        ],
        "techniques": {},
    }
    metrics: dict[str, object] = {}
    phase = np.linspace(0.0, 1.0, args.samples)
    # Translation was not measured in the handheld demonstrations. Keep its
    # amplitude explicit and use a finite, gated rhythmic DMP instead of
    # pretending that a Cartesian forcing function was learned from IMU data.
    primitive_rollout = primitive_reference(args.samples)

    for technique in TECHNIQUES:
        curves = real_curves[technique]
        indices = rng.permutation(len(curves))
        validation_count = max(1, int(round(len(curves) * 0.2)))
        validation_indices = indices[:validation_count]
        training_indices = indices[validation_count:]
        training_real = [curves[int(index)] for index in training_indices]
        validation_real = [curves[int(index)] for index in validation_indices]
        training_augmented = list(training_real)
        for curve in training_real:
            training_augmented.extend(
                augment_curve(curve, rng) for _ in range(args.augment_per_real)
            )
        train_points = build_points(training_augmented)
        real_train_points = build_points(training_real)
        location = np.mean(train_points, axis=0)
        scale = np.std(train_points, axis=0)
        scale[scale < 1e-8] = 1.0
        standardized = (train_points - location) / scale
        standardized_real = (real_train_points - location) / scale
        candidates: dict[int, tuple[GaussianMixture, float]] = {}
        for components in range(2, 6):
            candidate = fit_gmm(standardized, components)
            candidates[components] = (candidate, gmm_bic(candidate, standardized_real))
        selected_components = min(candidates, key=lambda value: candidates[value][1])
        cross_model, _ = candidates[selected_components]
        cross_mean, _ = gmr(cross_model, phase, location, scale)
        normalized_errors = [
            float(np.sqrt(np.mean(((curve - cross_mean) / scale[1:]) ** 2)))
            for curve in validation_real
        ]

        final_augmented = list(curves)
        for curve in curves:
            final_augmented.extend(augment_curve(curve, rng) for _ in range(args.augment_per_real))
        final_points = build_points(final_augmented)
        final_location = np.mean(final_points, axis=0)
        final_scale = np.std(final_points, axis=0)
        final_scale[final_scale < 1e-8] = 1.0
        final_standardized = (final_points - final_location) / final_scale
        final_model = fit_gmm(final_standardized, selected_components)
        mean, covariance = gmr(final_model, phase, final_location, final_scale)
        standard_deviation = np.sqrt(
            np.maximum(np.diagonal(covariance, axis1=1, axis2=2), 0.0)
        )
        execution_target = apply_execution_boundaries(mean)
        reference_dmp = fit_dmp(execution_target)
        reconstructed = apply_execution_boundaries(
            rollout_dmp(reference_dmp, args.samples)
        )
        dmp_error = float(
            np.sqrt(np.mean(((reconstructed - execution_target) / final_scale[1:]) ** 2))
        )
        technique_payload = {
            "real_segments": len(curves),
            "training_real_segments": len(training_real),
            "validation_real_segments": len(validation_real),
            "synthetic_per_real": args.augment_per_real,
            "final_synthetic_segments": len(curves) * args.augment_per_real,
            "selected_components": selected_components,
            "bic_by_components": {
                str(key): float(value[1]) for key, value in candidates.items()
            },
            "validation_normalized_rmse": float(np.mean(normalized_errors)),
            "dmp_normalized_rmse": dmp_error,
            "configured_amplitude_mm": DEFAULT_AMPLITUDE_MM[technique],
            "configured_repeats": 3,
            "gmr_mean": mean.tolist(),
            "gmr_std": standard_deviation.tolist(),
            "bounded_execution_target": execution_target.tolist(),
            "dmp_reference": reconstructed.tolist(),
            "primitive_dmp": primitive_rollout.tolist(),
            "gmm": {
                "location": final_location.tolist(),
                "scale": final_scale.tolist(),
                "weights": final_model.weights.tolist(),
                "means": final_model.means.tolist(),
                "covariances": final_model.covariances.tolist(),
                "iterations": final_model.iterations,
            },
            "reference_dmp_model": serialize_dmp(reference_dmp),
            "primitive_dmp_model": {
                "type": "gated_rhythmic_dmp",
                "contact_start_phase": 0.16,
                "contact_end_phase": 0.84,
                "repeats": 3,
                "amplitude_source": "configured_not_learned",
            },
        }
        payload["techniques"][technique] = technique_payload
        metrics[technique] = {
            key: technique_payload[key]
            for key in (
                "real_segments",
                "training_real_segments",
                "validation_real_segments",
                "final_synthetic_segments",
                "selected_components",
                "bic_by_components",
                "validation_normalized_rmse",
                "dmp_normalized_rmse",
            )
        }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.output_dir / "formal_imitation_model.json"
    model_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.output_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_report(args.output_dir / "formal_imitation_report.png", payload, real_curves)
    readme = f"""# GMM/GMR + DMP 阶段性模型

- 数据源：`{args.processed_root.resolve()}`
- 点筋真实有效片段：{len(real_curves['dianjin'])}
- 分筋真实有效片段：{len(real_curves['fenjin'])}
- 每条真实训练记录的受控增强数：{args.augment_per_real}
- 随机种子：{args.seed}

这是算法链路验证模型，不是临床或真机控制模型。增强数据不计入真实样本量；
力/力矩单位、传感器轴到按摩头坐标、IMU安装变换和工具重力补偿仍需标定。
当前数据没有位移真值，因此点筋与分筋拨动幅度仍分别配置为6 mm和12 mm。

离线运动学验证：

```bash
./massage action-sim both --formal-model {model_path.resolve()} --dry-run
```
"""
    (args.output_dir / "README.md").write_text(readme, encoding="utf-8")
    print(f"Formal model: {model_path.resolve()}")
    print(f"Report: {(args.output_dir / 'formal_imitation_report.png').resolve()}")
    for technique in TECHNIQUES:
        summary = metrics[technique]
        print(
            f"{technique}: real={summary['real_segments']}, "
            f"synthetic={summary['final_synthetic_segments']}, "
            f"K={summary['selected_components']}, "
            f"validation NRMSE={summary['validation_normalized_rmse']:.3f}, "
            f"DMP NRMSE={summary['dmp_normalized_rmse']:.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
