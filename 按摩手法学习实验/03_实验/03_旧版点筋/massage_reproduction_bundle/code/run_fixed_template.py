"""Fixed-training-template registered-shape evaluation and raw-time supplement."""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import platform
import shutil
import sys
import time
import unittest

import numpy as np
import pandas as pd

import run_experiment as previous
from fixed_registration import align_to_template, fit_training_template, state_hash

HERE = Path(__file__).resolve().parent
GROUPS = previous.GROUPS[3:]
AXES = ("registered_shape", "raw_time")
save, digest, stamp, log = previous.save, previous.digest, previous.stamp, previous.log


def assert_split(data, idx):
    expected = {"train": {"D02", "D03", "D05", "D07", "D08", "D14", "D16", "D17", "D18"},
                "validation": {"D10", "D12", "D13"}, "test": {"D04", "D11", "D20"}}
    for name, ids in expected.items():
        assert set(data["sample_ids"][idx[name]].astype(str)) == ids


def fit(args):
    out, source = args.output.resolve(), args.dataset.resolve()
    if out.exists():
        raise ValueError("A new output directory is required; do not overwrite a saved experiment")
    for folder in ("models", "traces", "qa", "figures", "reproduce", "data"):
        (out / folder).mkdir(parents=True, exist_ok=True)
    data, manifest, idx = previous.load_dataset(source)
    assert_split(data, idx)
    inputs = {"curves": digest(source / "curves.npz"), "manifest": digest(source / "manifest.csv"),
              "core": digest(args.core), "protocol": digest(HERE / "FIXED_TEMPLATE_PROTOCOL.md")}
    save(out / "qa/inputs_before.json", inputs)
    for name in ("curves.npz", "manifest.csv"):
        shutil.copy2(source / name, out / "data" / name)
    shutil.copytree(source / "raw", out / "data/raw")
    source_paths = [Path(__file__), HERE / "fixed_registration.py", HERE / "test_fixed_registration.py",
        HERE / "wave_math.py", HERE / "test_wave_math.py", HERE / "run_experiment.py",
        HERE / "FIXED_TEMPLATE_PROTOCOL.md", HERE / "PROTOCOL.md",
        Path(previous.models.__file__), Path(previous.old.__file__), args.core.resolve()]
    for name in ("check_fz_gmm_convergence.py", "run_fz_benchmark.py", "run_fz_wave_peak_benchmark.py"):
        candidate = HERE.parent / name
        source_paths.append(candidate if candidate.exists() else HERE / name)
    for path in source_paths:
        shutil.copy2(path, out / "reproduce" / path.name)
    save(out / "qa/source_hashes.json", {p.name: digest(p) for p in source_paths})

    from test_fixed_registration import FixedRegistrationTest
    from test_wave_math import WaveMathTest
    tests = unittest.TestSuite([unittest.defaultTestLoader.loadTestsFromTestCase(cls)
                               for cls in (FixedRegistrationTest, WaveMathTest)])
    stream = io.StringIO()
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(tests)
    (out / "qa/unit_tests.txt").write_text(stream.getvalue(), encoding="utf-8")
    if not result.wasSuccessful():
        raise AssertionError(stream.getvalue())
    log(f"Passed {result.testsRun} mathematical and fixed-template tests")

    t, ids = data["t"], data["sample_ids"].astype(str)
    raw_train, raw_val = data["curves"][idx["train"]], data["curves"][idx["validation"]]
    started = time.monotonic()
    template, train, train_registration = fit_training_template(raw_train, t, ids[idx["train"]])
    assert set(template["fit_ids"]) == set(ids[idx["train"]])
    save(out / "models/fixed_training_template.json", template)
    template_file_hash = digest(out / "models/fixed_training_template.json")
    save(out / "models/train_registration.json", train_registration)
    val, val_registration = align_to_template(raw_val, t, ids[idx["validation"]], template)
    save(out / "models/validation_registration.json", val_registration)
    log(f"Fixed template from training9: {template['medoid_id']}; validation3 transformed, not fitted")
    core = previous.old.load_core(args.core.resolve())
    raw_scale = max(float(np.median(raw_train.std(axis=1))), 1.0)
    selected = previous.search(core, train, val, t, out, raw_scale)
    save(out / "selected_parameters.json", selected)
    log("Selection finished against aligned validation; refit12 with unchanged training9 template")

    # Pool already-transformed records; do not refit registration on validation.
    joint_ids = np.r_[ids[idx["train"]], ids[idx["validation"]]]
    joint_curves = np.vstack([train, val])
    joint_maps = np.vstack([train_registration["time_maps"], val_registration["time_maps"]])
    pool_indices = np.sort(np.r_[idx["train"], idx["validation"]])
    pool_ids = ids[pool_indices]
    pool_order = [int(np.flatnonzero(joint_ids == i)[0]) for i in pool_ids]
    pool, pool_maps = joint_curves[pool_order], joint_maps[pool_order]
    pool_registration = {"ids": pool_ids.tolist(), "medoid_id": template["medoid_id"],
        "template_sha256": state_hash(template), "time_maps": pool_maps.tolist(),
        "template_refitted": False, "force_scale_N": template["force_scale_N"],
        "band_fraction": template["band_fraction"], "gamma": template["gamma"],
        "mean_abs_shift_pct": float(np.mean(abs(pool_maps-t))*100),
        "maximum_abs_shift_pct": float(np.max(abs(pool_maps-t))*100)}
    save(out / "models/refit_registration.json", pool_registration)
    pred, slopes, states = previous.refit(core, pool, t, selected, out)
    assert set(pred) == set(GROUPS)
    assert all(np.isfinite(p).all() and p.shape == t.shape for p in pred.values())
    frozen_path = out / "models/frozen_predictions.json"
    save(frozen_path, {"frozen_at": stamp(), "time": t.tolist(), "groups": list(GROUPS),
        "predictions": {g: pred[g].tolist() for g in GROUPS},
        "analytic_slopes": {g: slopes[g].tolist() for g in GROUPS}, "states": states,
        "training_ids": pool_ids.tolist(), "test_ids": ids[idx["test"]].tolist(),
        "alignment_template_fit_ids": template["fit_ids"], "template_sha256": state_hash(template),
        "diagnostic_template_prediction": template["reference_force_N"]})
    np.savez_compressed(out / "data/alignment_fit.npz", t=t, train_ids=ids[idx["train"]],
        train_original=raw_train, train_aligned=train, validation_ids=ids[idx["validation"]],
        validation_original=raw_val, validation_aligned=val, pool_ids=pool_ids,
        pool_original=data["curves"][pool_indices], pool_aligned=pool)
    assert digest(out / "models/fixed_training_template.json") == template_file_hash
    assert digest(source / "curves.npz") == inputs["curves"]
    assert digest(source / "manifest.csv") == inputs["manifest"]
    assert digest(HERE / "FIXED_TEMPLATE_PROTOCOL.md") == inputs["protocol"]
    save(out / "fit_manifest.json", {"status": "frozen_before_test_registration_and_scoring",
        "frozen_at": stamp(), "frozen_predictions_sha256": digest(frozen_path), "inputs": inputs,
        "template_file_sha256": template_file_hash, "template_state_sha256": state_hash(template),
        "train_ids": ids[idx["train"]].tolist(), "validation_ids": ids[idx["validation"]].tolist(),
        "test_ids": ids[idx["test"]].tolist(), "validation_force_scale_N": raw_scale,
        "fit_elapsed_s": time.monotonic()-started, "python": sys.version, "platform": platform.platform(),
        "unit_tests_passed": result.testsRun, "test_targets_used_for_fitting_or_selection": False,
        "template_fit_on_training9_only": True, "template_refitted_on_pool12": False,
        "test_targets_used_for_offline_evaluation_registration": True,
        "new_blinded_test": False, "hardware_used": False, "augmentation": False})
    log(f"FIT COMPLETE: {out}")


def summarize(rows, groups):
    result = []
    for axis in AXES:
        for group in groups:
            block = rows[(rows.evaluation_axis == axis) & (rows.group == group)]
            assert len(block) == 3
            row = {"evaluation_axis": axis, "group": group, "n_test": 3}
            for metric in previous.ALL_METRICS:
                row[metric+"_mean"] = float(block[metric].mean())
                row[metric+"_std"] = float(block[metric].std(ddof=1))
            result.append(row)
    return pd.DataFrame(result)


def evaluate(args):
    out = args.output.resolve()
    if (out / "evaluation_manifest.json").exists():
        raise ValueError("Already evaluated; do not overwrite saved results")
    fit_manifest = json.loads((out / "fit_manifest.json").read_text(encoding="utf-8"))
    frozen_path = out / "models/frozen_predictions.json"
    assert digest(frozen_path) == fit_manifest["frozen_predictions_sha256"]
    assert digest(out / "models/fixed_training_template.json") == fit_manifest["template_file_sha256"]
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    template = json.loads((out / "models/fixed_training_template.json").read_text(encoding="utf-8"))
    assert state_hash(template) == fit_manifest["template_state_sha256"]
    evaluation_started = stamp()
    data, manifest, idx = previous.load_dataset(out / "data")
    assert_split(data, idx)
    t, ids = data["t"], data["sample_ids"][idx["test"]].astype(str)
    raw = data["curves"][idx["test"]]
    aligned, registration = align_to_template(raw, t, ids, template)
    save(out / "models/test_registration.json", registration)
    np.savez_compressed(out / "data/alignment_test.npz", t=t, ids=ids, original=raw,
                        aligned=aligned, time_maps=np.asarray(registration["time_maps"]))
    metrics, prediction_rows, diagnostics, descriptions = [], [], [], []
    for axis, targets in (("registered_shape", aligned), ("raw_time", raw)):
        for group in GROUPS:
            p = np.asarray(frozen["predictions"][group])
            for sid, target in zip(ids, targets):
                metrics.append({"evaluation_axis": axis, "group": group, "sample_id": sid,
                                **previous.score(p, target, t)})
                prediction_rows.extend({"evaluation_axis": axis, "group": group, "sample_id": sid,
                    "time_pct": float(x*100), "prediction_N": float(v), "target_N": float(y)}
                    for x, v, y in zip(t, p, target))
        for sid, target in zip(ids, targets):
            diagnostics.append({"evaluation_axis": axis, "group": "template_only", "sample_id": sid,
                **previous.score(np.asarray(template["reference_force_N"]), target, t)})
            descriptions.append({"evaluation_axis": axis, "group": "test", "sample_id": sid,
                                  **previous.curve_description(target, t)})
    for group in GROUPS:
        descriptions.append({"evaluation_axis": "reference", "group": group, "sample_id": "model",
                              **previous.curve_description(np.asarray(frozen["predictions"][group]), t)})
    frame, points = pd.DataFrame(metrics), pd.DataFrame(prediction_rows)
    assert len(frame) == 36 and np.isfinite(frame[list(previous.ALL_METRICS)].to_numpy()).all()
    frame.to_csv(out / "test_metrics.csv", index=False)
    points.to_csv(out / "test_predictions.csv", index=False)
    summary = summarize(frame, GROUPS)
    summary.to_csv(out / "test_summary.csv", index=False)
    diagnostic_frame = pd.DataFrame(diagnostics)
    diagnostic_frame.to_csv(out / "template_diagnostic_metrics.csv", index=False)
    summarize(diagnostic_frame, ("template_only",)).to_csv(out / "template_diagnostic_summary.csv", index=False)
    pd.DataFrame(descriptions).to_csv(out / "curve_descriptions.csv", index=False)
    for axis in AXES:
        summary[summary.evaluation_axis == axis].to_csv(out / f"{axis}_summary.csv", index=False)
    assert digest(frozen_path) == fit_manifest["frozen_predictions_sha256"]
    assert digest(out / "models/fixed_training_template.json") == fit_manifest["template_file_sha256"]
    assert digest(out / "data/curves.npz") == fit_manifest["inputs"]["curves"]
    save(out / "evaluation_manifest.json", {"status": "computed", "evaluation_started_at": evaluation_started,
        "evaluated_at": stamp(), "frozen_predictions_sha256": digest(frozen_path),
        "template_file_sha256": digest(out / "models/fixed_training_template.json"),
        "test_alignment_sha256": digest(out / "data/alignment_test.npz"),
        "common_test_targets_across_all_methods": True, "method_specific_test_warping": False,
        "model_uses_test_time_inverse_map": False, "test_registered_after_model_freeze": True,
        "same_predictions_for_both_evaluation_axes": True, "model_metric_rows": len(frame),
        "new_blinded_external_test": False, "hardware_used": False})
    log("EVALUATION COMPLETE: registered-shape main results and raw-time supplement")
    print(summary[["evaluation_axis", "group", "rmse_N_mean", "peak_error_N_mean",
                   "central_r_mean", "local_wave_r_mean"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("fit", "evaluate"))
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--core", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    (fit if args.mode == "fit" else evaluate)(args)
