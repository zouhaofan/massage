"""Extend frozen force-learning references with a DMP-constrained counterpart."""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import shutil
import time
import unittest

import numpy as np
import pandas as pd

import four_method_models as new
from extrema_metrics import detect_events, event_scores, match_events

previous, wave = new.previous, new.wave
save, digest, stamp, log = previous.save, previous.digest, previous.stamp, previous.log
HERE = Path(__file__).resolve().parent
NAMES = {
    "gmr_bpnn_dmp": "GMR+BPNN-DMP 力度曲线学习方法",
    "gmr_kmp": "GMR+KMP 力度曲线学习方法",
    "joint_waveform_gmr_bpnn_dmp": "基于力度—变化率联合建模与波形保持优化的 GMR+BPNN-DMP 方法",
    "joint_waveform_gmr_kmp": "基于力度—变化率联合建模与波形保持优化的 GMR+KMP 方法",
}
REUSED = {"gmr_bpnn_dmp": "B_BPNN", "gmr_kmp": "B_KMP",
          "joint_waveform_gmr_kmp": "D_waveform"}
NEW = "joint_waveform_gmr_bpnn_dmp"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def reconstruct_reused(frozen):
    t = np.asarray(frozen["time"])
    states, predictions = frozen["states"], {}
    predictions["gmr_bpnn_dmp"] = new.reconstruct(states["B_BPNN"]["bpnn_dmp"], t)[0]
    state = states["B_KMP"]
    predictions["gmr_kmp"], _ = previous.old.fit_kmp(t, np.asarray(state["gmm"]["gmr_reference"]),
        np.asarray(state["gmm"]["gmr_variance"]), t, state["kmp"]["length_scale"], state["kmp"]["lambda"])
    reference = states["C_FD_KMP"]["kmp"]
    base, base_slope = wave.query_derivative_kmp(t, reference)
    correction = states["D_waveform"]
    np.testing.assert_allclose(base, correction["base"], atol=1e-8)
    np.testing.assert_allclose(base_slope, correction["base_slope"], atol=1e-7)
    basis, _ = wave.kernel_basis(t, correction["length_scale"])
    predictions["joint_waveform_gmr_kmp"] = base+basis @ np.asarray(correction["weights"])
    for name, original in REUSED.items():
        np.testing.assert_allclose(predictions[name], frozen["predictions"][original], atol=1e-8)
    return predictions


def fit(args):
    source, out = args.source.resolve(), args.output.resolve()
    if out.exists():
        raise ValueError("Output must be a new directory")
    for folder in ("models", "data", "qa", "traces", "figures", "reproduce"):
        (out/folder).mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    tracked = [source/"models/frozen_predictions.json", source/"models/fixed_training_template.json",
               source/"data/alignment_fit.npz", source/"data/curves.npz", source/"data/manifest.csv",
               source/"selected_parameters.json", source/"fit_manifest.json"]
    tracked += sorted((source/"models").glob("train_joint_k*.json"))
    inputs = {str(p): digest(p) for p in tracked}
    protocol = HERE/"FOUR_METHOD_PROTOCOL.md"
    save(out/"qa/inputs_before.json", inputs)
    shutil.copytree(source/"reproduce", out/"reproduce", dirs_exist_ok=True)
    for filename in ("run_four_method.py", "four_method_models.py", "test_four_method.py",
                     "extrema_metrics.py", "test_extrema_metrics.py", "FOUR_METHOD_PROTOCOL.md"):
        shutil.copy2(HERE/filename, out/"reproduce"/filename)
    for filename in ("alignment_fit.npz", "curves.npz", "manifest.csv"):
        shutil.copy2(source/"data"/filename, out/"data"/filename)
    shutil.copytree(source/"data/raw", out/"data/raw")
    shutil.copy2(source/"models/fixed_training_template.json", out/"models/fixed_training_template.json")
    shutil.copy2(source/"models/frozen_predictions.json", out/"models/source_frozen_predictions.json")
    shutil.copy2(source/"selected_parameters.json", out/"models/source_selected_parameters.json")
    for path in (source/"models").glob("train_joint_k*.json"):
        shutil.copy2(path, out/"models"/path.name)

    from test_four_method import FourMethodTest
    from test_wave_math import WaveMathTest
    from test_extrema_metrics import ExtremaMetricTest
    classes = (FourMethodTest, WaveMathTest, ExtremaMetricTest)
    suite = unittest.TestSuite([unittest.defaultTestLoader.loadTestsFromTestCase(c) for c in classes])
    stream = io.StringIO()
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    (out/"qa/unit_tests.txt").write_text(stream.getvalue(), encoding="utf-8")
    if not result.wasSuccessful():
        raise AssertionError(stream.getvalue())
    log(f"Unit tests PASS: {result.testsRun}")

    frozen = read(source/"models/frozen_predictions.json")
    original_manifest = read(source/"fit_manifest.json")
    assert digest(source/"models/frozen_predictions.json") == original_manifest["frozen_predictions_sha256"]
    predictions = reconstruct_reused(frozen)
    fitdata = np.load(out/"data/alignment_fit.npz", allow_pickle=False)
    t, train, validation, pool = (fitdata[k] for k in ("t", "train_aligned", "validation_aligned", "pool_aligned"))
    assert set(fitdata["train_ids"]) == {"D02", "D03", "D05", "D07", "D08", "D14", "D16", "D17", "D18"}
    assert set(fitdata["validation_ids"]) == {"D10", "D12", "D13"}
    assert len(pool) == 12 and set(fitdata["pool_ids"]) == set(frozen["training_ids"])
    scale = original_manifest["validation_force_scale_N"]
    rows, best = [], None
    for k in (2, 3, 4, 6):
        joint = read(out/"models"/f"train_joint_k{k}.json")
        assert joint["converged"]
        mean = np.asarray(joint["reference_mean"])
        initializer = new.initialize(mean[:, 0], mean[:, 1]/joint["q"], t)
        save(out/"models"/f"initializer_k{k}.json", initializer)
        for weight in (.25, 1., 4.):
            for ridge in (.001, .01):
                log(f"New BPNN-DMP candidate: k={k}, waveform={weight}, ridge={ridge}")
                prediction, slope, state = new.fit_output(initializer, train, t, weight, ridge)
                params = {"components": k, "hidden": 4, "waveform_weight": weight, "ridge": ridge}
                scores = new.models.validation_scores(prediction, validation, t, scale)
                row = {"candidate": len(rows), "eligible": state["success"], **params,
                       "iterations": state["iterations"], "message": state["message"], **scores}
                rows.append(row)
                save(out/"models"/f"candidate_{row['candidate']:02d}.json", {"parameters": params,
                    "state": state, "prediction": prediction.tolist(), "slope": slope.tolist(), "validation": scores})
                pd.DataFrame(rows).to_csv(out/"validation_search.csv", index=False)
                log(f"candidate={row['candidate']}, converged={state['success']}, steps={state['iterations']}, validation objective={scores['objective']:.6f}")
                if state["success"] and (best is None or scores["objective"] < best["validation"]["objective"]):
                    best = {"candidate": row["candidate"], "parameters": params, "validation": scores}
    if best is None:
        raise RuntimeError("All candidates failed to converge; no valid new method")
    selected = read(source/"selected_parameters.json")
    chosen = {name: {"origin": "reused_frozen", **selected[old]} for name, old in REUSED.items()}
    chosen[NEW] = {"origin": "new_fit", **best}
    save(out/"selected_parameters.json", chosen)
    log(f"Validation selection frozen: {best['parameters']}")

    params = best["parameters"]
    core = previous.old.load_core(out/"reproduce/train_formal_imitation.py")
    mean, covariance, q, joint, trace = previous.joint_reference(core, pool, t, params["components"])
    assert joint["converged"]
    save(out/"models/refit_joint_reference.json", joint)
    pd.DataFrame(trace).to_csv(out/"traces/refit_joint.csv", index=False)
    initializer = new.initialize(mean[:, 0], mean[:, 1]/q, t)
    save(out/"models/refit_initializer.json", initializer)
    prediction, slope, state = new.fit_output(initializer, pool, t, params["waveform_weight"], params["ridge"])
    save(out/"models/refit_bpnn_dmp.json", state)
    if not state["success"]:
        raise RuntimeError(f"Selected refit did not converge: {state['message']}")
    predictions[NEW] = prediction
    save(out/"models/frozen_predictions.json", {"frozen_at": stamp(), "time": t.tolist(),
        "names": NAMES, "predictions": {g: np.asarray(predictions[g]).tolist() for g in NAMES},
        "new_state": state, "new_slope": slope.tolist(), "training_ids": fitdata["pool_ids"].tolist(),
        "source_predictions_sha256": digest(source/"models/frozen_predictions.json"),
        "template_sha256": digest(source/"models/fixed_training_template.json")})
    assert all(digest(Path(p)) == sha for p, sha in inputs.items())
    save(out/"fit_manifest.json", {"status": "frozen_before_new_evaluation", "frozen_at": stamp(),
        "source": str(source), "source_inputs": inputs, "protocol_sha256": digest(protocol),
        "frozen_predictions_sha256": digest(out/"models/frozen_predictions.json"),
        "unit_tests_passed": result.testsRun, "new_candidate_count": len(rows),
        "eligible_candidates": sum(bool(r["eligible"]) for r in rows), "fit_elapsed_s": time.monotonic()-started,
        "reused_references_reconstructed": True, "new_model_parameters": len(state["parameters"]),
        "new_model_free_output_correction": False, "new_model_refit_converged": state["success"],
        "test_arrays_read_during_extension_fit": False, "hardware_used": False,
        "new_blinded_test": False, "test_targets_used_for_selection": False})
    log(f"FIT COMPLETE: {out}")


def evaluate(args):
    out = args.output.resolve()
    if (out/"evaluation_manifest.json").exists():
        raise ValueError("Evaluation already exists")
    manifest = read(out/"fit_manifest.json")
    source = Path(manifest["source"])
    frozen = read(out/"models/frozen_predictions.json")
    assert digest(out/"models/frozen_predictions.json") == manifest["frozen_predictions_sha256"]
    evaluation_started = stamp()
    # Test data are first opened here, after the added method is frozen.
    source_test = source/"data/alignment_test.npz"
    shutil.copy2(source_test, out/"data/alignment_test.npz")
    a = np.load(out/"data/alignment_test.npz", allow_pickle=False)
    t, ids = a["t"], a["ids"].astype(str)
    assert set(ids) == {"D04", "D11", "D20"}
    np.testing.assert_allclose(new.reconstruct(frozen["new_state"], t)[0], frozen["predictions"][NEW], atol=1e-10)
    search = pd.read_csv(out/"validation_search.csv")
    eligible = search[search.eligible]
    assert int(eligible.loc[eligible.objective.idxmin(), "candidate"]) == read(out/"selected_parameters.json")[NEW]["candidate"]
    rows, longrows, all_events, matches = [], [], [], []
    for axis, targets in (("registered_shape", a["aligned"]), ("raw_time", a["original"])):
        for group, name in NAMES.items():
            p = np.asarray(frozen["predictions"][group])
            pe = detect_events(p, t)
            for sid, target in zip(ids, targets):
                te = detect_events(target, t)
                scores = previous.score(p, target, t)
                for tolerance in (3., 5., 8.):
                    pairs = match_events(pe, te, tolerance)
                    rows.append({"evaluation_axis": axis, "group": group, "method": name,
                        "sample_id": sid, "tolerance_pct": tolerance, **scores, **event_scores(pe, te, pairs)})
                    matches.extend({"evaluation_axis": axis, "group": group, "sample_id": sid,
                        "tolerance_pct": tolerance, "kind": pe[i]["kind"], "prediction_time_pct": pe[i]["time_pct"],
                        "target_time_pct": te[j]["time_pct"], "prediction_force_N": pe[i]["force_N"],
                        "target_force_N": te[j]["force_N"]} for i, j in pairs)
                for kind, events in (("prediction", pe), ("target", te)):
                    all_events.extend({"evaluation_axis": axis, "group": group, "sample_id": sid,
                                       "source": kind, **e} for e in events)
                longrows.extend({"evaluation_axis": axis, "group": group, "method": name,
                    "sample_id": sid, "time_pct": x*100, "prediction_N": force, "target_N": y}
                    for x, force, y in zip(t, p, target))
    frame = pd.DataFrame(rows)
    primary = frame[frame.tolerance_pct == 5.]
    assert len(frame) == 72 and len(primary) == 24
    frame.to_csv(out/"metrics_all_tolerances.csv", index=False, encoding="utf-8-sig")
    primary.to_csv(out/"metrics_primary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(longrows).to_csv(out/"figure_source.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(all_events).to_csv(out/"detected_events.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(matches).to_csv(out/"matched_pairs.csv", index=False, encoding="utf-8-sig")
    summary = []
    metric_names = list(previous.ALL_METRICS)+["extrema_mae_N", "peak_mae_N", "trough_mae_N", "f1", "precision", "recall", "matched_time_mae_pct"]
    for (axis, group, tolerance), block in frame.groupby(["evaluation_axis", "group", "tolerance_pct"], sort=False):
        row = {"evaluation_axis": axis, "group": group, "method": NAMES[group], "n_records": len(block), "tolerance_pct": tolerance}
        for metric in metric_names:
            row[metric+"_mean"] = float(block[metric].mean())
            row[metric+"_std"] = float(block[metric].std(ddof=1))
            row[metric+"_valid_records"] = int(block[metric].notna().sum())
        for metric in ("matched_events", "predicted_events", "true_events", "missed_events", "extra_events"):
            row[metric+"_total"] = int(block[metric].sum())
        summary.append(row)
    summary = pd.DataFrame(summary)
    summary.to_csv(out/"summary_all_tolerances.csv", index=False, encoding="utf-8-sig")
    summary[summary.tolerance_pct == 5.].to_csv(out/"summary_primary.csv", index=False, encoding="utf-8-sig")
    old_scores = pd.read_csv(source/"test_metrics.csv")
    for name, old in REUSED.items():
        left = primary[primary.group == name].sort_values(["evaluation_axis", "sample_id"])
        right = old_scores[old_scores.group == old].sort_values(["evaluation_axis", "sample_id"])
        np.testing.assert_allclose(left[list(previous.ALL_METRICS)], right[list(previous.ALL_METRICS)], atol=1e-8)
    for path, sha in manifest["source_inputs"].items():
        assert digest(Path(path)) == sha
    assert digest(out/"models/frozen_predictions.json") == manifest["frozen_predictions_sha256"]
    save(out/"evaluation_manifest.json", {"status": "PASS", "evaluation_started_at": evaluation_started,
        "evaluated_at": stamp(), "source_test_sha256": digest(source_test), "same_targets_all_methods": True,
        "same_predictions_both_axes": True, "reused_metrics_match_original": True, "old_inputs_unchanged": True,
        "new_output_reconstructed_from_network_through_dmp": True, "validation_argmin_checked": True,
        "metric_rows": len(frame), "primary_rows": len(primary), "frozen_predictions_sha256": manifest["frozen_predictions_sha256"],
        "new_blinded_test": False, "hardware_used": False})
    log("EVALUATION COMPLETE")
    print(summary[summary.tolerance_pct == 5.][["evaluation_axis", "group", "rmse_N_mean", "central_r_mean", "f1_mean", "extrema_mae_N_mean"]].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("fit", "evaluate"))
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    (fit if args.mode == "fit" else evaluate)(args)
