"""Supplement frozen references with extrema matching; never refit any model."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import shutil
import unittest

import numpy as np
import pandas as pd

from extrema_metrics import detect_events, event_scores, match_events
from test_extrema_metrics import ExtremaMetricTest

HERE = Path(__file__).resolve().parent
TOLERANCES = (3.0, 5.0, 8.0)
MEANS = ("extrema_mae_N", "peak_mae_N", "trough_mae_N", "matched_time_mae_pct",
         "precision", "recall", "f1", "rmse_N", "mae_N", "central_r", "peak_error_N")
COUNTS = ("matched_events", "predicted_events", "true_events", "missed_events", "extra_events",
          "matched_peaks", "matched_troughs", "true_peaks", "true_troughs", "predicted_peaks", "predicted_troughs")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def run(source, out):
    if out.exists():
        raise ValueError("Choose a new output directory; previous supplemental results are immutable")
    for directory in ("data", "qa", "reproduce", "figures"):
        (out / directory).mkdir(parents=True, exist_ok=True)
    inputs = ["models/frozen_predictions.json", "data/alignment_test.npz", "test_metrics.csv",
              "models/fixed_training_template.json", "selected_parameters.json", "fit_manifest.json"]
    hashes = {name: digest(source / name) for name in inputs}
    write_json(out / "qa/source_hashes.json", hashes)
    for name in inputs:
        shutil.copy2(source / name, out / "data" / Path(name).name)
    code = [Path(__file__), HERE / "extrema_metrics.py", HERE / "test_extrema_metrics.py",
            HERE / "EXTREMA_SUPPLEMENT_PROTOCOL.md"]
    for path in code:
        shutil.copy2(path, out / "reproduce" / path.name)
    protocol_hash = digest(HERE / "EXTREMA_SUPPLEMENT_PROTOCOL.md")
    write_json(out / "qa/protocol_before.json", {"protocol_sha256": protocol_hash,
        "primary_tolerance_pct": 5.0, "sensitivity_tolerances_pct": [3.0, 8.0],
        "detection_prominence_N": 1.0, "detection_distance_pct": 8.0,
        "full_curve_detection_no_endpoints": True, "predictions_not_refitted": True})
    stream = io.StringIO()
    tests = unittest.TextTestRunner(stream=stream, verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(ExtremaMetricTest))
    (out / "qa/unit_tests.txt").write_text(stream.getvalue(), encoding="utf-8")
    if not tests.wasSuccessful():
        raise AssertionError(stream.getvalue())
    frozen = json.loads((source / inputs[0]).read_text(encoding="utf-8"))
    fit = json.loads((source / "fit_manifest.json").read_text(encoding="utf-8"))
    assert hashes[inputs[0]] == fit["frozen_predictions_sha256"]
    data = np.load(source / "data/alignment_test.npz", allow_pickle=False)
    t, ids = data["t"], data["ids"].astype(str)
    assert ids.tolist() == ["D04", "D11", "D20"]
    np.testing.assert_array_equal(t, frozen["time"])
    old = pd.read_csv(source / "test_metrics.csv").set_index(["evaluation_axis", "group", "sample_id"])
    groups = frozen["groups"]
    assert len(groups) == 6 and len(old) == 36
    prediction_events = {g: detect_events(frozen["predictions"][g], t) for g in groups}
    target_events = {}
    all_events, detailed, pairs_rows, scores_rows = [], [], [], []
    for group, events in prediction_events.items():
        all_events.extend({"evaluation_axis": "both", "role": "prediction", "group": group,
            "sample_id": "shared_reference", "event_id": i, **e} for i, e in enumerate(events))
    for axis, field in (("registered_shape", "aligned"), ("raw_time", "original")):
        for sid, target in zip(ids, data[field]):
            events = detect_events(target, t)
            target_events[(axis, sid)] = events
            all_events.extend({"evaluation_axis": axis, "role": "target", "group": "all_methods",
                "sample_id": sid, "event_id": i, **e} for i, e in enumerate(events))
            for group in groups:
                p_events = prediction_events[group]
                for tolerance in TOLERANCES:
                    pairs = match_events(p_events, events, tolerance)
                    base = {"evaluation_axis": axis, "group": group, "sample_id": sid,
                            "tolerance_pct": tolerance}
                    values = event_scores(p_events, events, pairs)
                    original_scores = old.loc[(axis, group, sid)]
                    scores_rows.append({**base, **values, **{k: float(original_scores[k])
                        for k in ("rmse_N", "mae_N", "central_r", "peak_error_N")}})
                    for p, q in pairs:
                        predicted, actual = p_events[p], events[q]
                        pairs_rows.append({**base, "predicted_event_id": p, "target_event_id": q,
                            "kind": predicted["kind"], "predicted_time_pct": predicted["time_pct"],
                            "target_time_pct": actual["time_pct"], "predicted_force_N": predicted["force_N"],
                            "target_force_N": actual["force_N"],
                            "abs_force_error_N": abs(predicted["force_N"]-actual["force_N"]),
                            "abs_time_error_pct": abs(predicted["time_pct"]-actual["time_pct"])})
                    used_p, used_t = {p for p, _ in pairs}, {q for _, q in pairs}
                    detailed.append({**base, "predicted_events": p_events, "target_events": events,
                        "pairs": [list(pair) for pair in pairs],
                        "unmatched_predicted_ids": [i for i in range(len(p_events)) if i not in used_p],
                        "unmatched_target_ids": [i for i in range(len(events)) if i not in used_t]})
    scores, pairs = pd.DataFrame(scores_rows), pd.DataFrame(pairs_rows)
    assert len(scores) == 108
    scores.to_csv(out / "metrics_all_tolerances.csv", index=False)
    scores[scores.tolerance_pct == 5].to_csv(out / "metrics_primary.csv", index=False)
    pairs.to_csv(out / "matched_event_pairs.csv", index=False)
    pd.DataFrame(all_events).to_csv(out / "detected_events.csv", index=False)
    write_json(out / "event_matching.json", detailed)
    summary_rows = []
    for (axis, group, tolerance), block in scores.groupby(["evaluation_axis", "group", "tolerance_pct"], sort=False):
        row = {"evaluation_axis": axis, "group": group, "tolerance_pct": tolerance, "n_records": len(block)}
        assert len(block) == 3
        for name in MEANS:
            values = block[name].dropna()
            row[name+"_valid_records"] = len(values)
            row[name+"_mean"] = float(values.mean()) if len(values) else float("nan")
            row[name+"_std"] = float(values.std(ddof=1)) if len(values) >= 2 else float("nan")
        for name in COUNTS:
            row[name+"_total"] = int(block[name].sum())
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out / "summary_all_tolerances.csv", index=False)
    primary = summary[summary.tolerance_pct == 5]
    primary.to_csv(out / "summary_primary.csv", index=False)
    # Recompute counts and errors from the recorded pair lists, not the scorer.
    for d in detailed:
        axis, group, sid, tolerance = [d[k] for k in ("evaluation_axis", "group", "sample_id", "tolerance_pct")]
        row = scores[(scores.evaluation_axis == axis) & (scores.group == group) &
                     (scores.sample_id == sid) & (scores.tolerance_pct == tolerance)].iloc[0]
        indices = d["pairs"]
        pi, ti = [p for p, _ in indices], [q for _, q in indices]
        assert len(pi) == len(set(pi)) and len(ti) == len(set(ti))
        assert all(b > a for a, b in zip(pi, pi[1:])) and all(b > a for a, b in zip(ti, ti[1:]))
        errors = []
        for p, q in indices:
            a, b = d["predicted_events"][p], d["target_events"][q]
            assert a["kind"] == b["kind"] and abs(a["time_pct"]-b["time_pct"]) <= tolerance+1e-9
            errors.append(abs(a["force_N"]-b["force_N"]))
        n_p, n_t, matches = len(d["predicted_events"]), len(d["target_events"]), len(indices)
        assert row.matched_events == matches and row.missed_events == n_t-matches and row.extra_events == n_p-matches
        if errors:
            np.testing.assert_allclose(row.extrema_mae_N, sum(errors)/len(errors), atol=1e-12)
        else:
            assert np.isnan(row.extrema_mae_N)
        if n_p+n_t:
            np.testing.assert_allclose(row.f1, 2*matches/(n_p+n_t), atol=1e-12)
        else:
            assert np.isnan(row.f1)
        original_scores = old.loc[(axis, group, sid)]
        for key in ("rmse_N", "mae_N", "central_r", "peak_error_N"):
            np.testing.assert_array_equal(row[key], original_scores[key])
    assert all(digest(source / p) == sha for p, sha in hashes.items())
    assert digest(HERE / "EXTREMA_SUPPLEMENT_PROTOCOL.md") == protocol_hash
    write_json(out / "qa/verification.json", {"status": "PASS", "unit_tests": tests.testsRun,
        "metric_rows_verified": len(scores), "primary_rows": 36, "all_six_methods_retained": True,
        "source_and_predictions_unchanged": True, "no_model_fitting_or_registration": True,
        "matching_one_to_one_monotone_same_type": True, "matching_not_force_dependent": True,
        "missing_extrema_not_dropped": True, "undefined_mae_not_zero_filled": True,
        "original_scores_unchanged": True, "protocol_sha256": protocol_hash,
        "frozen_predictions_sha256": hashes[inputs[0]], "sensitivity_tolerances_not_selected": True})
    print(primary[primary.evaluation_axis == "registered_shape"][["group", "extrema_mae_N_mean", "f1_mean",
        "matched_events_total", "true_events_total", "missed_events_total", "extra_events_total",
        "extrema_mae_N_valid_records"]].to_string(index=False))
    print(f"PASS: {tests.testsRun} tests and {len(scores)} event-metric rows; no refitting")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.source.resolve(), args.output.resolve())
