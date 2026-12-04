"""Independently check fixed-metric artifacts without fitting or re-alignment."""
import argparse
import csv
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
from scipy.stats import pearsonr


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(out):
    hashes = json.loads((out/"input_hashes.json").read_text(encoding="utf-8"))
    for path, expected in hashes.items():
        assert sha(Path(path)) == expected
    protocol = json.loads((out/"metric_protocol.json").read_text(encoding="utf-8"))
    assert protocol["primary_metrics"] == ["rmse_N", "central_r", "f1"]
    a = np.load(out/"data/evaluation_curves.npz", allow_pickle=False)
    scores = pd.read_csv(out/"scores_per_record.csv")
    summary = pd.read_csv(out/"summary_metrics.csv")
    matches = pd.read_csv(out/"matched_events.csv")
    events = pd.read_csv(out/"detected_events.csv")
    assert len(scores) == 36 and len(summary) == 12
    for row in scores.itertuples():
        p = a[row.group]
        index = int(np.flatnonzero(a["ids"] == row.sample_id)[0])
        y = a["aligned" if row.evaluation_axis == "registered_shape" else "original"][index]
        mask = (a["t"] >= .25) & (a["t"] <= .85)
        rmse = np.linalg.norm(p-y)/np.sqrt(len(y))
        r = pearsonr(p[mask], y[mask]).statistic
        selected = matches[(matches.evaluation_axis == row.evaluation_axis) & (matches.group == row.group) & (matches.sample_id == row.sample_id)]
        detected = events[(events.evaluation_axis == row.evaluation_axis) & (events.group == row.group) & (events.sample_id == row.sample_id)]
        npred = len(detected[detected.source == "prediction"])
        ntrue = len(detected[detected.source == "target"])
        assert len(selected) == row.matched_events
        assert npred-len(selected) == row.extra_events and ntrue-len(selected) == row.missed_events
        assert not selected.predicted_time_pct.duplicated().any()
        assert not selected.target_time_pct.duplicated().any()
        assert ((selected.predicted_time_pct-selected.target_time_pct).abs() <= 5.+1e-9).all()
        amplitude = abs(selected.predicted_force_N-selected.target_force_N).mean()
        np.testing.assert_allclose([row.rmse_N, row.central_r, row.f1, row.extrema_mae_N],
            [rmse, r, 2*len(selected)/(npred+ntrue), amplitude], atol=1e-10)
    for row in summary.itertuples():
        block = scores[(scores.group == row.group) & (scores.evaluation_axis == row.evaluation_axis)]
        for metric in ("rmse_N", "central_r", "f1", "extrema_mae_N", "mae_N", "peak_error_N"):
            v = block[metric].dropna().to_numpy()
            np.testing.assert_allclose([getattr(row, metric+"_mean"), getattr(row, metric+"_sd")],
                                      [np.mean(v), np.std(v, ddof=1)], atol=1e-10)
            assert len(v) == getattr(row, metric+"_n")
    old_map = {"gmr_bpnn_dmp": "B_BPNN", "gmr_kmp": "B_KMP", "joint_force_slope_gmr_kmp": "C_FD_KMP",
               "joint_output_gmr_kmp": "D0_output", "joint_waveform_gmr_kmp": "D_waveform"}
    check_count = 0
    for path in hashes:
        if not path.endswith("metrics_primary.csv"):
            continue
        source = pd.read_csv(path)
        mapping = old_map if "fixed_template_extrema" in path else {g:g for g in source.group.unique()}
        for group, previous in mapping.items():
            left = scores[scores.group == group].sort_values(["evaluation_axis", "sample_id"])
            right = source[source.group == previous].sort_values(["evaluation_axis", "sample_id"])
            columns = ["rmse_N", "central_r", "f1", "extrema_mae_N", "mae_N", "peak_error_N", "matched_events", "missed_events", "extra_events"]
            np.testing.assert_allclose(left[columns].to_numpy(float), right[columns].to_numpy(float), atol=1e-10)
            check_count += len(left)
    with (out/"main_comparison.csv").open(encoding="utf-8-sig", newline="") as handle:
        table = list(csv.reader(handle))
        assert len(table) == 5 and len(table[0]) == 4
    text = (out/"RESULTS.html").read_text(encoding="utf-8")
    assert "LWR" not in text and "D0_output" not in text
    links = []
    class Links(HTMLParser):
        def handle_starttag(self, tag, attrs):
            links.extend(v for k,v in attrs if k in ("src", "href"))
    Links().feed(text)
    assert all((out/p).is_file() for p in links if p != "qa/verification.json")
    unit_log = (out/"qa/unit_tests.txt").read_text(encoding="utf-8")
    assert "Ran 14 tests" in unit_log and "\nOK" in unit_log
    result = {"status": "PASS", "metric_version": protocol["version"], "tests_passed": 14,
        "per_record_rows": 36, "summary_rows": 12, "old_metric_rows_reconciled": check_count,
        "source_hashes_unchanged": True, "all_three_primary_metrics_independently_recomputed": True,
        "conditional_amplitude_metrics_checked": True, "html_links_checked": len(links),
        "history_files_audited": len(json.loads((out/"metric_inventory.json").read_text(encoding="utf-8"))),
        "fitting_performed": False, "hardware_used": False, "post_hoc_reporting_audit": True}
    (out/"qa/verification.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    shutil.copy2(Path(__file__), out/"reproduce"/Path(__file__).name)
    shutil.copy2(Path(__file__).with_name("recompute_unified_metrics.py"), out/"reproduce/recompute_unified_metrics.py")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    verify(parser.parse_args().output.resolve())
