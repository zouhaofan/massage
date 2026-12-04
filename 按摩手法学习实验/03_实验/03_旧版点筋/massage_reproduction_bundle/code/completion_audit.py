"""Requirement-level completion check, without fitting or changing predictions."""
import argparse
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.paths = []

    def handle_starttag(self, tag, attrs):
        self.paths.extend(v for k, v in attrs if k in ("src", "href"))


def run(out):
    fit = read(out / "fit_manifest.json")
    evaluation = read(out / "evaluation_manifest.json")
    verification = read(out / "qa/verification.json")
    assert verification["status"] == "PASS"
    assert evaluation["status"] == "computed_and_verified"
    assert sha(out / "models/frozen_predictions.json") == fit["frozen_predictions_sha256"]
    scores = pd.read_csv(out / "test_metrics.csv")
    summary = pd.read_csv(out / "test_summary.csv").set_index("group")
    assert len(scores) == 27 and scores.groupby("group").size().eq(3).all()
    assert {"A_LWR", "A_BPNN", "A_KMP", "B_LWR", "B_BPNN", "B_KMP", "C_FD_KMP", "D0_output", "D_waveform"} == set(summary.index)
    for group, block in scores.groupby("group"):
        for metric in scores.columns[2:]:
            np.testing.assert_allclose(summary.loc[group, metric + "_mean"], block[metric].mean(), atol=1e-12)
            np.testing.assert_allclose(summary.loc[group, metric + "_std"], block[metric].std(ddof=1), atol=1e-12)
    assert summary.loc["D_waveform", "rmse_N_mean"] > summary.loc["A_LWR", "rmse_N_mean"]
    assert summary.loc["D_waveform", "peak_error_N_mean"] < summary.loc["A_LWR", "peak_error_N_mean"]
    assert summary.loc["D_waveform", "central_r_mean"] < summary.loc["A_LWR", "central_r_mean"]
    for name in ("REPORT.md", "RESULTS.html", "results_table_zh.csv", "paired_rmse_changes.csv",
                 "reproduce/PROTOCOL.md", "reproduce/REPRODUCE.md", "qa/VISUAL_REVIEW.md"):
        assert (out / name).stat().st_size > 0
    links = Links()
    links.feed((out / "RESULTS.html").read_text(encoding="utf-8"))
    assert all((out / link).is_file() for link in links.paths)
    assert all(item["exit_code"] == 0 for item in read(out / "qa/artifact_audit_status.json"))
    for name in ("waveform_comparison", "per_record_comparison", "training_alignment"):
        for ext in ("pdf", "svg", "png"):
            assert (out / f"figures/{name}.{ext}").stat().st_size > 1000
        alignment = read(out / f"qa/{name}.alignment.json")
        assert alignment["verdict"] in ("PASS", "NOT APPLICABLE")
        collision = read(out / f"qa/{name}.collision.json")
        assert collision["verdict"] == "PASS"
    frozen_sources = read(out / "qa/source_hashes.json")
    assert all(sha(out / "reproduce" / name) == value for name, value in frozen_sources.items())
    assert sha(out / "baseline_original/models/frozen_models.json") == fit["inputs"]["baseline"]
    assert sha(out / "data/curves.npz") == fit["inputs"]["curves"]
    assert sha(out / "data/manifest.csv") == fit["inputs"]["manifest"]
    shutil.copy2(Path(__file__), out / "reproduce/completion_audit.py")
    evidence = {
        "status": "PASS", "scope": "three offline experiment steps, results and conclusions",
        "step1_training_only_registration_and_all_three_baselines": "models/*registration.json; B_* result rows",
        "step2_joint_force_derivative_learning": "C_FD_KMP frozen state; independent reconstruction",
        "step3_shape_time_loss_with_control": "D_waveform and D0_output frozen states; selected_parameters.json",
        "data_split_and_integrity": "15 real records, 9/3/3; immutable input hashes verified",
        "parameter_selection": "validation argmin independently verified, frozen before test scoring",
        "result_coverage": "nine groups times three records; every summary mean and SD recalculated",
        "conclusion": "more fluctuations and lower peak error, but worse original-time RMSE than original LWR",
        "deliverables": "HTML, Markdown, Chinese and full CSV tables, three PNG/PDF/SVG figures, source snapshots",
        "artifact_checks": "all relative HTML links exist; final figure audits passed; readable figures reviewed",
        "no_hardware_control": True, "new_blinded_test": False,
    }
    (out / "qa/completion_audit.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(evidence, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    run(p.parse_args().output.resolve())
