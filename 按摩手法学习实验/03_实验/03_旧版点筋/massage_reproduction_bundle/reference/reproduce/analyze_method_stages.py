"""Read frozen intermediate references for a bounded paper discussion; no fit."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from extrema_metrics import detect_events


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(source, extrema, out):
    out.mkdir(parents=True, exist_ok=True)
    files = [source / "models/frozen_predictions.json", source / "data/alignment_fit.npz",
             extrema / "summary_primary.csv"]
    hashes = {str(p): sha(p) for p in files}
    frozen = json.loads(files[0].read_text(encoding="utf-8"))
    fit = np.load(files[1], allow_pickle=False)
    t, pool = np.asarray(frozen["time"]), fit["pool_aligned"]
    pool_mean = pool.mean(axis=0)
    rows = []
    for group, label in [("B_BPNN", "GMR+BPNN-DMP"), ("B_KMP", "GMR+KMP"),
                         ("C_FD_KMP", "联合力与变化率")]:
        state = frozen["states"][group]
        reference = (np.asarray(state["gmm"]["reference_mean"])[:, 0] if group == "C_FD_KMP"
                     else np.asarray(state["gmm"]["gmr_reference"]))
        prediction = np.asarray(frozen["predictions"][group])
        for stage, curve in [("GMR参考", reference), ("最终输出", prediction)]:
            events = detect_events(curve, t)
            rows.append({"方法": label, "阶段": stage,
                         "波峰数": sum(e["kind"] == "peak" for e in events),
                         "波谷数": sum(e["kind"] == "trough" for e in events),
                         "与12条非测试均值的RMSE_N": float(np.sqrt(np.mean((curve-pool_mean)**2))),
                         "最终输出与GMR参考的RMSE_N": float(np.sqrt(np.mean((prediction-reference)**2))),
                         "最初力_N": float(curve[0]), "最终力_N": float(curve[-1]),
                         "GMM分量数": len(state["gmm"]["weights"]),
                         "GMM迭代数": state["gmm"]["iterations"],
                         "GMM收敛": state["gmm"]["converged"]})
        if group == "B_BPNN":
            np.testing.assert_allclose(rows[-1]["最终输出与GMR参考的RMSE_N"],
                                       state["bpnn_dmp"]["encoding_rmse_N"], atol=1e-12)
    stages = pd.DataFrame(rows)
    stages.to_csv(out / "frozen_stage_diagnostics.csv", index=False, encoding="utf-8-sig")
    summary = pd.read_csv(files[2])
    groups = ["B_BPNN", "B_KMP", "C_FD_KMP", "D0_output", "D_waveform"]
    selected = summary[summary.group.isin(groups)].copy()
    selected.to_csv(out / "scoped_method_results.csv", index=False, encoding="utf-8-sig")
    effects = []
    for axis in ("registered_shape", "raw_time"):
        block = summary[summary.evaluation_axis == axis].set_index("group")
        full = block.loc["D_waveform"]
        for base in ("B_BPNN", "B_KMP", "C_FD_KMP", "D0_output"):
            row = block.loc[base]
            effects.append({"evaluation_axis": axis, "comparator": base,
                "rmse_reduction_percent": float(100*(row.rmse_N_mean-full.rmse_N_mean)/row.rmse_N_mean),
                "f1_change_percentage_points": float(100*(full.f1_mean-row.f1_mean)),
                "central_r_change": float(full.central_r_mean-row.central_r_mean),
                "matched_extrema_mae_change_N": float(full.extrema_mae_N_mean-row.extrema_mae_N_mean)})
    pd.DataFrame(effects).to_csv(out / "full_method_relative_effects.csv", index=False)
    assert all(sha(Path(path)) == value for path, value in hashes.items())
    (out / "verification.json").write_text(json.dumps({"status": "PASS", "no_retraining": True,
        "inputs_unchanged": hashes, "intermediate_encoding_error_rechecked": True,
        "stage_metrics_are_not_generalization_scores": True}, indent=2), encoding="utf-8")
    print(stages.to_string(index=False))
    print(pd.DataFrame(effects).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--extrema", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.source.resolve(), args.extrema.resolve(), args.output.resolve())
