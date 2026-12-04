"""Replay saved models and audit selection without fitting or retuning."""
from __future__ import annotations

import argparse
from pathlib import Path
import json
import shutil

import run_unified_retune_v1 as experiment
import numpy as np
import pandas as pd


def run(out):
    manifest = experiment.read(out/"fit_manifest.json")
    assert experiment.sha(out/"models/frozen_predictions.npz") == manifest["prediction_sha256"]
    assert experiment.sha(out/"selected_parameters.json") == manifest["selected_parameters_sha256"]
    assert experiment.sha(out/"PROTOCOL.md") == manifest["protocol_sha256"]
    choices = experiment.read(out/"selected_parameters.json")
    protocol = experiment.read(out/"selection_protocol.json")
    candidates = pd.read_csv(out/"validation_search.csv")
    fit = np.load(out/"data/alignment_fit.npz",allow_pickle=False)
    frozen = np.load(out/"models/frozen_predictions.npz",allow_pickle=False)
    expected_counts = (4,160,8,960)
    checks = []
    for method,count in zip(experiment.METHODS,expected_counts):
        all_rows = candidates[candidates.method==method]
        assert len(all_rows)==count
        ordered = all_rows[all_rows.eligible].sort_values(
            ["objective","rmse_N","central_r","f1","candidate"],ascending=[True,True,False,False,True])
        best = ordered.iloc[0]
        assert int(best.candidate)==choices[method]["validation"]["candidate"]
        assert json.loads(best.parameters_json)==choices[method]["parameters"]
        selected_train = experiment.read(out/"models"/f"selected_train_{method}.json")
        values,_ = experiment.selection_metrics(np.asarray(selected_train["prediction"]),fit["validation_aligned"],
                                                fit["t"],protocol["S_N"])
        for key in (*experiment.PRIMARY,"objective"):
            np.testing.assert_allclose(values[key],choices[method]["validation"][key],atol=1e-12,rtol=0)
        model = experiment.read(out/"models"/f"refit_{method}.json")
        state,params,t = model["state"],model["parameters"],fit["t"]
        if method in (experiment.METHODS[0],experiment.METHODS[2]):
            replay = experiment.dmp.reconstruct(state["bpnn_dmp"],t)[0]
        elif method==experiment.METHODS[1]:
            gmm = state["gmm"]
            replay,_ = experiment.legacy.fit_kmp(t,np.asarray(gmm["gmr_reference"]),
                np.asarray(gmm["gmr_variance"]),t,params["length_scale"],params["lambda"])
        else:
            base,slope = experiment.wave.query_derivative_kmp(t,state["kmp"])
            correction=state["output_fit"]
            np.testing.assert_allclose(base,correction["base"],atol=1e-9,rtol=0)
            basis,dbasis = experiment.wave.kernel_basis(t,params["length_scale"])
            np.testing.assert_allclose(basis,correction["basis"],atol=1e-9,rtol=0)
            replay=base+basis@np.asarray(correction["weights"])
        error=float(np.max(abs(replay-frozen[method])))
        assert error<1e-8,(method,error)
        checks.append({"method":method,"candidate_count":count,"selection_is_validation_minimum":True,
                       "validation_score_recomputed":True,"refit_replay_max_abs_error_N":error})
    test=np.load(out/"data/alignment_test.npz",allow_pickle=False)
    metrics=pd.read_csv(out/"test_metrics_per_record.csv")
    assert len(metrics)==24
    for row in metrics.itertuples():
        i=test["ids"].tolist().index(row.sample_id)
        key="aligned" if row.evaluation_axis=="registered_shape" else "original"
        actual=experiment.curve_metrics(frozen[row.method],test[key][i],test["t"])[0]
        for metric in experiment.PRIMARY:
            np.testing.assert_allclose(actual[metric],getattr(row,metric),atol=1e-12,rtol=0)
    files=experiment.read(out/"qa/prior_archive_hashes.json")
    assert all(experiment.sha(Path(path))==digest for path,digest in files.items())
    experiment.save(out/"qa/final_numerical_verification.json",{
        "status":"PASS","verified_at":experiment.now(),"checks":checks,
        "test_record_metric_rows_recomputed":len(metrics),"prior_files_unchanged":len(files),
        "no_model_refit_or_reselection":True})
    shutil.copy2(Path(__file__),out/"reproduce"/Path(__file__).name)
    print(json.dumps(checks,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,required=True)
    run(parser.parse_args().output.resolve())
