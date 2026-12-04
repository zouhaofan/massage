"""Offline retuning with a frozen validation rule and separate test opening."""
from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import argparse
from datetime import datetime, timezone
import hashlib
import io
import itertools
import json
from pathlib import Path
import platform
import shutil
import unittest

import numpy as np
import pandas as pd
import scipy
from scipy.optimize import minimize

import run_experiment as previous
import four_method_models as dmp
import two_module_fsr as two
from recompute_unified_metrics import curve_metrics, MetricTest

HERE = Path(__file__).resolve().parent
METHODS = ("gmr_bpnn_dmp", "gmr_kmp", "fsr_dmp_two_module", "fsr_kmp_two_module")
COMPONENTS = (2, 3, 4, 6)
LENGTHS = (.005, .01, .015, .02, .04, .08, .12, .20)
LAMBDAS = (.0001, .001, .01, .1, 1.)
DERIVATIVE_WEIGHTS = (.25, 1., 4.)
RIDGES = (.001, .01)
PRIMARY = ("rmse_N", "central_r", "f1")
models, wave, legacy = previous.models, previous.wave, previous.old


def now():
    return datetime.now(timezone.utc).isoformat()


def clean(obj):
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, np.ndarray)):
        return [clean(v) for v in obj]
    if isinstance(obj, np.generic):
        return clean(obj.item())
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


def save(path, value):
    path.write_text(json.dumps(clean(value), indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def log(out, message):
    line = f"[{now()}] {message}"
    print(line, flush=True)
    with (out / "run.log").open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")


def selection_metrics(prediction, validation, t, scale):
    per_record = [curve_metrics(prediction, target, t)[0] for target in validation]
    if not np.isfinite([[row[m] for m in PRIMARY] for row in per_record]).all():
        raise ValueError("Undefined primary validation metric")
    mean = {m: float(np.mean([r[m] for r in per_record])) for m in PRIMARY}
    mean["rmse_term"] = mean["rmse_N"] / scale
    mean["correlation_term"] = (1 - mean["central_r"]) / 2
    mean["f1_term"] = 1 - mean["f1"]
    mean["objective"] = sum(mean[m] for m in ("rmse_term", "correlation_term", "f1_term")) / 3
    return mean, per_record


def ranking(row):
    return (row["objective"], row["rmse_N"], -row["central_r"], -row["f1"], row["candidate"])


class KernelOutputFitter:
    """Cache time-only bases; retain the old zero-waveform-weight objective."""
    def __init__(self, curves, t):
        self.curves, self.t = curves, t
        self.slopes = np.gradient(curves, t, axis=1, edge_order=2)
        self.force_scale = max(float(np.median(curves.std(axis=1))), 1.)
        self.slope_scale = max(float(np.sqrt(np.mean(self.slopes**2))), 1.)
        self.bases = {}

    def objective(self, base, base_slope, length, ridge):
        if length not in self.bases:
            self.bases[length] = wave.kernel_basis(self.t, length)
        basis, dbasis = self.bases[length]
        n, fs2, ss2 = len(self.t), self.force_scale**2, self.slope_scale**2

        def objective(w):
            error = base + basis @ w - self.curves
            slope_error = base_slope + dbasis @ w - self.slopes
            loss = np.mean(error**2)/fs2 + .25*np.mean(slope_error**2)/ss2 + ridge*np.sum(w**2)/fs2
            gradient = basis.T @ (2*error.mean(axis=0)/n/fs2)
            gradient += dbasis.T @ (.5*slope_error.mean(axis=0)/n/ss2) + 2*ridge*w/fs2
            return float(loss), gradient
        return objective, basis, dbasis

    def fit(self, base, base_slope, length, ridge):
        objective, basis, dbasis = self.objective(base, base_slope, length, ridge)
        initial = np.zeros(basis.shape[1])
        fit = minimize(objective, initial, method="L-BFGS-B", jac=True,
                       options={"maxiter": 600, "ftol": 1e-10, "gtol": 1e-6, "maxls": 30})
        state = {"waveform_weight": 0., "waveform_terms_computed": False,
                 "length_scale": length, "ridge": ridge, "weights": fit.x,
                 "basis": basis, "derivative_basis": dbasis, "basis_rank": len(initial),
                 "base": base, "base_slope": base_slope, "force_scale_N": self.force_scale,
                 "slope_scale": self.slope_scale, "success": bool(fit.success),
                 "message": str(fit.message), "iterations": fit.nit, "evaluations": fit.nfev,
                 "initial_loss": objective(initial)[0], "final_loss": fit.fun,
                 "gradient_norm": np.linalg.norm(fit.jac)}
        return base + basis @ fit.x, base_slope + dbasis @ fit.x, state


def fit_dmp_output(initializer, curves, t, ridge):
    objective, scales = two.make_objective(initializer, curves, t, ridge)
    initial = np.asarray(initializer["parameters"])
    fit = minimize(objective, initial, method="L-BFGS-B", jac=True,
                   options={"maxiter": 2000, "ftol": 1e-10, "gtol": 1e-6, "maxls": 30})
    state = {**initializer, "parameters": fit.x, "initializer_parameters": initial,
             "ridge": ridge, "waveform_weight": 0., "waveform_terms_computed": False,
             "success": bool(fit.success), "message": str(fit.message),
             "iterations": fit.nit, "evaluations": fit.nfev, "maxiter": 2000,
             "initial_loss": objective(initial)[0], "final_loss": fit.fun, **scales}
    p, slope = dmp.reconstruct(state, t)
    return p, slope, state


class RetuneTests(unittest.TestCase):
    def test_rule_uses_mean_record_metrics(self):
        t = np.linspace(0, 1, 201)
        p = 20 + 3*np.sin(6*np.pi*t)
        targets = np.array([p+1, p-2, p+.5])
        scores, _ = selection_metrics(p, targets, t, 2.)
        self.assertAlmostEqual(scores["objective"], (1+2+.5)/3/2/3)
        self.assertAlmostEqual(scores["f1"], 1.)

    def test_invalid_metric_not_zero_filled(self):
        t = np.linspace(0, 1, 201)
        with self.assertRaises(ValueError):
            selection_metrics(np.ones(201), np.ones((3, 201)), t, 1.)

    def test_kernel_matches_old_zero_weight_solver(self):
        t = np.linspace(0, 1, 31)
        base = 5 + 2*np.sin(2*np.pi*t)
        slope = 4*np.pi*np.cos(2*np.pi*t)
        curves = np.array([base+.3, base-.1])
        new = KernelOutputFitter(curves, t).fit(base, slope, .04, .01)
        old = wave.optimize_waveform(base, slope, curves, t, .04, 0., .01)
        np.testing.assert_allclose(new[0], old[0], atol=1e-10)
        np.testing.assert_allclose(new[2]["final_loss"], old[2]["final_loss"], atol=1e-12)

    def test_kernel_gradient_and_removed_terms(self):
        from scipy.optimize import check_grad
        from unittest.mock import patch
        t = np.linspace(0, 1, 31)
        curves = np.array([10+np.sin(6*np.pi*t), 11+np.sin(6*np.pi*t)])
        with patch.object(wave, "soft_dp", side_effect=AssertionError("removed module")):
            fitter = KernelOutputFitter(curves, t)
            f, b, _ = fitter.objective(curves[0], np.zeros(31), .04, .01)
            w = np.linspace(-.05, .05, b.shape[1])
            self.assertLess(check_grad(lambda x: f(x)[0], lambda x: f(x)[1], w), 1e-5)


def search(core, data, out, scale):
    t, train, validation = data["t"], data["train_aligned"], data["validation_aligned"]
    rows, record_rows, best, counters, predictions = [], [], {}, {}, {}
    fitter = KernelOutputFitter(train, t)
    response, homogeneous = models.dmp_operators(t)

    def add(method, params, prediction=None, state=None, eligible=True, reason=""):
        number = counters.get(method, 0)
        counters[method] = number + 1
        row = {"method": method, "candidate": number, "parameters_json": json.dumps(params, sort_keys=True),
               "eligible": bool(eligible), "reason": reason}
        if prediction is not None:
            predictions[f"{method}__{number}"] = prediction
            try:
                scores, detailed = selection_metrics(prediction, validation, t, scale)
                row.update(scores)
                record_rows.extend({"method": method, "candidate": number, "sample_id": sid, **m}
                                   for sid, m in zip(data["validation_ids"], detailed))
            except ValueError as exc:
                row.update(eligible=False, reason=str(exc))
        else:
            row["eligible"] = False
        rows.append(row)
        if row["eligible"] and (method not in best or ranking(row) < ranking(best[method]["row"])):
            best[method] = {"row": row, "parameters": params, "prediction": prediction, "state": state}

    def checkpoint():
        pd.DataFrame(rows).to_csv(out/"validation_search.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame(record_rows).to_csv(out/"validation_per_record.csv", index=False, encoding="utf-8-sig")
        np.savez_compressed(out/"data/validation_candidate_predictions.npz", t=t, **predictions)

    for k in COMPONENTS:
        log(out, f"Scalar GMM/GMR k={k}: fitting train9, then baseline candidates")
        reference, gmm, trace = previous.fit_reference(core, train, t, k, 2000)
        save(out/"models"/f"train_scalar_k{k}.json", gmm)
        pd.DataFrame(trace).to_csv(out/"traces"/f"train_scalar_k{k}.csv", index=False)
        try:
            p, bp = models.fit_bpnn_dmp(reference, t, response, homogeneous, seed=legacy.SEED, hidden=4)
            add(METHODS[0], {"components": k, "hidden": 4}, p, {"gmm": gmm, "bpnn_dmp": bp},
                gmm["converged"] and bp["chosen_success"], "" if gmm["converged"] and bp["chosen_success"] else "nonconverged")
        except Exception as exc:
            add(METHODS[0], {"components": k, "hidden": 4}, reason=repr(exc))
        for length, lam in itertools.product(LENGTHS, LAMBDAS):
            params = {"components": k, "length_scale": length, "lambda": lam}
            try:
                p, km = legacy.fit_kmp(t, reference, np.asarray(gmm["gmr_variance"]), t, length, lam)
                add(METHODS[1], params, p, {"gmm": gmm, "kmp": km}, gmm["converged"],
                    "" if gmm["converged"] else "nonconverged GMM")
            except Exception as exc:
                add(METHODS[1], params, reason=repr(exc))
        checkpoint()

    for k in COMPONENTS:
        log(out, f"Joint force/slope GMM/GMR k={k}: fitting complete FSR pipelines")
        mean, covariance, q, joint, trace = previous.joint_reference(core, train, t, k)
        save(out/"models"/f"train_joint_k{k}.json", joint)
        pd.DataFrame(trace).to_csv(out/"traces"/f"train_joint_k{k}.csv", index=False)
        try:
            initializer = dmp.initialize(mean[:, 0], mean[:, 1]/q, t)
            save(out/"models"/f"train_initializer_k{k}.json", initializer)
            for ridge in RIDGES:
                params = {"components": k, "hidden": 4, "ridge": ridge}
                p, slope, state = fit_dmp_output(initializer, train, t, ridge)
                add(METHODS[2], params, p, {"gmm": joint, "bpnn_dmp": state},
                    joint["converged"] and state["success"],
                    "" if joint["converged"] and state["success"] else "nonconverged")
        except Exception as exc:
            for ridge in RIDGES:
                params = {"components": k, "hidden": 4, "ridge": ridge}
                if not any(r["method"] == METHODS[2] and r["parameters_json"] == json.dumps(params, sort_keys=True) for r in rows):
                    add(METHODS[2], params, reason=repr(exc))
        for length in LENGTHS:
            for lam, weight in itertools.product(LAMBDAS, DERIVATIVE_WEIGHTS):
                params = {"components": k, "length_scale": length, "lambda": lam, "derivative_weight": weight}
                try:
                    base, base_slope, km = wave.fit_derivative_kmp(t, mean, covariance, q, length, lam, weight)
                    for ridge in RIDGES:
                        p, slope, correction = fitter.fit(base, base_slope, length, ridge)
                        add(METHODS[3], {**params, "ridge": ridge}, p,
                            {"gmm": joint, "kmp": km, "output_fit": correction},
                            joint["converged"] and correction["success"],
                            "" if joint["converged"] and correction["success"] else "nonconverged")
                except Exception as exc:
                    for ridge in RIDGES:
                        full = {**params, "ridge": ridge}
                        if not any(r["method"] == METHODS[3] and r["parameters_json"] == json.dumps(full, sort_keys=True) for r in rows):
                            add(METHODS[3], full, reason=repr(exc))
            checkpoint()
            log(out, f"k={k}, length={length}: saved {counters[METHODS[3]]}/960 FSR-KMP candidates")
    expected = dict(zip(METHODS, (4, 160, 8, 960)))
    assert counters == expected, (counters, expected)
    assert set(best) == set(METHODS), "At least one method has no eligible candidate"
    for method, item in best.items():
        save(out/"models"/f"selected_train_{method}.json", item)
    frozen = {m: {"parameters": best[m]["parameters"], "validation": best[m]["row"]} for m in METHODS}
    save(out/"selected_parameters.json", frozen)
    return frozen


def refit(core, data, chosen, out):
    t, curves = data["t"], data["pool_aligned"]
    scalar_cache, joint_cache, predictions, states = {}, {}, {}, {}
    response, homogeneous = models.dmp_operators(t)
    fitter = KernelOutputFitter(curves, t)
    for method in METHODS:
        params = chosen[method]["parameters"]
        k = params["components"]
        log(out, f"Refitting frozen {method} on pool12: {params}")
        if method in METHODS[:2]:
            if k not in scalar_cache:
                scalar_cache[k] = previous.fit_reference(core, curves, t, k, 2000)
                pd.DataFrame(scalar_cache[k][2]).to_csv(out/"traces"/f"refit_scalar_k{k}.csv", index=False)
            mean, gmm, _ = scalar_cache[k]
            assert gmm["converged"], "Refit GMM failed; do not select fallback from test"
            if method == METHODS[0]:
                p, bp = models.fit_bpnn_dmp(mean, t, response, homogeneous, seed=legacy.SEED, hidden=4)
                assert bp["chosen_success"], "Refit BPNN did not converge"
                state = {"gmm": gmm, "bpnn_dmp": bp}
            else:
                p, km = legacy.fit_kmp(t, mean, np.asarray(gmm["gmr_variance"]), t, params["length_scale"], params["lambda"])
                state = {"gmm": gmm, "kmp": km}
        else:
            if k not in joint_cache:
                joint_cache[k] = previous.joint_reference(core, curves, t, k)
                pd.DataFrame(joint_cache[k][4]).to_csv(out/"traces"/f"refit_joint_k{k}.csv", index=False)
            mean, covariance, q, gmm, _ = joint_cache[k]
            assert gmm["converged"], "Refit joint GMM did not converge"
            if method == METHODS[2]:
                initializer = dmp.initialize(mean[:, 0], mean[:, 1]/q, t)
                p, slope, bp = fit_dmp_output(initializer, curves, t, params["ridge"])
                assert bp["success"], "Refit final DMP optimizer did not converge"
                state = {"gmm": gmm, "bpnn_dmp": bp}
            else:
                base, base_slope, km = wave.fit_derivative_kmp(t, mean, covariance, q, params["length_scale"], params["lambda"], params["derivative_weight"])
                p, slope, correction = fitter.fit(base, base_slope, params["length_scale"], params["ridge"])
                assert correction["success"], "Refit final KMP optimizer did not converge"
                state = {"gmm": gmm, "kmp": km, "output_fit": correction}
        assert np.isfinite(p).all()
        predictions[method], states[method] = p, state
        save(out/"models"/f"refit_{method}.json", {"parameters": params, "state": state, "prediction": p})
    np.savez_compressed(out/"models/frozen_predictions.npz", t=t, **predictions)
    save(out/"fit_manifest.json", {"frozen_at": now(), "test_loaded": False,
        "refit_ids": data["pool_ids"], "template_refit": False,
        "selected_parameters_sha256": sha(out/"selected_parameters.json"),
        "prediction_sha256": sha(out/"models/frozen_predictions.npz"),
        "protocol_sha256": sha(out/"PROTOCOL.md")})


def fit(args):
    out, source = args.output.resolve(), args.source.resolve()
    if out.exists():
        existing = {str(p.relative_to(out)).replace("\\", "/") for p in out.rglob("*") if p.is_file()}
        allowed = {"PROTOCOL.md", "qa/unchanged_metric_definitions.json"}
        if not args.resume_preflight or not existing.issubset(allowed):
            raise FileExistsError("Refusing to overwrite an existing experiment")
    for folder in ("data", "models", "traces", "qa", "reproduce"):
        (out/folder).mkdir(parents=True, exist_ok=args.resume_preflight)
    shutil.copy2(HERE/"UNIFIED_RETUNE_V1_PROTOCOL.md", out/"PROTOCOL.md")
    shutil.copy2(HERE/"unified_metric_protocol.json", out/"qa/unchanged_metric_definitions.json")
    roots = [p for p in source.parent.iterdir() if p.is_dir() and p.name.startswith("point15_") and p != out]
    # Office owner files are live locks, not saved experimental artifacts.
    hashes = {str(p): sha(p) for root in roots for p in root.rglob("*")
              if p.is_file() and not p.name.startswith("~$")}
    save(out/"qa/prior_archive_hashes.json", hashes)
    source_files = {p for p in HERE.glob("*.py")}
    source_files.update({HERE.parent/"check_fz_gmm_convergence.py", HERE.parent/"run_fz_benchmark.py",
                         HERE.parent/"run_fz_wave_peak_benchmark.py"})
    source_files.update((HERE.parent/"force_redesign").glob("*.py"))
    for path in sorted(source_files):
        if path.name in ("models.py", "run_reference_force_benchmark.py") or path.parent != HERE.parent/"force_redesign":
            shutil.copy2(path, out/"reproduce"/path.name)
    core_path = source/"reproduce/train_formal_imitation.py"
    shutil.copy2(core_path, out/"reproduce/train_formal_imitation.py")
    shutil.copy2(source/"data/alignment_fit.npz", out/"data/alignment_fit.npz")
    shutil.copy2(source/"models/fixed_training_template.json", out/"models/fixed_training_template.json")
    with np.load(out/"data/alignment_fit.npz", allow_pickle=False) as file:
        data = {k: file[k].copy() for k in file.files}
    assert data["train_ids"].tolist() == ["D02", "D03", "D05", "D07", "D08", "D14", "D16", "D17", "D18"]
    assert data["validation_ids"].tolist() == ["D10", "D12", "D13"]
    assert set(data["pool_ids"]) == set(data["train_ids"]) | set(data["validation_ids"])
    np.testing.assert_allclose(data["t"], np.linspace(0, 1, 201), atol=0, rtol=0)
    for split in ("train", "validation"):
        for sid, y in zip(data[f"{split}_ids"], data[f"{split}_aligned"]):
            np.testing.assert_array_equal(y, data["pool_aligned"][np.flatnonzero(data["pool_ids"] == sid)[0]])
    scale = max(float(np.median(data["train_original"].std(axis=1))), 1.)
    save(out/"selection_protocol.json", {"created_at": now(), "experiment_id": "FSR-RETUNE-20260911-V1",
        "formula": "(mean_RMSE/S+(1-mean_central_r)/2+(1-mean_F1))/3",
        "S_N": scale, "scale_fit_ids": data["train_ids"], "primary_metrics": PRIMARY,
        "components": COMPONENTS, "length_scales": LENGTHS, "lambdas": LAMBDAS,
        "derivative_weights": DERIVATIVE_WEIGHTS, "output_ridges": RIDGES,
        "seed": legacy.SEED, "test_has_been_historically_inspected": True,
        "python": sys.version, "numpy": np.__version__, "scipy": scipy.__version__, "platform": platform.platform()})
    from test_four_method import FourMethodTest
    from test_extrema_metrics import ExtremaMetricTest
    suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromTestCase(case)
        for case in (RetuneTests, two.TwoModuleTests, MetricTest, FourMethodTest, ExtremaMetricTest))
    stream = io.StringIO()
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    (out/"qa/unit_tests.txt").write_text(stream.getvalue(), encoding="utf-8")
    if not result.wasSuccessful():
        raise RuntimeError(stream.getvalue())
    log(out, f"Protocol frozen; {result.testsRun} unit tests passed; S={scale:.9f} N")
    core = legacy.load_core(out/"reproduce/train_formal_imitation.py")
    chosen = search(core, data, out, scale)
    log(out, "Validation selection frozen; no test arrays opened for selection")
    refit(core, data, chosen, out)
    log(out, "All four refits frozen; ready for separate test evaluation")


def evaluate(args):
    out, source = args.output.resolve(), args.source.resolve()
    if (out/"evaluation_manifest.json").exists():
        raise FileExistsError("Refusing to overwrite a completed evaluation")
    manifest = read(out/"fit_manifest.json")
    assert sha(out/"models/frozen_predictions.npz") == manifest["prediction_sha256"]
    assert sha(out/"selected_parameters.json") == manifest["selected_parameters_sha256"]
    assert sha(out/"PROTOCOL.md") == manifest["protocol_sha256"]
    log(out, "Opening archived test curves AFTER parameters and pool12 predictions were frozen")
    shutil.copy2(source/"data/alignment_test.npz", out/"data/alignment_test.npz")
    with np.load(out/"data/alignment_test.npz", allow_pickle=False) as file:
        test = {k: file[k].copy() for k in file.files}
    assert test["ids"].tolist() == ["D04", "D11", "D20"]
    with np.load(out/"models/frozen_predictions.npz", allow_pickle=False) as file:
        predictions = {m: file[m].copy() for m in METHODS}
        np.testing.assert_array_equal(file["t"], test["t"])
    rows = []
    for axis, key in (("registered_shape", "aligned"), ("raw_time", "original")):
        for method, p in predictions.items():
            for sid, y in zip(test["ids"], test[key]):
                metrics, *_ = curve_metrics(p, y, test["t"])
                rows.append({"evaluation_axis": axis, "method": method, "sample_id": sid, **metrics})
    frame = pd.DataFrame(rows)
    frame.to_csv(out/"test_metrics_per_record.csv", index=False, encoding="utf-8-sig")
    summary = []
    for (axis, method), group in frame.groupby(["evaluation_axis", "method"], sort=False):
        row = {"evaluation_axis": axis, "method": method, "n": len(group)}
        for name in PRIMARY:
            assert group[name].notna().all(), "Report undefined metric explicitly, do not zero-fill"
            row.update({f"{name}_mean": group[name].mean(), f"{name}_sd": group[name].std(ddof=1)})
        summary.append(row)
    pd.DataFrame(summary).to_csv(out/"summary_metrics.csv", index=False, encoding="utf-8-sig")
    hashes = read(out/"qa/prior_archive_hashes.json")
    changed = [path for path, digest in hashes.items() if not Path(path).exists() or sha(Path(path)) != digest]
    save(out/"qa/prior_archive_verification.json", {"checked_at": now(), "files_checked": len(hashes), "changed": changed})
    assert not changed, "Prior archive changed"
    save(out/"evaluation_manifest.json", {"evaluated_at": now(), "fit_frozen_at": manifest["frozen_at"],
        "test_ids": test["ids"], "test_data_sha256": sha(out/"data/alignment_test.npz"),
        "prior_files_unchanged": len(hashes), "new_blind_test": False, "hardware": False})
    log(out, f"Evaluation complete; {len(hashes)} prior files unchanged")
    print(pd.DataFrame(summary).to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("fit", "evaluate"))
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume-preflight", action="store_true")
    args = parser.parse_args()
    (fit if args.stage == "fit" else evaluate)(args)
