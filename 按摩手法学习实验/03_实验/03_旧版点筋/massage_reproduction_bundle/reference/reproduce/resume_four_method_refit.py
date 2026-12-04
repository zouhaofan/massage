"""One preregistered numerical continuation of the selected final refit."""
import argparse
from pathlib import Path
import shutil
import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize

import run_four_method as run


def resume(out):
    started = time.monotonic()
    if (out/"fit_manifest.json").exists() or (out/"data/alignment_test.npz").exists():
        raise ValueError("Continuation must precede frozen output and test evaluation")
    marker = out/"qa/convergence_amendment.json"
    if marker.exists():
        raise ValueError("The single registered continuation was already attempted")
    inputs = run.read(out/"qa/inputs_before.json")
    for path, sha in inputs.items():
        assert run.digest(Path(path)) == sha
    selected = run.read(out/"selected_parameters.json")[run.NEW]
    assert selected["parameters"] == {"components": 6, "hidden": 4, "waveform_weight": 1., "ridge": .01}
    failed = run.read(out/"models/refit_bpnn_dmp.json")
    assert not failed["success"] and failed["iterations"] == 600
    assert "LIMIT" in failed["message"]
    shutil.copy2(out/"models/refit_bpnn_dmp.json", out/"qa/refit_bpnn_dmp_initial_limit.json")
    amendment = Path(__file__).with_name("FOUR_METHOD_CONVERGENCE_AMENDMENT.md")
    shutil.copy2(amendment, out/amendment.name)
    shutil.copy2(Path(__file__), out/"reproduce"/Path(__file__).name)
    run.save(marker, {"registered_at": run.stamp(), "test_not_opened": True,
        "original_failed_state_sha256": run.digest(out/"qa/refit_bpnn_dmp_initial_limit.json"),
        "amendment_sha256": run.digest(amendment), "max_additional_steps": 2000,
        "parameters_unchanged": True, "regularization_center_unchanged": True})
    data = np.load(out/"data/alignment_fit.npz", allow_pickle=False)
    t, pool = data["t"], data["pool_aligned"]
    initializer = run.read(out/"models/refit_initializer.json")
    objective, scales = run.new.make_objective(initializer, pool, t, 1., .01)
    warm = np.asarray(failed["parameters"])
    np.testing.assert_allclose(objective(warm)[0], failed["final_loss"], atol=1e-12)
    trace = []
    run.log("Continuing selected refit only; fixed extra budget=2000; test unopened")
    result = minimize(objective, warm, method="L-BFGS-B", jac=True,
        callback=lambda p: trace.append(objective(p)[0]),
        options={"maxiter": 2000, "ftol": 1e-10, "gtol": 1e-6, "maxls": 30})
    state = {**initializer, "parameters": result.x.tolist(),
        "initializer_parameters": initializer["parameters"],
        "waveform_weight": 1., "ridge": .01, **scales,
        "success": bool(result.success), "status": int(result.status), "message": str(result.message),
        "iterations": 600+int(result.nit), "continuation_iterations": int(result.nit),
        "evaluations": failed["evaluations"]+int(result.nfev),
        "initial_loss": failed["initial_loss"], "final_loss": float(result.fun),
        "trace": failed["trace"]+trace, "parameter_count": len(result.x),
        "free_output_correction": False, "numerical_continuation": True}
    run.save(out/"models/refit_bpnn_dmp.json", state)
    run.save(out/"qa/convergence_continuation_result.json", {
        "completed_at": run.stamp(), "success": bool(result.success), "message": str(result.message),
        "additional_iterations": int(result.nit), "final_loss": float(result.fun),
        "elapsed_s": time.monotonic()-started})
    if not result.success:
        raise RuntimeError("Registered continuation failed; do not evaluate fourth method")
    source_frozen = run.read(out/"models/source_frozen_predictions.json")
    predictions = run.reconstruct_reused(source_frozen)
    prediction, slope = run.new.reconstruct(state, t)
    predictions[run.NEW] = prediction
    source = Path(next(p for p in inputs if p.endswith("frozen_predictions.json"))).parent.parent
    run.save(out/"models/frozen_predictions.json", {"frozen_at": run.stamp(), "time": t.tolist(),
        "names": run.NAMES, "predictions": {g: np.asarray(predictions[g]).tolist() for g in run.NAMES},
        "new_state": state, "new_slope": slope.tolist(), "training_ids": data["pool_ids"].tolist(),
        "source_predictions_sha256": run.digest(source/"models/frozen_predictions.json"),
        "template_sha256": run.digest(source/"models/fixed_training_template.json")})
    for path, sha in inputs.items():
        assert run.digest(Path(path)) == sha
    tests = (out/"qa/unit_tests.txt").read_text(encoding="utf-8")
    assert "Ran 18 tests" in tests and "\nOK" in tests
    search = pd.read_csv(out/"validation_search.csv")
    run.save(out/"fit_manifest.json", {"status": "frozen_before_new_evaluation", "frozen_at": run.stamp(),
        "source": str(source), "source_inputs": inputs,
        "protocol_sha256": run.digest(out/"reproduce/FOUR_METHOD_PROTOCOL.md"),
        "convergence_amendment_sha256": run.digest(out/amendment.name),
        "original_final_refit_hit_limit": True, "continuation_iterations": int(result.nit),
        "frozen_predictions_sha256": run.digest(out/"models/frozen_predictions.json"),
        "unit_tests_passed": 18, "new_candidate_count": len(search),
        "eligible_candidates": int(search.eligible.sum()), "reused_references_reconstructed": True,
        "new_model_parameters": len(result.x), "new_model_free_output_correction": False,
        "new_model_refit_converged": True, "test_arrays_read_during_extension_fit": False,
        "hardware_used": False, "new_blinded_test": False, "test_targets_used_for_selection": False})
    run.log(f"FIT COMPLETE after {int(result.nit)} additional steps; final loss={result.fun:.9f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    resume(parser.parse_args().output.resolve())
