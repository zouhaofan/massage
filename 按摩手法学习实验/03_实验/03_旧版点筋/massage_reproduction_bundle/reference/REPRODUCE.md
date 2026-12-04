# Reproduce Unified Retuning V1

This archive is immutable experimental output. Use a NEW output directory for
another fit. Do not replace the recorded selected parameters or test metrics.

## Runtime

Python 3.12 with numpy 2.3.5, scipy 1.16.1, pandas 3.0.1, matplotlib 3.10.6,
numba 0.67.0 and llvmlite 0.49.0. Exact runtime information is also recorded in
selection_protocol.json. Figure QA additionally uses PyMuPDF.

The project's existing optional dependencies live in tmp/waveform-deps and
tmp/force-benchmark-deps. Some files were unavailable to the sandbox account,
so the authorized local process was run outside that sandbox without changing
file ACLs or installing new dependencies. Office temporary owner files (~$...)
were excluded from old-archive checksums; all 686 saved artifacts were checked.

## Commands (PowerShell, repository root)

```powershell
$env:PYTHONPATH = "$PWD\tmp\waveform-deps;$PWD\tmp\force-benchmark-deps"
$env:NUMBA_CACHE_DIR = "$PWD\tmp\retune-v1-numba-cache"
$python = 'C:\Users\mxy\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe'
$source = "$PWD\exports\point15_fixed_template_shape_2026-09-09"
$out = "$PWD\exports\point15_unified_retune_v1_reproduction"
$script = "$PWD\exports\point15_unified_retune_v1_2026-09-11\reproduce\run_unified_retune_v1.py"
& $python $script fit --source $source --output $out
& $python $script evaluate --source $source --output $out
```

For relocation, replace the interpreter and source archive paths with local
equivalents. Keep all files in reproduce/ together. Archived data/alignment_fit.npz
contains only train/validation/pool arrays. Archived data/alignment_test.npz is
opened only by the evaluation command, after fit_manifest.json exists.

The fit command runs 26 unit tests, scans the complete frozen grids, saves every
candidate's validation scores and predictions, freezes hyperparameters, and
refits on pool12. A converged candidate is required for selection. A failed
refit aborts evaluation instead of silently selecting another model.

The FSR-KMP output fitter caches kernel bases but uses the same objective,
gradient, initialization, and L-BFGS-B options as the previous zero-waveform-loss
implementation. Its numerical equivalence and gradients are unit tested.

## Read-only numerical verification

```powershell
& $python "$PWD\research\massage_action_learning\waveform_experiment\verify_unified_retune_v1.py" --output "$PWD\exports\point15_unified_retune_v1_2026-09-11"
```

This replays the frozen models and recomputes scores; it does not run another
parameter search. The main experiment did not use the test scores to select
parameters or change the grid. Historical exposure of test3 is explicitly
acknowledged in the protocol, so this is not a new blind test.
