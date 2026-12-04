# Unified Three-Metric Retuning V1

Experiment ID: FSR-RETUNE-20260911-V1. This is an offline developmental
re-evaluation, not a new blind test or a robot deployment experiment.

## Frozen data

- Reuse the existing 15 recorded point-massage curves. No augmentation.
- Preserve 2 Hz filtering, 201 normalized-time samples, and the D17 template
  selected from the original nine training records. Reuse archived mappings.
- Train: D02 D03 D05 D07 D08 D14 D16 D17 D18.
- Validation: D10 D12 D13. Test: D04 D11 D20.
- Search on train9 / validation3; freeze all choices; refit on train+validation12
  as in the original protocol; then open the archived test curves.
- Never refit the alignment template on validation12 or test records.

## Selection rule (fixed before this search)

J = [mean_RMSE / S + (1 - mean_central_r) / 2 + (1 - mean_F1)] / 3.

S = max(median of the nine original-time training curves' standard deviations,
1 N). It is computed only from training data and remains fixed during selection.
Each validation record receives equal weight. Undefined primary metrics or
nonconverged fits make a candidate ineligible. Failed candidates remain logged.
Tie order: J, RMSE, descending r, descending F1, candidate index.

This is a preselected equal-weight trade-off after scaling, not a unique correct
score. RMSE/S is not bounded by one. J selects validation hyperparameters only;
test results display all three metrics separately, not a claimed pass threshold.

Metrics reuse recompute_unified_metrics.py and extrema_metrics.py unchanged:
whole-curve RMSE; Pearson r on normalized time [0.25, 0.85], demeaning only;
peak/valley F1 with prominence >=1 N, same-type separation >=8% duration,
same-type one-to-one matching within 5 percentage points, excluding endpoints.
F1 is averaged per record, not pooled across events.

## Methods and fixed grids

No LWR and no third waveform/time-loss module.

- GMR+BPNN-DMP: scalar GMM/GMR reference, BPNN forcing fit, DMP output.
- GMR+KMP: scalar GMM/GMR reference followed by KMP.
- FSR-DMP (two modules): joint force/slope GMM/GMR, BPNN-DMP initialization,
  direct fitting of final DMP output to training force and slope.
- FSR-KMP (two modules): joint force/slope GMM/GMR, derivative-kernel KMP,
  direct fitting of final output using a kernel-basis correction.

GMM components: 2, 3, 4, 6 (all methods); EM maximum 2000.
Kernel length scales: 0.005, 0.01, 0.015, 0.02, 0.04, 0.08, 0.12, 0.20.
Kernel regularization: 0.0001, 0.001, 0.01, 0.1, 1.
Derivative observation weights: 0.25, 1, 4 (FSR-KMP).
Output-fit regularization: 0.001, 0.01 (both FSR methods).
BPNN hidden units: 4; three deterministic initializations; seed 20260909.
DMP constants: alpha=25, beta=6.25, canonical_alpha=4, initial velocity=0.
Output force/slope loss coefficients remain 1 and 0.25. No new waveform loss.
KMP correction basis: eigenvalues >1e-8, at most 80 components, unchanged.
Output solvers: KMP L-BFGS-B maxiter600; DMP L-BFGS-B maxiter2000.

Search the complete FSR pipeline, not only the best intermediate joint model.
Expected complete-pipeline counts: 4, 160, 8, 960, respectively. The same rule
does not imply identical candidate counts or compute budgets. Kernel matrices
and bases may be cached; no fitting or validation objective is approximated.

## Boundaries and preservation

- Registered-shape evaluation uses the full test force record in its previously
  frozen registration. This is offline shape reconstruction, not online future
  waveform prediction. Also retain unregistered normalized-time results.
- Test3 has been inspected repeatedly in prior work. This rerun cannot erase
  that historical exposure; do not call it independent external validation.
- This rerun changes the selection score, expands the kernel grid, and searches
  complete FSR pipelines. Any old/new gain cannot be attributed to just one of
  those changes without a separate controlled study.
- Never overwrite prior archives. Snapshot hashes before/after. Store source,
  candidate scores, convergence logs, fitted states, frozen parameters, final
  predictions, per-record metrics, and descriptive means/sample SDs.
- Do not alter the grid or choose alternatives after seeing test performance.
