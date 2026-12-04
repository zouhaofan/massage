# Fz learning redesign, 2026-09-09

Status: prospective protocol for a NEW DEVELOPMENTAL analysis. The existing
20 files have already been inspected in earlier work. Repartitioning them
does not create a blinded confirmatory test. No robot control is authorized
by this offline experiment.

## Question and acceptance rule

Can a training-only, smooth functional correction improve (1) LWR and
(2) GMR + BPNN-DMP on held-out force records? The three co-primary endpoints
are record-mean RMSE (N, lower), absolute compression-peak error (N, lower),
and Pearson curve correlation (higher). Each improved method must improve
all three relative to its own tuned baseline; equality is not improvement.
Both pairwise comparisons must pass. This is not a guarantee, and adverse
results must not be hidden. MAE and peak-time error are secondary diagnostics.
Report per-record and per-temporal-block results, not only aggregate means.

## Data and new preprocessing

Use the 20 genuine point-massage raw files listed in
exports/dianjin_real20_2026-09-05/manifest.csv, verifying original SHA256.
No synthetic samples, old model predictions, or old split/segment manifests
are inputs. Analysis signal is compression P = -raw Fz, in the reported N.
This is a sign convention, NOT a new sensor calibration. Do not subtract an
unverified idle offset, clip forces, rescale each record's amplitude, or
invent missing unloading. The observed idle readings and sign discrepancy
with earlier verbal descriptions are retained in the audit.

Uniformly resample each complete raw recording using its force timestamps;
apply a fourth-order, zero-phase Butterworth low-pass at 2 Hz. This is an
offline preprocessing choice, not a causal filter suitable for live control.
The available contact interval extends from the first to the last filtered
P > 2 N, padded by 0.15 s where available. Normalize only elapsed time to
[0,1], 201 points. This time coordinate is NOT measured stroke phase.

Before fitting any models, classify a record as complete only when there is
at least 0.15 s of recorded data before and after that threshold interval,
with median compression in each boundary window below 2 N. Primary analysis
uses complete records; report every excluded ID and reason. A separately
labelled sensitivity analysis uses ALL available intervals, including
right-censored records, without pretending they contain full actions. Its
normalized times describe available windows and are not interchangeable
with full-cycle times. Models are fit separately for the two cohorts.

The filename timestamps define contiguous acquisition-time blocks: a gap
greater than 300 s starts a new block. These are inferred time blocks, not
verified independent sessions or different people. User identified subject
07; doctor identity and true session metadata remain unknown.

## Evaluation and tuning

Use leave-one-acquisition-time-block-out outer evaluation (anticipated two
blocks, audited from filenames). Within each outer training block, use four
consecutive record-level validation folds, or fewer if necessary. Entire
raw-file groups stay together. All standardization, GMM fitting, BPNN fitting,
correction fitting and hyperparameter choices use outer-training data only.
Neither target-dependent test alignment nor choosing a similar training
record after viewing a test target is permitted.

Select baseline hyperparameters by the same inner-validation objective:
(mean RMSE / s + mean peak error / s + 1 - mean correlation) / 3,
where s is the median within-record standard deviation of the inner training
curves (lower bound 1 N). Report all three metrics, not just this score.
Fixed deterministic seeds and training-loss-selected restarts apply equally.
For each improvement, prefer candidates that strictly improve all three
pooled inner-validation metrics versus the tuned baseline. If none do,
select the minimum common objective and explicitly label the trade-off.
Freeze predictions and selected settings before outer evaluation. Do not
retune a completed version using its outer results while calling them a test.
Later revisions are exploratory and require a fresh external batch for a
confirmatory claim. With one known subject and two inferred blocks, no
population significance claims or sample-point-level p-values are allowed.

## Baselines and source fidelity

1. LWR: Gaussian-kernel local-linear regression of normalized time to P.
   Tune bandwidth {0.01,0.02,0.035,0.05,0.075,0.10,0.15,0.20}.
   Khoramshahi et al. used actual motion phase and FingerTPS forces from a
   registered therapist; this force-only, normalized-time adaptation does
   NOT reproduce their full arm/hand system or measured phase.
2. GMR + BPNN-DMP: joint GMM of [time,P], time-conditioned GMR, then a
   1-input/4-hidden/1-output tanh neural network fitted to the DMP forcing
   function. Tune GMM components {2,3,4,6}. Use the existing project EM/GMR
   implementation with explicit convergence diagnostics and 2000 iterations.
   BPNN uses analytic backpropagation Jacobians with scipy least_squares,
   3 deterministic restarts, chosen ONLY by training residual. Report solver
   status and encoding error. Dynamics: alpha=25, beta=6.25, canonical=4,
   normalized duration=1, initial velocity=0; exact linear-system integration
   under piecewise-linear forcing. These numerical details/activation are
   implementation choices where the paper does not fully specify them.
   Convergence-only amendment after run_v1: raise BPNN max_nfev from 800 to
   5000, with identical loss, architecture, seeds and tolerance. The v1 final
   fits hit 800; a reference-only diagnostic converged around 1350-1390
   evaluations with essentially unchanged encoding error. Recompute every
   baseline/inner selection before accepting comparisons. Preserve run_v1.
   Second solver amendment: the 5000-budget run still leaves two final fits
   unfinished, with cancelling weights up to 1.6 million. Training-reference-
   only diagnostics compare LM with Jacobian scaling, TRF, and ridge fits.
   LM converges on all four chosen diagnostic fits without changing the
   architecture or forcing-MSE target; its training forcing fit is similar
   or better than TRF. Use LM, x_scale=jac, max_nfev=30000, unchanged seeds
   and tolerances. Recompute all inner and outer models. Preserve both TRF
   runs and diagnostics; do not use ridge to weaken the baseline. Solver
   termination is not proof of a global nonlinear optimum.
   No displacement channels, subject feature matching, or body-similarity
   selection are available here. This is a force-channel adaptation.

## Hypothesis: smooth multi-objective functional correction (FLC)

Baseline LWR can smooth away peaks; fitting a BPNN to DMP forcing-function
error does not directly minimize force-curve error after integration. Test
a low-dimensional cubic-spline correction learned from training curves,
using curve RMSE, differentiable peak error, correlation error, and a ridge
penalty. Do not claim that this combination is novel before a prior-art audit.

For LWR: P_new(t) = P_LWR(t) + B(t) w.
For BPNN-DMP: add a spline term to its forcing function and propagate it
through the SAME DMP dynamics; P_new(t) = P_BPNN-DMP(t) + H B(t) w.
H is the linear forcing-to-output response, not an additional force controller.
Spline support ends at the learned interval. No change of hardware controller.

Fixed grid: spline counts {6,10}; peak-loss weights {0,0.5,1};
correlation-loss weights {0,0.5,1}; ridge {0.01,0.1}. Coefficients bounded
to +/-5 N after basis-response normalization. Zero correction is a candidate.
Candidate optimization receives training curves only; validation chooses
settings. Save failures and all candidate scores. An RMSE-only correction
(peak and correlation weights zero) is an explicit ablation. Time-aligned
mean is a sanity reference, not a replacement for the two requested baselines.

## Deliverables and continued work

Save audit, raw hashes, cohorts, splits, source snapshots, every inner search,
model/optimizer states, frozen predictions, independently recomputed metrics,
paired changes, software versions, numerical tests, and a concise Chinese
report/table. Plot actual numbers, including failures and non-improvements.
No fabricated, amplified or relabelled recordings. If the primary gate fails,
diagnose bias/variance, waveform identifiability and BPNN encoding before
designing a labelled subsequent DEVELOPMENTAL experiment. Never declare the
goal achieved just because training or validation metrics improved.

## Sources

- Khoramshahi et al., ICRA 2020, section II-A and eq. (1):
  https://khoramshahi.github.io/_files/2020-ICRA-ArmHand.pdf
- Zhai and Lu, 2023, sections 1.2, 1.3, 2.2:
  https://www.sciopen.com/article/10.12141/j.issn.1000-565X.230027
  Learns normal-force trajectories; therapist provenance is not sufficiently
  described. Staircase force design alone does not disprove real teaching.
- Dragan et al., Movement Primitives via Optimization, ICRA 2015:
  https://personalrobotics.cs.washington.edu/publications/dragan2015dmp.pdf
  Optimization/representation reference, not a massage-force baseline.
- Saveriano et al., Dynamic movement primitives in robotics: A tutorial
  survey, IJRR 2023: https://doi.org/10.1177/02783649231201196

## Figure contract

Python/matplotlib, following the existing Python data workflow. Question:
do corrections improve BOTH named baselines on all three endpoints? Use
paired record-level differences and an unselected all-record curve grid;
separate primary complete-cycle and all-record sensitivity views. Include
cohort sizes and developmental limitations. PDF/PNG and underlying CSV;
no generated illustrative data and no medical efficacy claim.
