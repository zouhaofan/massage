# Delivery QA

- Scientific run: 26 unit tests passed before parameter search.
- Search: 1132 candidates, including one ineligible nonconverged baseline
  BPNN-DMP candidate. No failed candidate was substituted after testing.
- Selection: all four winners recomputed as validation-score minima; no test
  score enters the selection rule. See final_numerical_verification.json.
- Serialization: all four refitted curves replay from saved model parameters;
  maximum replay discrepancy is 3.6e-15 N.
- Test scores: all 24 method/record/evaluation-axis rows independently
  recomputed from frozen curves and match the report.
- Old comparison: recomputed with the same metric functions; old/new test
  arrays are exactly identical. Old metrics match their archived results.
- Preservation: 686 old saved artifacts retain their SHA-256 digests.
  Office temporary lock files are not saved experimental artifacts.
- Figure source preflight: 21 pass, zero warnings, zero failures.
- Figure PDF text: smallest text 7.5 pt; 23 text runs; no run below 5 pt.
- Figure collision audit: zero failures and zero warnings on final PDF.
- Single-panel layout: multi-panel edge alignment is not applicable.
- Visual inspection: all seven plotted series are present; axes, title and
  legend are readable; the three test records are not selectively omitted.
  Line styles supplement colour. Full curve domain is shown without extra
  smoothing. Individual target records are shown, not a confidence band.
- Figure exports: editable SVG/PDF, 300-dpi PNG preview, 600-dpi TIFF.
- Interpretation: the report explicitly retains the slightly worse FSR-KMP
  old/new result and states the repeated historical exposure of test3.

No robot command, device configuration, or existing GUI code was changed.
