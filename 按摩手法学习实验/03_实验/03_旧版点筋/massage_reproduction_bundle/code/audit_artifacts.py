"""Run the figure tools and archive exact audit outputs alongside source data."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys


def run(out, scripts, baseline):
    qa = out / "qa"
    here = Path(__file__).resolve().parent
    calls = [("source_preflight", [scripts / "validate_figure.py", here / "make_report.py"])]
    for name in ("waveform_comparison", "per_record_comparison", "training_alignment"):
        pdf = out / "figures" / f"{name}.pdf"
        calls.extend([(name + "_text", [scripts / "audit_pdf_text.py", pdf, "--min-pt", "5", "--json"]),
            (name + "_collision", [scripts / "audit_figure_collisions.py", pdf,
                "--json-out", qa / f"{name}.collision.json", "--overlay-pdf", qa / f"{name}.collision.pdf"])])
    statuses = []
    for name, command in calls:
        result = subprocess.run([sys.executable] + list(map(str, command)), capture_output=True, encoding="utf-8")
        (qa / f"{name}.txt").write_text(result.stdout + result.stderr, encoding="utf-8")
        statuses.append({"audit": name, "exit_code": result.returncode})
        print(name, result.returncode, result.stdout[-400:], flush=True)
    for name in ("REPRODUCE.md", "requirements.txt", "audit_artifacts.py"):
        shutil.copy2(here / name, out / "reproduce" / name)
    frozen_baseline = baseline / "models/frozen_models.json"
    fit = json.loads((out / "fit_manifest.json").read_text(encoding="utf-8"))
    assert hashlib.sha256(frozen_baseline.read_bytes()).hexdigest() == fit["inputs"]["baseline"]
    (out / "baseline_original/models").mkdir(parents=True, exist_ok=True)
    shutil.copy2(frozen_baseline, out / "baseline_original/models/frozen_models.json")
    shutil.copy2(baseline / "test_metrics.csv", out / "baseline_original/test_metrics.csv")
    (qa / "artifact_audit_status.json").write_text(json.dumps(statuses, indent=2), encoding="utf-8")
    if any(s["exit_code"] for s in statuses):
        raise SystemExit("At least one figure audit needs correction; inspect the saved reports")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--skill-scripts", type=Path, required=True)
    p.add_argument("--baseline", type=Path, required=True)
    args = p.parse_args()
    run(args.output.resolve(), args.skill_scripts.resolve(), args.baseline.resolve())
