"""Display all nine training and three validation curves, without model fitting."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


CONTRACT = """# Non-test curve display contract

Question: what do all non-test force records look like before local registration?
Evidence: overlay for between-record variation; small multiples for inspecting
each actual record without occlusion. No inference of learning quality is made.
Archetype: quantitative grid, one trace per observation, shared axes.
Backend: saved Python preference, matplotlib. No model fitting or new filtering.
Subset: all 9 training and all 3 validation records. Exactly the 3 designated test
records are excluded at the user's request. No favorable-record selection.
Input: existing compression-positive, 2 Hz filtered, 201-point normalized-time
curves. Local DTW registration is NOT applied in these figures.
Replicate unit: an individual recording, not an independent subject. There is no
summary statistic, confidence band, synthetic curve or predicted curve.
Export: readable Chinese screen/report figures, 254/279.4 mm wide, 9-16 pt type,
300 dpi PNG and editable SVG/PDF. Journal TIFF and 600 dpi defaults are not
required for this user-requested screen inspection.
QA: exact source-array equality, split IDs and counts, unchanged source hash,
rendered multi-panel alignment, PDF glyph and collision checks, visual review.
"""


def run(source, output, scripts):
    sys.path.insert(0, str(scripts))
    from audit_panel_alignment import require_matplotlib_panel_alignment
    output.mkdir(parents=True, exist_ok=True)
    qa = output / "qa"
    qa.mkdir(exist_ok=True)
    (output / "FIGURE_CONTRACT.md").write_text(CONTRACT, encoding="utf-8")
    before_hash = hashlib.sha256((source / "curves.npz").read_bytes()).hexdigest()
    arrays = np.load(source / "curves.npz", allow_pickle=False)
    t, ids, splits = arrays["t"], arrays["sample_ids"].astype(str), arrays["split"].astype(str)
    order = np.r_[np.flatnonzero(splits == "train"), np.flatnonzero(splits == "validation")]
    test_ids = ids[splits == "test"]
    assert len(order) == 12 and len(np.unique(order)) == 12
    assert sum(splits[order] == "train") == 9 and sum(splits[order] == "validation") == 3
    assert not set(ids[order]) & set(test_ids)
    assert set(test_ids) == {"D04", "D11", "D20"}
    curves = arrays["curves"][order].copy()
    assert curves.shape == (12, 201) and np.isfinite(curves).all()
    assert np.all(np.diff(t) > 0)
    x = t * 100
    ymin = min(-5.0, float(np.floor(curves.min() / 5) * 5))
    ymax = max(35.0, float(np.ceil((curves.max() + 1) / 5) * 5))
    wide = pd.DataFrame(curves.T, columns=ids[order])
    wide.insert(0, "normalized_time_pct", x)
    wide.to_csv(output / "source_curves.csv", index=False, encoding="utf-8-sig")
    manifest = pd.read_csv(source / "manifest.csv").set_index("sample_id")
    manifest.loc[ids[order]].to_csv(output / "non_test_manifest.csv", encoding="utf-8-sig")
    np.testing.assert_allclose(pd.read_csv(output / "source_curves.csv").iloc[:, 1:].to_numpy().T,
                               curves, atol=1e-12, rtol=0)
    matplotlib.rcParams.update({"font.family": "sans-serif",
        "font.sans-serif": ["Microsoft YaHei", "Arial", "DejaVu Sans"], "font.size": 11,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .8,
        "axes.unicode_minus": False, "svg.fonttype": "none", "pdf.fonttype": 42,
        "legend.frameon": False, "savefig.facecolor": "white"})
    colors = {"train": "#377EA8", "validation": "#B76929"}
    statuses = []

    def audit(name, command):
        p = subprocess.run([sys.executable] + list(map(str, command)), capture_output=True,
                           encoding="utf-8")
        (qa / f"{name}.txt").write_text(p.stdout + p.stderr, encoding="utf-8")
        statuses.append({"audit": name, "exit_code": p.returncode})
        if p.returncode:
            raise RuntimeError(f"Audit failed: {name}\n{p.stdout}\n{p.stderr}")

    audit("source_preflight", [scripts / "validate_figure.py", Path(__file__)])

    def style(ax):
        ax.set_xlim(0, 100)
        ax.set_xticks(np.arange(0, 101, 20))
        ax.set_ylim(ymin, ymax)
        ax.set_yticks(np.arange(0, ymax + .1, 10))
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E3E8EC", linewidth=.6)

    def export(fig, name, labels=False):
        fig.canvas.draw()
        require_matplotlib_panel_alignment(fig, json_out=str(qa / f"{name}.alignment.json"),
            overlay_svg=str(qa / f"{name}.alignment.svg"), tolerance_pt=1.5,
            gutter_tolerance_pt=1.5, require_panel_labels=labels, strict=True)
        for ext in ("pdf", "svg"):
            fig.savefig(output / f"{name}.{ext}")
        fig.savefig(output / f"{name}.png", dpi=300)
        plt.close(fig)
        audit(name + "_text", [scripts / "audit_pdf_text.py", output / f"{name}.pdf", "--min-pt", "5", "--json"])
        audit(name + "_collision", [scripts / "audit_figure_collisions.py", output / f"{name}.pdf",
            "--json-out", qa / f"{name}.collision.json", "--overlay-pdf", qa / f"{name}.collision.pdf"])

    fig, ax = plt.subplots(figsize=(10, 5.8))
    fig.subplots_adjust(left=.10, right=.975, top=.76, bottom=.16)
    fig.suptitle("训练集与验证集：全部 12 条真实力度曲线", x=.10, y=.965,
                 ha="left", fontsize=16, fontweight="bold")
    fig.text(.10, .897, "不含测试记录 D04、D11、D20", fontsize=11, color="#596A76")
    fig.legend(handles=[Line2D([], [], color=colors["train"], lw=1.8, label="训练集 9 条"),
        Line2D([], [], color=colors["validation"], lw=1.8, ls="--", label="验证集 3 条")],
        loc="upper left", bbox_to_anchor=(.085, .855), ncol=2, fontsize=11)
    for y, i in zip(curves, order):
        is_train = splits[i] == "train"
        ax.plot(x, y, color=colors[splits[i]], lw=1.25 if is_train else 1.6,
                alpha=.6 if is_train else .85, ls="-" if is_train else "--")
    style(ax)
    ax.set_ylabel("按压力 Fz / N")
    ax.set_xlabel("归一化动作时间 / %")
    fig.text(.10, .05, "已有 2 Hz 滤波及整段时间归一化；未做局部峰谷对齐；没有叠加模型预测。", fontsize=9, color="#596A76")
    export(fig, "non_test_overlay")

    fig, axes = plt.subplots(4, 3, figsize=(11, 10.6), sharex=True, sharey=True)
    fig.subplots_adjust(left=.09, right=.975, top=.86, bottom=.09, wspace=.24, hspace=.43)
    fig.suptitle("逐条查看非测试数据", x=.09, y=.977, ha="left", fontsize=16, fontweight="bold")
    fig.text(.09, .928, "前 3 行：训练集 9 条（蓝色）    最后一行：验证集 3 条（橙色）", fontsize=11, color="#596A76")
    for k, (ax, y, i) in enumerate(zip(axes.flat, curves, order)):
        label = "训练" if splits[i] == "train" else "验证"
        ax.plot(x, y, color=colors[splits[i]], lw=1.7)
        style(ax)
        ax.set_title(f"{ids[i]}  ·  {label}", loc="left", fontsize=11, pad=10)
        ax.annotate(chr(97 + k), xy=(0, 1), xycoords="axes fraction", xytext=(-25, 10),
                    textcoords="offset points", fontweight="bold", fontsize=11, annotation_clip=False)
        ax.tick_params(labelsize=9)
        if k % 3 == 0:
            ax.set_ylabel("Fz / N", fontsize=10)
        if k >= 9:
            ax.set_xlabel("归一化时间 / %", fontsize=10)
    fig.text(.09, .035, "各图采用相同坐标范围。2 Hz 滤波，未做局部时间对齐；所有指定的非测试记录均保留。", fontsize=9, color="#596A76")
    export(fig, "non_test_individual", labels=True)
    assert before_hash == hashlib.sha256((source / "curves.npz").read_bytes()).hexdigest()
    evidence = {"status": "PASS", "train_ids": ids[order[:9]].tolist(),
        "validation_ids": ids[order[9:]].tolist(), "excluded_test_ids": test_ids.tolist(),
        "source_npz_sha256": before_hash, "all_12_plotted": True, "source_unchanged": True,
        "source_csv_exact": True, "new_filtering": False, "local_time_alignment": False,
        "model_fitting": False, "audits": statuses}
    (qa / "checks.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8")
    shutil.copy2(Path(__file__), output / Path(__file__).name)
    print(json.dumps(evidence, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--skill-scripts", type=Path, required=True)
    args = parser.parse_args()
    run(args.source.resolve(), args.output.resolve(), args.skill_scripts.resolve())
