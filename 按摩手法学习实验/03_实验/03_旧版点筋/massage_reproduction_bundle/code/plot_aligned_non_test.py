"""Plot the saved final-refit registration without fitting or realigning data."""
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


def main(experiment, output, scripts):
    sys.path.insert(0, str(scripts))
    from audit_panel_alignment import require_matplotlib_panel_alignment

    assert (output / "FIGURE_CONTRACT.md").is_file()
    qa = output / "qa"
    qa.mkdir(exist_ok=True)
    paths = [experiment / "data/alignment.npz", experiment / "data/curves.npz",
             experiment / "models/refit_registration.json"]
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    a = np.load(paths[0], allow_pickle=False)
    source = np.load(paths[1], allow_pickle=False)
    registration = json.loads(paths[2].read_text(encoding="utf-8"))
    t = a["t"]
    ids = a["pool_ids"].astype(str)
    original, aligned = a["pool_original"], a["pool_aligned"]
    maps = np.asarray(registration["time_maps"])
    source_ids = source["sample_ids"].astype(str)
    split_lookup = dict(zip(source_ids, source["split"].astype(str)))
    splits = np.array([split_lookup[i] for i in ids])
    assert len(ids) == len(set(ids)) == 12
    assert set(ids) == set(source_ids[source["split"] != "test"])
    assert not set(ids) & {"D04", "D11", "D20"}
    assert registration["ids"] == ids.tolist()
    assert np.all(np.diff(t) > 0) and np.all(np.diff(maps, axis=1) > 0)
    np.testing.assert_allclose(maps[:, 0], 0, atol=1e-12)
    np.testing.assert_allclose(maps[:, -1], 1, atol=1e-12)
    assert np.max(abs(maps - t)) <= registration["band_fraction"] + 1e-9
    for i, record in enumerate(ids):
        np.testing.assert_array_equal(original[i], source["curves"][np.flatnonzero(source_ids == record)[0]])
        np.testing.assert_allclose(aligned[i], np.interp(maps[i], t, original[i]), atol=1e-12, rtol=0)
    assert np.isfinite(aligned).all() and aligned.shape == (12, 201)
    order = np.r_[np.flatnonzero(splits == "train"), np.flatnonzero(splits == "validation")]
    assert len(order[:9]) == 9 and np.all(splits[order[:9]] == "train")
    x = t * 100
    for name, matrix in (("aligned_curves", aligned), ("before_alignment_curves", original),
                         ("source_time_maps_pct", maps * 100)):
        frame = pd.DataFrame(matrix[order].T, columns=ids[order])
        frame.insert(0, "reference_time_pct", x)
        frame.to_csv(output / f"{name}.csv", index=False, encoding="utf-8-sig")
        np.testing.assert_allclose(pd.read_csv(output / f"{name}.csv").iloc[:, 1:].to_numpy().T,
                                   matrix[order], atol=1e-12, rtol=0)

    matplotlib.rcParams.update({"font.family": "sans-serif",
        "font.sans-serif": ["Microsoft YaHei", "Arial", "DejaVu Sans"], "font.size": 11,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .8,
        "axes.unicode_minus": False, "svg.fonttype": "none", "pdf.fonttype": 42,
        "legend.frameon": False, "savefig.facecolor": "white"})
    colors = {"train": "#377EA8", "validation": "#B76929"}
    statuses = []

    def audit(name, arguments):
        result = subprocess.run([sys.executable] + list(map(str, arguments)),
                                capture_output=True, encoding="utf-8")
        (qa / f"{name}.txt").write_text(result.stdout + result.stderr, encoding="utf-8")
        statuses.append({"audit": name, "exit_code": result.returncode})
        if result.returncode:
            raise RuntimeError(result.stdout + result.stderr)

    audit("source_preflight", [scripts / "validate_figure.py", Path(__file__)])

    def style(ax):
        ax.set_xlim(0, 100)
        ax.set_xticks(np.arange(0, 101, 20))
        ax.set_ylim(-5, 35)
        assert min(original.min(), aligned.min()) >= -5 and max(original.max(), aligned.max()) <= 35
        ax.set_yticks([0, 10, 20, 30])
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E3E8EC", linewidth=.6)

    def overlay(ax, values):
        for i in order:
            train = splits[i] == "train"
            ax.plot(x, values[i], color=colors[splits[i]], lw=1.3 if train else 1.6,
                    alpha=.65 if train else .85, ls="-" if train else "--")
        style(ax)
        ax.set_ylabel("按压力 Fz / N")

    def legend(fig, y):
        fig.legend(handles=[Line2D([], [], color=colors["train"], lw=1.8, label="原训练集 9 条"),
            Line2D([], [], color=colors["validation"], lw=1.8, ls="--", label="原验证集 3 条")],
            loc="upper left", bbox_to_anchor=(.085, y), ncol=2, fontsize=11)

    def export(fig, name, labels=False):
        fig.canvas.draw()
        require_matplotlib_panel_alignment(fig, json_out=str(qa / f"{name}.alignment.json"),
            overlay_svg=str(qa / f"{name}.alignment.svg"), tolerance_pt=1.5,
            gutter_tolerance_pt=1.5, require_panel_labels=labels, strict=True)
        for ext in ("svg", "pdf"):
            fig.savefig(output / f"{name}.{ext}")
        fig.savefig(output / f"{name}.png", dpi=300)
        plt.close(fig)
        audit(name + "_text", [scripts / "audit_pdf_text.py", output / f"{name}.pdf", "--min-pt", "5", "--json"])
        audit(name + "_collision", [scripts / "audit_figure_collisions.py", output / f"{name}.pdf",
            "--json-out", qa / f"{name}.collision.json", "--overlay-pdf", qa / f"{name}.collision.pdf"])

    fig, ax = plt.subplots(figsize=(10, 5.8))
    fig.subplots_adjust(left=.10, right=.975, top=.76, bottom=.18)
    fig.suptitle("局部时间对齐后：12 条真实力度曲线", x=.10, y=.965,
                 ha="left", fontsize=16, fontweight="bold")
    fig.text(.10, .897, "受约束 Soft-DTW · 参考记录 D17 · 不含 3 条测试记录", fontsize=11, color="#596A76")
    legend(fig, .855)
    overlay(ax, aligned)
    ax.set_xlabel("对齐后的参考时间 / %")
    fig.text(.10, .070, "上轮实验最终重拟合使用的 12 条输入；已有 2 Hz 滤波，无模型预测。", fontsize=9, color="#596A76")
    fig.text(.10, .033, "只调整局部时间对应关系，不统一力值大小；残余峰谷差异如实保留。", fontsize=9, color="#596A76")
    export(fig, "aligned_overlay")

    fig, axes = plt.subplots(2, 1, figsize=(10, 8.8))
    fig.subplots_adjust(left=.10, right=.975, top=.79, bottom=.12, hspace=.48)
    fig.suptitle("同一批 12 条数据：局部对齐前后", x=.10, y=.975,
                 ha="left", fontsize=16, fontweight="bold")
    fig.text(.10, .925, "上轮实验已保存的数据，未重新筛选、滤波或调参", fontsize=11, color="#596A76")
    legend(fig, .89)
    for k, (ax, values, title, xlabel) in enumerate(zip(axes, [original, aligned],
            ["对齐前：仅整段时间归一化", "对齐后：增加局部时间伸缩"],
            ["归一化动作时间 / %", "对齐后的参考时间 / %"])):
        overlay(ax, values)
        ax.set_title(title, loc="left", fontsize=12, pad=12)
        ax.annotate(chr(97+k), xy=(0, 1), xycoords="axes fraction", xytext=(-29, 12),
                    textcoords="offset points", fontweight="bold", fontsize=12, annotation_clip=False)
        ax.set_xlabel(xlabel)
    fig.text(.10, .040, "相同记录、相同纵轴；D17 为参考，局部时间位移限制为 ±10 个百分点。", fontsize=9, color="#596A76")
    export(fig, "before_after_alignment", labels=True)

    fig, axes = plt.subplots(4, 3, figsize=(11, 10.6), sharex=True, sharey=True)
    fig.subplots_adjust(left=.09, right=.975, top=.85, bottom=.09, wspace=.24, hspace=.44)
    fig.suptitle("逐条检查：对齐前与对齐后", x=.09, y=.977, ha="left", fontsize=16, fontweight="bold")
    fig.text(.09, .927, "前 3 行为原训练记录，最后一行为原验证记录；全部参与上轮最终拟合。", fontsize=10, color="#596A76")
    fig.text(.09, .886, "灰色虚线：对齐前    彩色实线：对齐后", fontsize=10, color="#596A76")
    for k, (ax, i) in enumerate(zip(axes.flat, order)):
        ax.plot(x, original[i], color="#AAB3BA", ls="--", lw=1.25)
        ax.plot(x, aligned[i], color=colors[splits[i]], lw=1.7)
        style(ax)
        ax.set_title(str(ids[i]), loc="left", fontsize=11, pad=10)
        ax.annotate(chr(97+k), xy=(0, 1), xycoords="axes fraction", xytext=(-25, 10),
                    textcoords="offset points", fontweight="bold", fontsize=11, annotation_clip=False)
        ax.tick_params(labelsize=9)
        if k % 3 == 0:
            ax.set_ylabel("Fz / N", fontsize=10)
        if k >= 9:
            ax.set_xlabel("各自时间坐标 / %", fontsize=10)
    fig.text(.09, .033, "D17 为参考，前后曲线重合；对齐只改变时间对应，不能证明真实动作阶段完全一致。", fontsize=9, color="#596A76")
    export(fig, "aligned_individual", labels=True)

    assert hashes == {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    evidence = {"status": "PASS", "source_hashes": hashes, "source_unchanged": True,
        "ids": ids[order].tolist(), "excluded_test_ids": ["D04", "D11", "D20"],
        "source_stage": "previous_final_refit_pool_9_train_plus_3_validation",
        "medoid_id": registration["medoid_id"], "mean_abs_shift_pct": registration["mean_abs_shift_pct"],
        "maximum_abs_shift_pct": registration["maximum_abs_shift_pct"],
        "source_csv_roundtrip": True, "interpolation_reconstruction": True,
        "new_alignment": False, "new_model_fitting": False, "audits": statuses}
    (qa / "checks.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8")
    shutil.copy2(__file__, output / Path(__file__).name)
    print(json.dumps(evidence, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--skill-scripts", type=Path, required=True)
    args = parser.parse_args()
    main(args.experiment.resolve(), args.output.resolve(), args.skill_scripts.resolve())
