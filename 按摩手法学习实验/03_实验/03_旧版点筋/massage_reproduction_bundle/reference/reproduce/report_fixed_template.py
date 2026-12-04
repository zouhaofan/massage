"""Render fixed-template results without importing fitting or control code."""
from __future__ import annotations

import argparse
import hashlib
import html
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

LABELS = {"B_LWR": "LWR", "B_BPNN": "GMR+BPNN-DMP", "B_KMP": "GMR+KMP",
          "C_FD_KMP": "联合力与变化率", "D0_output": "直接拟合，不加波形损失", "D_waveform": "完整改进方案"}
MAIN = ("B_LWR", "B_BPNN", "B_KMP", "D_waveform")
COLORS = {"B_LWR": "#2476A5", "B_BPNN": "#B96725", "B_KMP": "#168579", "D_waveform": "#AD4861"}
STYLES = {"B_LWR": "-", "B_BPNN": "--", "B_KMP": "-.", "D_waveform": ":"}
GRAY = "#929EA8"


def markdown_table(frame):
    return "| " + " | ".join(frame.columns) + " |\n|" + "---|"*len(frame.columns) + "\n" + "\n".join(
        "| " + " | ".join(map(str, row)) + " |" for row in frame.itertuples(index=False, name=None))


def run(out, scripts):
    assert (out / "FIGURE_CONTRACT.md").is_file()
    sys.path.insert(0, str(scripts))
    from audit_panel_alignment import require_matplotlib_panel_alignment
    frozen_file = out / "models/frozen_predictions.json"
    before = hashlib.sha256(frozen_file.read_bytes()).hexdigest()
    frozen = json.loads(frozen_file.read_text(encoding="utf-8"))
    verification = json.loads((out / "qa/verification.json").read_text(encoding="utf-8"))
    assert verification["status"] == "PASS"
    fit = json.loads((out / "fit_manifest.json").read_text(encoding="utf-8"))
    template = json.loads((out / "models/fixed_training_template.json").read_text(encoding="utf-8"))
    selection = json.loads((out / "selected_parameters.json").read_text(encoding="utf-8"))
    test = np.load(out / "data/alignment_test.npz", allow_pickle=False)
    fitting = np.load(out / "data/alignment_fit.npz", allow_pickle=False)
    table = pd.read_csv(out / "test_summary.csv")
    metrics = pd.read_csv(out / "test_metrics.csv")
    main = table[table.evaluation_axis == "registered_shape"].set_index("group")
    raw = table[table.evaluation_axis == "raw_time"].set_index("group")
    diag = pd.read_csv(out / "template_diagnostic_summary.csv").set_index("evaluation_axis")
    t, x, ids = test["t"], test["t"]*100, test["ids"].astype(str)
    targets = {"registered_shape": test["aligned"], "raw_time": test["original"]}
    predictions = {g: np.asarray(frozen["predictions"][g]) for g in frozen["groups"]}
    assert all(p.shape == t.shape for p in predictions.values())
    plotted = np.r_[test["aligned"].flatten(), test["original"].flatten(),
                    fitting["pool_original"].flatten(), fitting["pool_aligned"].flatten(),
                    np.concatenate(list(predictions.values()))]
    assert np.isfinite(plotted).all() and plotted.min() >= -5 and plotted.max() <= 35
    # Preserve all plotted numerical series in one source table.
    source = pd.DataFrame({"time_pct": x})
    for g, p in predictions.items():
        source[g] = p
    for axis, curves in targets.items():
        for sid, curve in zip(ids, curves):
            source[f"{axis}_{sid}"] = curve
    source.to_csv(out / "figure_source.csv", index=False, encoding="utf-8-sig")
    for g in predictions:
        np.testing.assert_allclose(pd.read_csv(out / "figure_source.csv")[g], predictions[g], atol=1e-12)

    matplotlib.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Microsoft YaHei", "Arial", "DejaVu Sans"],
        "font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .8,
        "axes.unicode_minus": False, "svg.fonttype": "none", "pdf.fonttype": 42,
        "legend.frameon": False, "savefig.facecolor": "white"})
    audits = []

    def audit(name, command):
        p = subprocess.run([sys.executable]+list(map(str, command)), capture_output=True, encoding="utf-8")
        (out / "qa" / f"{name}.txt").write_text(p.stdout+p.stderr, encoding="utf-8")
        audits.append({"audit": name, "exit_code": p.returncode})
        if p.returncode:
            raise RuntimeError(p.stdout+p.stderr)

    audit("figure_source_preflight", [scripts / "validate_figure.py", Path(__file__)])

    def style(ax):
        ax.set_xlim(0, 100)
        ax.set_ylim(-5, 35)
        ax.set_xticks(np.arange(0, 101, 20))
        ax.set_yticks([0, 10, 20, 30])
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E3E8EC", linewidth=.6)
        ax.set_ylabel("按压力 Fz / N")

    def model_lines(ax):
        for g in MAIN:
            ax.plot(x, predictions[g], color=COLORS[g], lw=2.0 if g != "D_waveform" else 2.5, ls=STYLES[g])

    handles = [Line2D([], [], color=GRAY, lw=1.5, label="真实测试曲线")]+[
        Line2D([], [], color=COLORS[g], lw=2, ls=STYLES[g], label=LABELS[g]) for g in MAIN]

    def legend(fig, y):
        fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.085, y), ncol=3,
                   fontsize=10, columnspacing=1.5, handlelength=2.8)

    def label(ax, letter):
        ax.annotate(letter, xy=(0, 1), xycoords="axes fraction", xytext=(-29, 10),
                    textcoords="offset points", fontsize=12, fontweight="bold", annotation_clip=False)

    def export(fig, name, labels=False):
        fig.canvas.draw()
        require_matplotlib_panel_alignment(fig, json_out=str(out / "qa" / f"{name}.alignment.json"),
            overlay_svg=str(out / "qa" / f"{name}.alignment.svg"), tolerance_pt=1.5,
            gutter_tolerance_pt=1.5, require_panel_labels=labels, strict=True)
        for ext in ("pdf", "svg"):
            fig.savefig(out / "figures" / f"{name}.{ext}")
        fig.savefig(out / "figures" / f"{name}.png", dpi=300)
        plt.close(fig)
        audit(name+"_text", [scripts / "audit_pdf_text.py", out / "figures" / f"{name}.pdf", "--min-pt", "5", "--json"])
        audit(name+"_collision", [scripts / "audit_figure_collisions.py", out / "figures" / f"{name}.pdf",
            "--json-out", out / "qa" / f"{name}.collision.json", "--overlay-pdf", out / "qa" / f"{name}.collision.pdf"])

    fig, ax = plt.subplots(figsize=(10, 6.2))
    fig.subplots_adjust(left=.10, right=.975, top=.69, bottom=.17)
    fig.suptitle("统一对齐后：力度波形学习对比", x=.10, y=.966, ha="left", fontsize=16, fontweight="bold")
    fig.text(.10, .90, "训练 9 条 / 验证 3 条 / 测试 3 条；所有方法使用相同的对齐后测试数据", fontsize=10, color="#566571")
    legend(fig, .86)
    for curve in targets["registered_shape"]:
        ax.plot(x, curve, color=GRAY, lw=1.4, alpha=.8)
    model_lines(ax)
    style(ax)
    ax.set_xlabel("固定训练模板的参考时间 / %")
    fig.text(.10, .065, "灰线是 3 条真实记录，不是置信区间；每种方法只输出一条共同参考曲线。", fontsize=9, color="#566571")
    fig.text(.10, .028, "仅评价离线波形相似性；对齐模板来自训练集，不代表实时预测或真机跟踪效果。", fontsize=9, color="#566571")
    export(fig, "aligned_test_comparison")

    fig, axes = plt.subplots(2, 1, figsize=(10, 9.2))
    fig.subplots_adjust(left=.10, right=.975, top=.755, bottom=.10, hspace=.48)
    fig.suptitle("原时间与对齐后：同一模型，两种评价", x=.10, y=.977, ha="left", fontsize=16, fontweight="bold")
    fig.text(.10, .929, "上下两图的彩色模型曲线完全相同；只改变灰色测试曲线的时间对应关系。", fontsize=10, color="#566571")
    legend(fig, .895)
    for letter, ax, axis, title in zip("ab", axes, ["raw_time", "registered_shape"],
            ["原时间：仍包含每次示教的节奏差异", "统一对齐：重点比较力度波形形状"]):
        for curve in targets[axis]:
            ax.plot(x, curve, color=GRAY, lw=1.25, alpha=.8)
        model_lines(ax)
        style(ax)
        label(ax, letter)
        ax.set_title(title, loc="left", fontsize=11, pad=11)
        ax.set_xlabel("归一化动作时间 / %" if axis == "raw_time" else "固定模板参考时间 / %")
    fig.text(.10, .030, "不能把上下两种误差的降低，当作新增算法相对基线的提升。算法比较应在同一图、同一评价下进行。", fontsize=9, color="#566571")
    export(fig, "raw_vs_aligned", labels=True)

    fig, axes = plt.subplots(3, 1, figsize=(10, 10.2), sharex=True, sharey=True)
    fig.subplots_adjust(left=.10, right=.975, top=.775, bottom=.09, hspace=.43)
    fig.suptitle("逐条测试：不只展示表现最好的一条", x=.10, y=.979, ha="left", fontsize=16, fontweight="bold")
    fig.text(.10, .935, "对齐后 D04、D11、D20 全部保留；不同面板使用同一套冻结模型输出。", fontsize=10, color="#566571")
    legend(fig, .905)
    for letter, ax, sid, curve in zip("abc", axes, ids, test["aligned"]):
        ax.plot(x, curve, color="#65717C", lw=1.8)
        model_lines(ax)
        style(ax)
        label(ax, letter)
        block = metrics[(metrics.evaluation_axis == "registered_shape") & (metrics.sample_id == sid)].set_index("group")
        ax.set_title(f"{sid}    RMSE：LWR {block.loc['B_LWR','rmse_N']:.3f} N；完整方案 {block.loc['D_waveform','rmse_N']:.3f} N",
                     loc="left", pad=10, fontsize=11)
    axes[-1].set_xlabel("固定训练模板的参考时间 / %")
    fig.text(.10, .028, "三条测试记录来自同一受试者；这不是跨受试者验证，也不是新的盲测。", fontsize=9, color="#566571")
    export(fig, "test_records", labels=True)

    fig, axes = plt.subplots(3, 2, figsize=(11, 10), sharex=True, sharey=True)
    fig.subplots_adjust(left=.09, right=.98, top=.82, bottom=.10, wspace=.25, hspace=.40)
    fig.suptitle("三组数据使用同一个训练模板", x=.09, y=.974, ha="left", fontsize=16, fontweight="bold")
    fig.text(.09, .927, "模板仅由 9 条训练记录确定；验证与测试各自映射，模板不再更新。", fontsize=10, color="#566571")
    fig.text(.09, .888, "灰线：各条记录    蓝色虚线：固定参考 D17", fontsize=10, color="#566571")
    sets = [("训练集 9 条", fitting["train_original"], fitting["train_aligned"]),
            ("验证集 3 条", fitting["validation_original"], fitting["validation_aligned"]),
            ("测试集 3 条", test["original"], test["aligned"])]
    for row, (name, before_curves, after_curves) in enumerate(sets):
        for col, curves in enumerate((before_curves, after_curves)):
            ax = axes[row, col]
            for curve in curves:
                ax.plot(x, curve, color=GRAY, lw=1, alpha=.65)
            ax.plot(x, template["reference_force_N"], color=COLORS["B_LWR"], lw=1.5, ls="--")
            style(ax)
            label(ax, chr(97+row*2+col))
            ax.set_title(name+(" · 对齐前" if col == 0 else " · 对齐后"), loc="left", fontsize=11, pad=10)
            if col:
                ax.set_ylabel("")
            if row == 2:
                ax.set_xlabel("原归一化时间 / %" if col == 0 else "固定模板参考时间 / %")
    fig.text(.09, .030, "允许局部时间偏移最多 10 个百分点；曲线更整齐部分源于配准，不能直接视为真实动作阶段一致。", fontsize=9, color="#566571")
    export(fig, "alignment_by_split", labels=True)

    def display_table(data, groups):
        columns = [("rmse_N", "RMSE / N ↓"), ("mae_N", "MAE / N ↓"),
                   ("peak_error_N", "最高力值误差 / N ↓"), ("central_r", "中段起伏相关性 r ↑")]
        result = pd.DataFrame({"方法": [LABELS[g] for g in groups]})
        for metric, heading in columns:
            result[heading] = [f"{data.loc[g,metric+'_mean']:.3f} ± {data.loc[g,metric+'_std']:.3f}" for g in groups]
        return result

    all_groups = list(frozen["groups"])
    full_display = display_table(main, all_groups)
    main_display = display_table(main, MAIN)
    raw_display = display_table(raw, all_groups)
    full_display.to_csv(out / "registered_shape_results_zh.csv", index=False, encoding="utf-8-sig")
    raw_display.to_csv(out / "raw_time_results_zh.csv", index=False, encoding="utf-8-sig")
    comparison = pd.DataFrame({"方法": [LABELS[g] for g in all_groups],
        "原时间RMSE_N": [raw.loc[g,"rmse_N_mean"] for g in all_groups],
        "对齐后RMSE_N": [main.loc[g,"rmse_N_mean"] for g in all_groups],
        "原时间中段相关性": [raw.loc[g,"central_r_mean"] for g in all_groups],
        "对齐后中段相关性": [main.loc[g,"central_r_mean"] for g in all_groups]})
    comparison.to_csv(out / "raw_vs_aligned_table_zh.csv", index=False, encoding="utf-8-sig")
    paired_rows = []
    for sid in ids:
        block = metrics[(metrics.sample_id == sid) & (metrics.evaluation_axis == "registered_shape")].set_index("group")
        paired_rows.append({"记录": sid, "LWR_RMSE_N": block.loc["B_LWR","rmse_N"],
            "完整方案_RMSE_N": block.loc["D_waveform","rmse_N"],
            "完整方案减LWR_N": block.loc["D_waveform","rmse_N"]-block.loc["B_LWR","rmse_N"]})
    paired = pd.DataFrame(paired_rows)
    paired.to_csv(out / "paired_record_results_zh.csv", index=False, encoding="utf-8-sig")
    lwr, complete, no_wave = (main.loc[g] for g in ("B_LWR", "D_waveform", "D0_output"))
    gain_joint = 100*(1-main.loc["C_FD_KMP","rmse_N_mean"]/main.loc["B_KMP","rmse_N_mean"])
    delta = complete.rmse_N_mean-lwr.rmse_N_mean
    wave_delta = complete.rmse_N_mean-no_wave.rmse_N_mean
    mean_compare = comparison.copy()
    for c in mean_compare.columns[1:]:
        mean_compare[c] = mean_compare[c].map(lambda v: f"{v:.3f}")
    parameters = "\n".join(f"- {LABELS[g]}：`{json.dumps(selection[g]['parameters'],ensure_ascii=False)}`" for g in all_groups)
    shift_rows = []
    for key, name in (("train", "训练9"), ("validation", "验证3"), ("test", "测试3")):
        a = verification["alignment"][key]
        shift_rows.append({"数据": name, "平均时间位移/百分点": f"{a['mean_abs_shift_pct']:.3f}",
            "最大时间位移/百分点": f"{a['maximum_abs_shift_pct']:.3f}",
            "最大采样峰值变化/N": f"{a['max_sampled_peak_change_N']:.4f}"})
    shifts = pd.DataFrame(shift_rows)
    shifts.to_csv(out / "alignment_diagnostics_zh.csv", index=False, encoding="utf-8-sig")
    summary_text = (f"统一对齐后，LWR 的 RMSE 为 {lwr.rmse_N_mean:.3f} N，完整方案为 {complete.rmse_N_mean:.3f} N。"
        f"两者接近，但完整方案没有超过 LWR。与同一模型的原时间评价相比，误差明显降低；"
        "这是评价中去除了部分节奏错位，不能算作改进算法独有的收益。")
    report = f"""# 固定训练模板：力度波形学习实验

## 结论

{summary_text}

- 三个参考方法中，LWR 的整体 RMSE、MAE 和中段起伏相关性最好；GMR+BPNN-DMP 的最高力值误差最低。
- 完整方案相对 LWR 的 RMSE 高 {delta:.6f} N（{100*delta/lwr.rmse_N_mean:.2f}%），未显示额外收益。
- 消融对照“不加波形损失”的 RMSE 为 {no_wave.rmse_N_mean:.3f} N；加波形损失后高 {wave_delta:.6f} N。不能声称波形损失带来提升。
- 联合力与变化率相对标量 GMR+KMP 的 RMSE 降低 {gain_joint:.2f}%，但仍高于 LWR。
- 最低 RMSE 的不加波形损失对照与 LWR 只差 {abs(no_wave.rmse_N_mean-lwr.rmse_N_mean):.6f} N；3 条同受试者记录不足以证明稳定优势。

## 1. 实际采用的流程

1. 保持原来的 9 条训练、3 条验证、3 条测试，不增加、复制或删除数据。
2. 沿用原 2 Hz 滤波、正向按压力和201点归一化时间，不重新处理接触窗口。
3. 只用训练9选出 D17 模板并确定匹配的力尺度。Soft-DTW gamma=.05，时间偏移限幅10个百分点，保留起止与单调顺序。
4. 验证3映射到同一模板，各算法用完全相同的对齐后训练数据搜索参数，按对齐后验证误差选参数。
5. 参数选定后，在已对齐的训练9+验证3上重新拟合，模板仍固定为训练9确定的模板，不重新选择。
6. 冻结全部预测与校验值后，才在单独评估命令中将测试3映射到同一模板。所有方法共享一套对齐后测试曲线。
7. 同时用同一份预测与未局部对齐的测试曲线比较，作为原时间评价的补充。没有利用测试映射去调整模型输出。

训练：{', '.join(fit['train_ids'])}。验证：{', '.join(fit['validation_ids'])}。测试：{', '.join(fit['test_ids'])}。

## 2. 主结果：对齐后的波形比较

每格为3条测试记录的均值 ± 样本标准差。标准差表示记录间差异，不是随机训练重复的误差条。

{markdown_table(main_display)}

![对齐后波形比较](figures/aligned_test_comparison.png)

## 3. 完整结果与消融

{markdown_table(full_display)}

“联合力与变化率”是在 GMM/GMR 中同时描述力及其变化率，再用导数一致的 KMP 输出。
“直接拟合，不加波形损失”在这一表示上拟合力值和变化率。
“完整改进方案”再加入之前实现的 Soft-DTW 形状与时间损失。
三者都不是新增训练数据，也没有读取测试目标来修正预测。

## 4. 原时间与对齐后的差别

下表上下两种评价使用相同模型输出，而不是重新训练出两套模型。

{markdown_table(mean_compare)}

![两种时间评价](figures/raw_vs_aligned.png)

原时间结果同时受到“力度大小不同”和“局部加减力发生时间不同”的影响；
对齐后的结果减弱了后一种影响。因此可以评价规定配准条件下的共同波形学习，但不能推断在线节奏预测能力。
本次结果与上轮数值不同，还因为验证集现在也对齐、参数重新选择，并固定了最终拟合模板。
要隔离评价轴的影响，请只比较上表同一行的两列，不直接把不同轮次的数字当作单一模块收益。

## 5. 三条测试记录分别怎样

{markdown_table(paired.round(6))}

![逐条测试](figures/test_records.png)

每个方法对三条记录都使用同一条共同参考，不是给每一条记录单独拟合或调整时间。

## 6. 指标怎样理解

- RMSE / N：预测与测试曲线在各参考时间点的差的均方根，对大偏差更敏感。
- MAE / N：各时间点相差多少牛的绝对值平均。
- 最高力值误差 / N：预测最高力与测试最高力之差的绝对值，只评价全局最大值，不代表所有局部峰谷都正确。
- 中段起伏相关性 r：只在参考时间25%至85%计算 Pearson 相关性，观察中间的加力、减力趋势是否同步；越接近1越相似，但不评价力幅值误差。
- 完整CSV还报告全程相关性、去趋势局部起伏相关性、斜率误差和局部峰谷计数，定义沿用上一轮。
- 选参数的指标沿用原公式：(RMSE/S + 最高力值误差/S + 1 - 全程相关性)/3；S只由原训练9确定。中段相关性不是事后选模型的依据。

## 7. 对齐影响与证据边界

{markdown_table(shifts)}

![三个集合的对齐检查](figures/alignment_by_split.png)

同一模板下的曲线更有规律，一部分来自真实共有趋势，一部分来自配准主动调整了时间。
没有修改力幅值尺度，但插值会轻微改变采样峰值，局部时间压缩也会让区段变平或变陡。
局部偏移限幅不等于已经严格限制所有局部拉伸比例。保留所有映射供审查，不能把对应关系当作已确认的按摩动作相位。
测试映射的局部斜率最小接近0、最大约{verification['alignment']['test']['max_local_time_map_slope']:.2f}，
说明个别区间发生了较强的时间伸缩。这是本次固定配准规则的限制，不能把较低误差理解成原始节奏也被准确预测。

为检查模板本身的影响，额外直接把 D17 当参考、不学习模型：对齐后测试 RMSE为
{diag.loc['registered_shape','rmse_N_mean']:.3f} N，原时间下为{diag.loc['raw_time','rmse_N_mean']:.3f} N。
这个诊断也说明配准本身会提高形状相似度。它不是第四个参考算法，也未用于选择参数。

这些测试记录此前已经被查看，因此这是内部开发性比较，不是新盲测；样本来自同一受试者，不证明跨人泛化。
未开展显著性检验，未连接机器人，未验证实际力跟踪与安全限值。预测参考不能直接视为可安全下发的力指令。
本轮不能把 Soft-DTW、导数 KMP 或算法拼接直接宣称为已证实的创新优势。

## 8. 参数与复核

{parameters}

10项数学与固定模板测试通过，420个候选均记录；其中1个BPNN候选未满足收敛条件，未参与选择。最终所用模型均收敛。
36行逐记录指标、12行汇总已复算；训练模板不变、测试目标所有方法一致、两种评价模型预测一致均已检查。
原始数据校验值不变，旧实验未覆盖。复现方法见 reproduce/REPRODUCE_FIXED_TEMPLATE.md。

方法实现延用上一轮适配，不等同于原论文整个机器人系统的严格复现。
预处理原则：[scikit-learn](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage)；
Soft-DTW：[Cuturi与Blondel，2017](https://proceedings.mlr.press/v70/cuturi17a.html)。
详细冻结方案与原方法来源见 reproduce/FIXED_TEMPLATE_PROTOCOL.md 和 reproduce/PROTOCOL.md。
"""
    (out / "REPORT.md").write_text(report, encoding="utf-8")
    # The static viewer uses the same source tables, not separately typed values.
    body = f"""<header><p>点筋力度曲线 · 固定训练模板实验</p><h1>统一对齐后，哪种方法学得更像？</h1><p>{summary_text}</p></header>
<nav><a href="#main">主结果</a><a href="#raw">原时间对照</a><a href="#records">逐条曲线</a><a href="#details">完整对照</a><a href="REPORT.md">完整说明</a></nav>
<section id="main"><h2>主结果：统一对齐后的测试</h2><p>15条真实记录；训练9 / 验证3 / 测试3。均值 ± 样本标准差（3条记录，不是3位受试者）。</p>
{main_display.to_html(index=False, border=0)}<img src="figures/aligned_test_comparison.png" alt="对齐后测试曲线与四种共同参考" /></section>
<section id="raw"><h2>同一模型，原时间与对齐后分别评价</h2><p>这部分降低来自减少时间错位，不是改进算法独有的收益。</p>{mean_compare.to_html(index=False,border=0)}
<img src="figures/raw_vs_aligned.png" alt="相同模型在原时间与对齐后评价" /></section>
<section id="records"><h2>全部三条测试记录</h2><img src="figures/test_records.png" alt="D04 D11 D20逐条对比" /></section>
<section id="details"><h2>完整结果与两个消融对照</h2>{full_display.to_html(index=False,border=0)}
<p>不加波形损失对照的 RMSE 为 {no_wave.rmse_N_mean:.3f} N；完整方案为 {complete.rmse_N_mean:.3f} N。当前没有显示波形损失的额外收益。</p>
<details><summary>查看三组数据的对齐与检查</summary><img src="figures/alignment_by_split.png" alt="训练验证测试使用同一固定模板" />{shifts.to_html(index=False,border=0)}</details></section>
<section><h2>如何理解这些结果</h2><p>RMSE 和 MAE：整体力值误差；最高力值误差：全局最高点相差多少牛；中段相关性：25%至85%区间内加减力趋势是否同步。</p>
<p>对齐使用完整的测试波形，仅用于离线评价。当前结果不代表未来力预测、真实动作阶段识别或机器人实际跟踪性能。测试数据已在此前开发中查看，不是新的盲测。</p>
<p>模板直接回放的诊断 RMSE 为 {diag.loc['registered_shape','rmse_N_mean']:.3f} N，提示配准本身也贡献了形状相似性。</p></section>
<footer><a href="registered_shape_results_zh.csv">主结果CSV</a> · <a href="raw_time_results_zh.csv">原时间结果CSV</a> · <a href="test_metrics.csv">逐记录指标</a> · <a href="REPORT.md">完整报告</a> · <a href="figures/aligned_test_comparison.pdf">主图PDF</a></footer>"""
    css = """body{max-width:1100px;margin:auto;padding:30px;font-family:'Microsoft YaHei',Arial,sans-serif;color:#23333e;background:white;line-height:1.75}header{border-bottom:3px solid #2476a5;padding-bottom:18px}h1{font-size:28px;margin:8px 0}h2{font-size:22px}nav{display:flex;flex-wrap:wrap;gap:22px;border-bottom:1px solid #dce4e9;padding:16px 0}section{padding:24px 0;border-bottom:1px solid #dce4e9}a{color:#176887}img{display:block;width:100%;height:auto;margin:22px 0}table{width:100%;border-collapse:collapse;font-size:14px}th,td{text-align:left;padding:10px;border-bottom:1px solid #dce4e9}th{background:#eef3f7}footer{padding:28px 0}summary{cursor:pointer;margin-top:22px} @media(max-width:700px){body{padding:14px}table{font-size:11px}td,th{padding:5px}h1{font-size:24px}}"""
    (out / "RESULTS.html").write_text(f'<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>统一对齐后的力度学习实验</title><style>{css}</style><body>{body}</body></html>', encoding="utf-8")
    assert before == hashlib.sha256(frozen_file.read_bytes()).hexdigest()
    shutil.copy2(__file__, out / "reproduce" / Path(__file__).name)
    (out / "qa/figure_checks.json").write_text(json.dumps({"status": "PASS", "frozen_predictions_unchanged": True,
        "all_test_records_plotted": ids.tolist(), "source_csv_checked": True, "audits": audits}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(summary_text)
    print(main_display.to_string(index=False))
    print(f"REPORT: {out / 'RESULTS.html'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--skill-scripts", type=Path, required=True)
    args = parser.parse_args()
    run(args.output.resolve(), args.skill_scripts.resolve())
