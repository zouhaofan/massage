"""Make source-grounded Chinese figures and a readable offline experiment report."""
from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

LABELS = {
    "A_LWR": "原 LWR", "A_BPNN": "原 GMR+BPNN-DMP", "A_KMP": "原 GMR+KMP",
    "B_LWR": "对齐 + LWR", "B_BPNN": "对齐 + GMR+BPNN-DMP", "B_KMP": "第一步：对齐 + GMR+KMP",
    "C_FD_KMP": "第二步：再联合学习力与变化率", "D0_output": "额外对照：直接拟合，无波形损失",
    "D_waveform": "第三步：完整方案（加波形损失）"}
BLUE, RED, GRAY = "#2776AA", "#B84A48", "#A1ABB6"


def write_text(path, text):
    Path(path).write_text(text, encoding="utf-8")


def run(out, skill_scripts):
    sys.path.insert(0, str(skill_scripts))
    from audit_panel_alignment import require_matplotlib_panel_alignment
    matplotlib.rcParams.update({"font.family": "sans-serif",
        "font.sans-serif": ["Microsoft YaHei", "Arial", "DejaVu Sans"],
        "font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": .8, "axes.unicode_minus": False,
        "svg.fonttype": "none", "pdf.fonttype": 42, "legend.frameon": False,
        "savefig.facecolor": "white"})
    frozen = json.loads((out / "models/frozen_predictions.json").read_text(encoding="utf-8"))
    table = pd.read_csv(out / "test_summary.csv").set_index("group")
    metrics = pd.read_csv(out / "test_metrics.csv")
    data = np.load(out / "data/curves.npz")
    x = data["t"] * 100
    test_indices = np.flatnonzero(data["split"] == "test")
    original = np.asarray(frozen["predictions"]["A_LWR"])
    complete = np.asarray(frozen["predictions"]["D_waveform"])
    figures = out / "figures"

    def axes_style(ax):
        ax.set_xlim(0, 100)
        ax.set_xticks(np.arange(0, 101, 20))
        ax.set_ylim(-3.5, 33)
        ax.set_yticks(np.arange(0, 31, 5))
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E3E8EC", linewidth=.6)
        ax.set_ylabel("按压力 Fz / N")

    def export(fig, name, labels=False):
        fig.canvas.draw()
        require_matplotlib_panel_alignment(fig, json_out=str(out / "qa" / f"{name}.alignment.json"),
            overlay_svg=str(out / "qa" / f"{name}.alignment.svg"), tolerance_pt=1.5,
            gutter_tolerance_pt=1.5, require_panel_labels=labels, strict=True)
        for ext in ("svg", "pdf"):
            fig.savefig(figures / f"{name}.{ext}")
        fig.savefig(figures / f"{name}.png", dpi=300)
        plt.close(fig)

    legend_handles = [Line2D([], [], color=GRAY, lw=1.5, label="真实测试记录（3 条）"),
        Line2D([], [], color=BLUE, lw=2.1, ls="--", label="原 LWR"),
        Line2D([], [], color=RED, lw=2.4, label="完整实验方案")]
    fig, ax = plt.subplots(figsize=(10, 5.6))
    fig.subplots_adjust(left=.10, right=.975, bottom=.15, top=.75)
    fig.suptitle("出现更多起伏，不等于测试误差更小", x=.10, y=.96, ha="left", fontsize=16, fontweight="bold")
    fig.text(.10, .895, "15 条真实点筋记录｜9 条训练 / 3 条验证 / 3 条测试｜2 Hz 滤波", color="#566571", fontsize=11)
    fig.legend(handles=legend_handles, loc="upper left", bbox_to_anchor=(.085, .855), ncol=3, fontsize=10)
    for i in test_indices:
        ax.plot(x, data["curves"][i], color=GRAY, lw=1.35, alpha=.85)
    ax.plot(x, original, color=BLUE, lw=2.0, ls="--")
    ax.plot(x, complete, color=RED, lw=2.4)
    axes_style(ax)
    ax.set_xlabel("归一化动作时间 / %")
    fig.text(.10, .035, "原时间轴直接比较；未将测试曲线对齐到预测。灰色曲线为真实记录，不是置信区间。", color="#566571", fontsize=9)
    export(fig, "waveform_comparison")

    fig, axes = plt.subplots(3, 1, figsize=(10, 9.2), sharex=True, sharey=True)
    fig.subplots_adjust(left=.10, right=.975, bottom=.085, top=.825, hspace=.43)
    fig.suptitle("逐条查看：完整方案在 1 条记录改善、2 条记录变差", x=.10, y=.975, ha="left", fontsize=15, fontweight="bold")
    fig.text(.10, .929, "判断依据为整条曲线 RMSE；同一个模型输出，不按测试记录分别调节。", fontsize=10, color="#566571")
    fig.legend(handles=legend_handles, loc="upper left", bbox_to_anchor=(.085, .905), ncol=3, fontsize=10)
    for letter, ax, i in zip("abc", axes, test_indices):
        sid = str(data["sample_ids"][i])
        block = metrics[metrics.sample_id == sid].set_index("group")
        ax.plot(x, data["curves"][i], color="#76828E", lw=1.6)
        ax.plot(x, original, color=BLUE, ls="--", lw=1.7)
        ax.plot(x, complete, color=RED, lw=2.0)
        axes_style(ax)
        ax.annotate(letter, xy=(0, 1), xycoords="axes fraction", xytext=(-29, 12),
                    textcoords="offset points", fontsize=12, fontweight="bold", annotation_clip=False)
        ax.set_title(f"{sid}    RMSE：原 LWR {block.loc['A_LWR', 'rmse_N']:.3f} N → 完整方案 {block.loc['D_waveform', 'rmse_N']:.3f} N",
                     loc="left", pad=10, fontsize=11)
    axes[-1].set_xlabel("归一化动作时间 / %")
    fig.text(.10, .025, "三条记录均来自同一受试者；不是三个独立受试者，不能据此证明跨人泛化。", fontsize=9, color="#566571")
    export(fig, "per_record_comparison", labels=True)

    alignment = np.load(out / "data/alignment.npz")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True)
    fig.subplots_adjust(left=.08, right=.985, bottom=.18, top=.73, wspace=.22)
    fig.suptitle("第一步做了什么：训练曲线有限度地前后对齐", x=.08, y=.97, ha="left", fontsize=15, fontweight="bold")
    fig.text(.08, .88, "只使用 9 条训练记录；时间调整不超过总时长的 10%，不额外合成示教。", fontsize=10, color="#566571")
    for letter, ax, key, title in zip("ab", axes, ("train_original", "train_aligned"), ("对齐前", "对齐后")):
        curves = alignment[key]
        for curve in curves:
            ax.plot(x, curve, color=GRAY, lw=.8, alpha=.6)
        ax.plot(x, curves.mean(axis=0), color=BLUE, lw=2.1)
        axes_style(ax)
        ax.set_title(title, loc="left", pad=10, fontsize=11)
        ax.annotate(letter, xy=(0, 1), xycoords="axes fraction", xytext=(-24, 10),
                    textcoords="offset points", fontsize=12, fontweight="bold", annotation_clip=False)
        ax.set_xlabel("归一化动作时间 / %")
    axes[1].set_ylabel("")
    fig.text(.08, .04, "灰线：各训练记录；蓝线：训练曲线的逐时间点平均。仅为对齐诊断，不是测试结果。", fontsize=9, color="#566571")
    export(fig, "training_alignment", labels=True)

    columns = [("rmse_N", "RMSE / N ↓"), ("mae_N", "MAE / N ↓"),
               ("peak_error_N", "最高力值误差 / N ↓"), ("central_r", "中段相关性 ↑"),
               ("slope_rmse_N_per_pct", "变化率误差 ↓")]
    display = pd.DataFrame({"方法": [LABELS[g] for g in table.index]})
    for metric, label in columns:
        display[label] = [f"{table.loc[g, metric + '_mean']:.3f} ± {table.loc[g, metric + '_std']:.3f}" for g in table.index]
    display.to_csv(out / "results_table_zh.csv", index=False, encoding="utf-8-sig")
    md_table = "| " + " | ".join(display.columns) + " |\n|" + "---|" * len(display.columns) + "\n"
    md_table += "\n".join("| " + " | ".join(row) + " |" for row in display.itertuples(index=False, name=None))
    a, b, c, d, control = (table.loc[g] for g in ("A_LWR", "B_KMP", "C_FD_KMP", "D_waveform", "D0_output"))
    rmse_change = 100 * (d.rmse_N_mean / a.rmse_N_mean - 1)
    peak_improvement = 100 * (1 - d.peak_error_N_mean / a.peak_error_N_mean)
    joint_improvement = 100 * (1 - c.rmse_N_mean / b.rmse_N_mean)
    waveform_delta = control.rmse_N_mean - d.rmse_N_mean
    comparison = metrics[metrics.group == "A_LWR"].merge(metrics[metrics.group == "D_waveform"],
        on="sample_id", suffixes=("_original", "_complete"))
    paired = pd.DataFrame({"记录": comparison.sample_id,
        "原 LWR RMSE/N": comparison.rmse_N_original,
        "完整方案 RMSE/N": comparison.rmse_N_complete,
        "误差变化/N（负值为改善）": comparison.rmse_N_complete - comparison.rmse_N_original})
    paired.to_csv(out / "paired_rmse_changes.csv", index=False, encoding="utf-8-sig")
    selected = json.loads((out / "selected_parameters.json").read_text(encoding="utf-8"))
    parameter_lines = "\n".join(f"- {LABELS[g]}：`{json.dumps(s['parameters'], ensure_ascii=False)}`" for g, s in selected.items())
    report = f"""# 点筋力度曲线：三步改进实验结果

## 先说结论

三步实验均已完成，数学单元测试和结果复算通过。完整方案产生了更多局部起伏，最高力值误差有所降低，
但原时间轴下的整体误差和中段波形相关性没有超过原始基线。因此本轮不能宣称提出了更优的学习方法。

- 原 LWR 的测试 RMSE 为 **{a.rmse_N_mean:.3f} N**；完整方案为 **{d.rmse_N_mean:.3f} N**，增加 **{rmse_change:.1f}%**。
- 最高力值误差由 **{a.peak_error_N_mean:.3f} N** 降至 **{d.peak_error_N_mean:.3f} N**，降低 **{peak_improvement:.1f}%**。
- 原 LWR 在所采用的局部峰检测规则下只有 1 个峰；完整方案有 4 个峰和 3 个谷。
- 但中段相关性从 **{a.central_r_mean:.3f}** 降到 **{d.central_r_mean:.3f}**。峰谷数量更像，不代表峰谷发生时刻和形状更准确。

![总览](figures/waveform_comparison.png)

## 数据与评估边界

- 沿用 15 条真实、完整的点筋记录，没有合成、复制或删减本轮数据。
- 训练 9 条：D02、D03、D05、D07、D08、D14、D16、D17、D18。
- 验证 3 条：D10、D12、D13；测试 3 条：D04、D11、D20。
- 沿用 2 Hz 滤波、正向按压力、201 点归一化时间；没有再次平滑力数据。
- 参数由训练与验证决定；随后使用 12 条非测试记录重拟合。全部预测文件及校验值先冻结，再在单独命令中计算测试指标。
- 这些测试记录此前已经展示过，属于内部开发性比较，不是新的盲测，更不是跨受试者检验。
- 一种方法只输出一条共同参考曲线，未利用测试记录前缀、动作位移或真实拨动相位。
- 没有启动仿真或机械臂；本实验只评价离线参考曲线学习，不评价机器人执行性能。

## 三步分别做了什么

### 第一步：有限度地对齐训练曲线

从训练记录中选出 DTW 平均距离最小的一条作为参考（D17），用受约束 Soft-DTW 对应关系生成单调时间映射。
对应时间允许最多移动整段的 10%，保留起止位置。对原曲线插值，但不修改其幅值尺度、不添加新示教。
九条训练记录的平均绝对时间调整为 3.53 个百分点；12 条重拟合记录为 3.74 个百分点。
所有方法使用相同对齐数据，而验证、测试曲线不对齐。该过程是数值配准，不是已确认的生理动作相位识别。

![对齐诊断](figures/training_alignment.png)

### 第二步：同时学习力值和变化率

计算对齐后曲线的变化率，在 GMM/GMR 中联合建模时间、力和缩放后的变化率；
再用具有解析导数关系的 KMP 生成力曲线。力值和变化率来自同一个函数，不能各自独立播放。
这里的变化率对应归一化时间，不是设备的物理速度或 N/s。
相对第一步 GMR+KMP，RMSE 降低 {joint_improvement:.1f}%，但仍不如原始未对齐基线。

### 第三步：加入波形和时间损失

以第二步输出为起点，在同一核函数表示内优化力误差、变化率误差，以及 Soft-DTW 形状差异和时间偏离。
形状项采用去自偏差的 Soft-DTW divergence，因此是 DILATE 启发的适配方案，不是原论文的逐项复现。
同时设置了“同样直接优化，但不加波形损失”的额外对照，避免把更换拟合目标的收益误算成波形损失的收益。
完整方案相对该对照的 RMSE 只减少 **{waveform_delta:.6f} N**，约 **{100 * waveform_delta / control.rmse_N_mean:.3f}%**；最高力值误差反而略增。
这说明当前权重和表示下，波形损失没有显示出有说服力的额外收益。

## 完整结果表

以下为 3 条测试记录的均值 ± 样本标准差。标准差描述三次记录差异，不是算法多次随机训练的不确定性。

{md_table}

指标含义：
- RMSE：每个时间点力值误差的均方根，对较大偏差更敏感。
- MAE：每个时间点力值误差的绝对值平均。
- 最高力值误差：预测曲线最高力与该条真实曲线最高力之差的绝对值，仅指全局最大值。
- 中段相关性：在预先固定的 25%–85% 时间区间计算 Pearson 相关系数，观察中间加减力趋势，而非只看接触和卸力。
- 变化率误差：预测与实测曲线斜率的 RMSE，单位 N / 每 1% 归一化动作时间。
- 完整 CSV 另有去趋势局部起伏误差、DTW 形状误差和局部极值计数。DTW 允许时间匹配，只作补充，不能代替原时间轴 RMSE。
- 局部峰谷计数使用固定的突出度至少 1 N、同类极值间隔至少总时长 8%；不是人工挑选图中峰谷。

## 逐条结果与原因分析

![逐条结果](figures/per_record_comparison.png)

完整方案相对原 LWR：D04 变差，D11 变差，D20 改善。不能只展示改善的 D20。

1. **对齐确实让训练均值保留了更多起伏，但测试记录的起伏时刻并不一致。**
   完整方案的峰大致在 30.5%、44.5%、59.5%、78%；D04 的峰在 36.5%、70%、90%，D11 和 D20 又不同。
   这些是事后描述，不用于重新选参数。共同模板不能同时跟上每条记录自己的加减力节奏。
2. **这次幅值改善与时间误差之间有取舍。**完整方案最高力约 26.69 N，原 LWR 约 24.55 N，
   因而全局最高力误差减小；但新增起伏在一些测试时刻方向不对，逐点误差可能增大。
3. **主要波形变化不是第三步独有。**只做对齐的 LWR 已产生 4 个峰，未加入波形损失的直接拟合对照也有 4 个峰。
   不能把“看到四个峰”当作新增损失函数成功的证据。
4. **本轮不是迭代未完成。**最终所用 GMM、BPNN 和直接优化均满足各自收敛条件；但数值收敛不保证泛化更好。
5. **不能据此判定数据没有可学习规律。**共同的接触、加力、卸力趋势可以学习；本轮未证明单一时间模板能准确预测记录特有的局部起伏。

## 下一步建议

- 保留原 LWR 为当前整体误差较低的基线，同时保留完整方案作为失败/取舍对照，不替换已有最好结果。
- 不再仅靠增加模块。先检验重复示教中的波动是否与同一拨动阶段稳定对应；当前 Fz 单独不能证明该对应关系。
- 后续如果目标是预测每次动作的不同起伏，需要可观测条件，例如动作阶段或已观测的一小段力变化；这将是新任务，需重新设计因果输入与数据划分。
- 若目标只是一条共同的参考手法，则允许真实记录存在个体差异，同时评价力值范围、变化率和可执行性，而非要求一个模板复现所有记录。
- 用更多按统一步骤采集的真实记录验证节奏一致性。不能用合成数据替代独立测试或在汇报中当作真实采集。
- 模型出现少量负端点力，且 BPNN 端点也未必为零；原数据未裁成非负以美化指标。下发前仍需专门验证零力端点、限幅、变化率限制和闭环安全，当前曲线不能直接作为真机指令。

## 选定参数

{parameter_lines}

搜索范围及损失权重见 `reproduce/PROTOCOL.md`。验证选参目标沿用旧实验的 RMSE、最高力误差和全曲线相关性综合评分；未通过测试得分挑选方案。
本轮只有 3 条验证和 3 条测试记录，不能据极小数值差异宣称显著进步。

## 可复核材料

- `test_metrics.csv`：9 组 × 3 条记录的逐条结果；`test_summary.csv`：完整指标均值与标准差。
- `test_predictions.csv`：所有绘图对应的数值；`models/frozen_predictions.json`：冻结预测及模型状态。
- `validation_search.csv`：全部候选及验证得分；`selected_parameters.json`：所选参数。
- `qa/verification.json`、`qa/unit_tests.txt`：数值复算和数学测试。
- `data/`：本轮输入的副本和对齐数据；`reproduce/`：代码与协议。源数据与旧基线保持不变。

## 方法依据

1. Cuturi & Blondel (2017), Soft-DTW: https://proceedings.mlr.press/v70/cuturi17a.html
2. Huang et al. (2019), Kernelized movement primitives: https://doi.org/10.1177/0278364919846363
3. Le Guen & Thome (2019), DILATE: https://papers.nips.cc/paper_files/paper/2019/hash/466accbac9a66b805ba50e42ad715740-Abstract.html
4. Blondel et al. (2021), Differentiable divergences between time series: https://proceedings.mlr.press/v130/blondel21a.html

以上提供方法基础；这些组合在本实验中只是适配与消融研究，尚不能据此主张新的算法贡献。
"""
    write_text(out / "REPORT.md", report)
    # Keep the browser view self-contained apart from local exported figure files.
    table_html = display.to_html(index=False, border=0, escape=True)
    paired_html = paired.round(3).to_html(index=False, border=0, escape=True)
    page = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>点筋力度曲线三步实验结果</title><style>
body{{margin:0;background:#fff;color:#192b39;font:16px/1.7 'Microsoft YaHei',sans-serif}}main{{max-width:1200px;margin:auto;padding:32px 24px 64px}}
h1{{font-size:28px;line-height:1.4;margin:0 0 12px}}h2{{font-size:21px;border-bottom:1px solid #d7e2e8;padding-bottom:8px;margin-top:36px}}
p{{max-width:1000px}}a{{color:#166388}}.lead{{border-left:4px solid #B84A48;padding:8px 18px;background:#f8f1f1}}
.meta{{color:#5b6d78;font-size:14px}}img{{display:block;max-width:100%;height:auto;margin:18px auto}}table{{border-collapse:collapse;width:100%;font-size:14px}}
td,th{{padding:10px;border-bottom:1px solid #dce4e8;text-align:right;white-space:nowrap}}th{{background:#eaf1f5}}td:first-child,th:first-child{{text-align:left}}.scroll{{overflow-x:auto}}
li{{margin:9px 0}}@media(max-width:650px){{main{{padding:20px 14px}}h1{{font-size:23px}}}}</style></head><body><main>
<h1>点筋力度曲线：三步改进实验</h1><p class="meta">15 条真实记录 · 9 / 3 / 3 固定划分 · 2 Hz 滤波 · 离线实验 · 2026-09-09</p>
<div class="lead"><strong>结论：有更多起伏，但还不是更好的预测方法。</strong><br>完整方案 RMSE {d.rmse_N_mean:.3f} N，原 LWR {a.rmse_N_mean:.3f} N；最高力误差降低 {peak_improvement:.1f}%，但中段趋势匹配变差。</div>
<img src="figures/waveform_comparison.png" alt="三条真实测试曲线、原 LWR 和完整实验方案">
<h2>完整结果表</h2><p class="meta">均值 ± 样本标准差，n = 3 条记录（同一受试者）。向下越小越好，向上越大越好。最高力值误差只评价全局最大值，中段相关性评价 25%–85% 区间。</p>
<div class="scroll">{table_html}</div><p class="meta">变化率误差单位：N / 每 1% 归一化动作时间。不是机器人闭环跟踪误差。</p>
<h2>三步分别说明了什么</h2><ol><li><strong>训练曲线对齐：</strong>保留了更多起伏，但三种方法的整体 RMSE 都比各自未对齐版本更大。</li>
<li><strong>联合学习力与变化率：</strong>相对对齐后的 GMR+KMP，RMSE 改善 {joint_improvement:.1f}%，仍未超过原始基线。</li>
<li><strong>波形和时间损失：</strong>相对同样直接拟合、没有波形损失的对照，RMSE 仅减少 {waveform_delta:.6f} N，额外收益很小。</li></ol>
<h2>不是每条记录都改善</h2><div class="scroll">{paired_html}</div><img src="figures/per_record_comparison.png" alt="三条测试记录分别对比">
<h2>为什么出现更多峰谷，误差反而更大</h2><p>模型只输入动作时间，因此每次都输出同一条曲线。新方案在约 30.5%、44.5%、59.5%、78% 出现峰，但真实三条记录的加减力时刻不同。预测在真实曲线减力时加力，就会产生更大的误差。最高力更接近，并不能抵消所有时刻的错配。</p>
<img src="figures/training_alignment.png" alt="九条训练记录对齐前后">
<h2>下一步</h2><p>保留原 LWR 基线。先检查重复示教中“哪次拨动对应哪次加减力”是否稳定，再决定是否加入可观测的动作阶段或力历史。当前结果不能证明数据没有规律，也不能证明多模块组合优于简单方法。</p>
<p class="meta">本轮测试记录此前已查看，只是内部开发比较。无合成数据，无机器人执行，无临床或跨受试者有效性结论。</p>
<h2>详细记录与数据</h2><p><a href="REPORT.md">完整实验报告</a> · <a href="results_table_zh.csv">中文结果表</a> · <a href="test_metrics.csv">逐条原始指标</a> · <a href="test_predictions.csv">曲线数值</a> · <a href="figures/waveform_comparison.pdf">可编辑 PDF 图</a></p>
</main></body></html>"""
    write_text(out / "RESULTS.html", page)
    for name in ("make_report.py", "verify_run.py", "FIGURE_CONTRACT.md"):
        shutil.copy2(Path(__file__).with_name(name), out / "reproduce" / name)
    print(f"Report and figures exported: {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--skill-scripts", type=Path, required=True)
    args = parser.parse_args()
    run(args.output.resolve(), args.skill_scripts.resolve())
