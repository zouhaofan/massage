"""Four full-named methods: auditable tables and paired timing-domain figures."""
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
from matplotlib import font_manager
from matplotlib.lines import Line2D


GROUPS = ("gmr_bpnn_dmp", "gmr_kmp", "joint_waveform_gmr_bpnn_dmp", "joint_waveform_gmr_kmp")
COLORS = {"gmr_bpnn_dmp": "#38689A", "gmr_kmp": "#A77620",
          "joint_waveform_gmr_bpnn_dmp": "#38689A", "joint_waveform_gmr_kmp": "#A77620"}
LABELS = {"gmr_bpnn_dmp": "GMR+BPNN-DMP 力度曲线学习方法",
    "gmr_kmp": "GMR+KMP 力度曲线学习方法",
    "joint_waveform_gmr_bpnn_dmp": "基于力度—变化率联合建模\n与波形保持优化的 GMR+BPNN-DMP 方法",
    "joint_waveform_gmr_kmp": "基于力度—变化率联合建模\n与波形保持优化的 GMR+KMP 方法"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def markdown_table(frame):
    columns = frame.columns.tolist()
    body = ["| " + " | ".join(columns) + " |", "|" + "|".join(["---"]*len(columns)) + "|"]
    body += ["| " + " | ".join(str(value) for value in row) + " |" for row in frame.itertuples(index=False, name=None)]
    return "\n".join(body)


def show_number(value, digits=3):
    return "未定义" if pd.isna(value) else f"{value:.{digits}f}"


def table(summary, axis, extrema=False):
    rows = []
    for group in GROUPS:
        row = summary[(summary.evaluation_axis == axis) & (summary.group == group)].iloc[0]
        if extrema:
            rows.append({"方法": row.method, "匹配数": int(row.matched_events_total),
                "漏掉数": int(row.missed_events_total), "额外数": int(row.extra_events_total),
                "峰谷 F1": show_number(row.f1_mean), "已匹配峰谷幅值 MAE / N": show_number(row.extrema_mae_N_mean),
                "幅值 MAE 有效记录数": int(row.extrema_mae_N_valid_records)})
        else:
            rows.append({"方法": row.method, "RMSE / N (均值 ± SD)": f"{row.rmse_N_mean:.3f} ± {row.rmse_N_std:.3f}",
                "整体 MAE / N": show_number(row.mae_N_mean), "最高力值误差 / N": show_number(row.peak_error_N_mean),
                "中段相关性": show_number(row.central_r_mean)})
    return pd.DataFrame(rows)


def figures(out, skill):
    sys.path.insert(0, str(skill))
    from audit_panel_alignment import require_matplotlib_panel_alignment
    font = Path("C:/Windows/Fonts/msyh.ttc")
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        family = font_manager.FontProperties(fname=str(font)).get_name()
    else:
        family = "DejaVu Sans"
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": [family, "DejaVu Sans"],
        "font.size": 7, "axes.labelsize": 7.5, "axes.titlesize": 8, "xtick.labelsize": 7,
        "ytick.labelsize": 7, "axes.unicode_minus": False, "pdf.fonttype": 42,
        "svg.fonttype": "none", "axes.spines.top": False, "axes.spines.right": False})
    points = pd.read_csv(out/"figure_source.csv")
    # All observed records and all methods are shown, with common limits.
    limits = points[["prediction_N", "target_N"]].to_numpy()
    low, high = float(np.floor(limits.min()/5)*5), float(np.ceil(limits.max()/5)*5)
    ordering = ["gmr_bpnn_dmp", "joint_waveform_gmr_bpnn_dmp", "gmr_kmp", "joint_waveform_gmr_kmp"]
    handles = [Line2D([], [], color=COLORS[g], ls="-" if g.startswith("joint") else "--", lw=1.3)
               for g in ordering]
    for sid in ("D04", "D11", "D20"):
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.65), sharex=True, sharey=True)
        fig.subplots_adjust(left=.105, right=.97, bottom=.17, top=.70, wspace=.22)
        fig.suptitle(f"四组力度曲线比较：测试记录 {sid}", y=.97, fontsize=10, weight="bold")
        fig.legend(handles, [LABELS[g] for g in ordering], loc="upper center", bbox_to_anchor=(.51, .91),
                   ncol=2, frameon=False, fontsize=6.3, handlelength=2.3,
                   handletextpad=.6, columnspacing=1.8, labelspacing=1.1)
        for index, (axis, title) in enumerate((("registered_shape", "固定模板对齐后"), ("raw_time", "未局部对齐"))):
            ax = axes[index]
            subset = points[(points.sample_id == sid) & (points.evaluation_axis == axis)]
            target = subset[subset.group == GROUPS[0]]
            ax.plot(target.time_pct, target.target_N, color="#676D75", lw=1.65, alpha=.7, label="测试记录")
            for g in GROUPS:
                rows = subset[subset.group == g]
                ax.plot(rows.time_pct, rows.prediction_N, color=COLORS[g],
                        linestyle="-" if g.startswith("joint") else "--", lw=1.25)
            ax.set(xlim=(0, 100), ylim=(low, high), xlabel="归一化时间 / %", title=title)
            ax.set_xticks([0, 25, 50, 75, 100])
            ax.grid(axis="y", color="#DDE3E9", lw=.5)
            ax.set_axisbelow(True)
        axes[0].set_ylabel("按压力 / N")
        fig.text(.105, .07, "灰线：该条测试记录。左右使用同一组模型输出，仅评价目标的时间对齐不同。", fontsize=6.5)
        fig.canvas.draw()
        stem = out/"figures"/f"force_comparison_{sid}"
        require_matplotlib_panel_alignment(fig, json_out=str(stem)+".alignment.json",
            overlay_svg=str(stem)+".alignment.svg", tolerance_pt=1.5, gutter_tolerance_pt=1.5, strict=True)
        fig.savefig(str(stem)+".pdf")
        fig.savefig(str(stem)+".svg")
        fig.savefig(str(stem)+".png", dpi=300)
        plt.close(fig)


def report(out, skill):
    summary = pd.read_csv(out/"summary_primary.csv")
    primary = pd.read_csv(out/"metrics_primary.csv")
    manifest, selected = read(out/"fit_manifest.json"), read(out/"selected_parameters.json")
    state = read(out/"models/refit_bpnn_dmp.json")
    tables = {"registered_results_zh": table(summary, "registered_shape"),
              "registered_extrema_zh": table(summary, "registered_shape", True),
              "raw_time_results_zh": table(summary, "raw_time"),
              "raw_time_extrema_zh": table(summary, "raw_time", True)}
    methods = pd.DataFrame([
        {"方法": LABELS["gmr_bpnn_dmp"].replace("\n", ""),
         "处理流程": "GMM/GMR 生成力度参考 → BPNN 拟合 DMP 强迫项 → DMP 输出力度曲线",
         "本次状态": "复用冻结模型并重建输出"},
        {"方法": LABELS["gmr_kmp"].replace("\n", ""),
         "处理流程": "GMM/GMR 生成力度参考及方差 → KMP 输出力度曲线",
         "本次状态": "复用冻结模型并重建输出"},
        {"方法": LABELS["joint_waveform_gmr_bpnn_dmp"].replace("\n", ""),
         "处理流程": "GMM/GMR 联合描述力度和加减力速度 → 初始化 BPNN-DMP → 根据最终输出的力度、变化率和波形损失优化网络 → DMP 输出力度曲线",
         "本次状态": "本次新增拟合；没有在 DMP 后另加修正曲线"},
        {"方法": LABELS["joint_waveform_gmr_kmp"].replace("\n", ""),
         "处理流程": "GMM/GMR 联合描述力度和加减力速度 → 导数核 KMP → 根据力度、变化率和波形损失优化核输出修正 → 输出力度曲线",
         "本次状态": "复用前次完整改进模型并重建输出"},
    ])
    for name, frame in tables.items():
        frame.to_csv(out/(name+".csv"), index=False, encoding="utf-8-sig")
    effects = []
    for axis in ("registered_shape", "raw_time"):
        block = summary[summary.evaluation_axis == axis].set_index("group")
        for base, improved in (("gmr_bpnn_dmp", "joint_waveform_gmr_bpnn_dmp"), ("gmr_kmp", "joint_waveform_gmr_kmp")):
            b, p = block.loc[base], block.loc[improved]
            effects.append({"evaluation_axis": axis, "baseline": b.method, "improved": p.method,
                "rmse_reduction_percent": (b.rmse_N_mean-p.rmse_N_mean)/b.rmse_N_mean*100,
                "mae_reduction_percent": (b.mae_N_mean-p.mae_N_mean)/b.mae_N_mean*100,
                "f1_change_percentage_points": (p.f1_mean-b.f1_mean)*100,
                "extra_events_change": int(p.extra_events_total-b.extra_events_total)})
    pd.DataFrame(effects).to_csv(out/"paired_method_effects.csv", index=False, encoding="utf-8-sig")
    extra = selected["joint_waveform_gmr_bpnn_dmp"]["parameters"]
    conclusion = []
    for effect in effects:
        axis = "对齐后" if effect["evaluation_axis"] == "registered_shape" else "未局部对齐"
        route = "BPNN-DMP" if "BPNN" in effect["baseline"] else "KMP"
        change = effect["rmse_reduction_percent"]
        conclusion.append(f"{axis}，{route} 路线的改进版相对自身基线：RMSE {'降低' if change >= 0 else '升高'} {abs(change):.2f}%；峰谷 F1 改变 {effect['f1_change_percentage_points']:+.2f} 个百分点；额外极值改变 {effect['extra_events_change']:+d} 个。")
    intro = ("15 条真实点筋记录；9 条训练、3 条验证、3 条测试；同一受试者、同日记录。"
             "2 Hz 零相位滤波、201 点归一化、训练 9 条确定的 D17 固定模板，全部沿用旧协议。"
             "本次仅新增训练改进版 GMR+BPNN-DMP；另外三组复用并数值重建了原冻结模型，四组统一重算评价。"
             "这不是四组全部重新训练，也不是新批次盲测。")
    boundary = ("测试记录已在前期开发中查看，主评价还使用完整测试力度曲线完成离线配准；不得称为实时预测或独立外部验证。"
                "原对齐的局部伸缩可能较强，本轮未改变它以免混淆方法与预处理效果。"
                "附加形状与时间损失在早期内部消融中未显示独立收益，本次四组只能比较整套候选改进，不能证明每个模块均有效。"
                "没有调用机器人、ROS 或进行人体实验。当前输出尚未验证非负性、力限幅及接触安全，不能直接作为真机控制指令。")
    metric_note = ("RMSE、MAE、最高力值误差越小越好；中段相关性为 25%～85% 时间段的 Pearson r。"
        "表中均值和样本 SD 按 3 条记录等权计算，不把 201 个时间点当独立重复。"
        "峰谷显著度 ≥1 N、同类间隔 ≥8% 时长，主匹配容差 ±5 个百分点。"
        "峰谷数量为三条记录合计，F1 为逐记录平均；幅值 MAE 仅在已匹配事件上计算，无匹配时未定义，不填零。"
        "匹配事件集合不同，不能只按条件幅值 MAE 判优；漏检和额外极值必须一起看。")
    params_note = (f"新增 BPNN-DMP：选中 GMM 分量 {extra['components']}，隐层 4，形状与时间权重 {extra['waveform_weight']}，"
        f"正则 {extra['ridge']}。网络仍为 1-4-1，共 {state['parameter_count']} 个参数，未增加自由输出修正。"
        f"24 个验证候选中 {manifest['eligible_candidates']} 个收敛且合格；最终 12 条重拟合收敛，迭代 {state['iterations']} 次。"
        "从联合 GMR 的力度和变化率构造强迫项初值，再通过 DMP 的最终力及其状态导数反向优化网络参数。"
        "这里的变化率是力度相对归一化时间的变化，不是测得的机械臂速度，也不是已确认的拨动运动相位。"
        "两条改进路线共享力度、变化率及形状/时间损失定义，但后端参数表示、协方差用法及正则定义不同，不能称为完全相同模型。")
    if manifest.get("original_final_refit_hit_limit"):
        params_note += ("最终重拟合最初达到 600 次迭代上限；在打开本轮测试评价前，登记了一次最多追加 2000 步的数值续算。"
            f"实际追加 {manifest['continuation_iterations']} 步后满足原收敛容差，总计 {state['iterations']} 步。"
            "续算重置了优化器历史，但未改参数、损失和正则中心；原失败状态与补充协议均保留。"
            "这是满足程序停止容差，不代表证明达到全局最优。")
    figures(out, skill)
    sections = [("实验范围", intro), ("四种方法分别做了什么", methods),
                ("对齐后整体结果", tables["registered_results_zh"]),
                ("对齐后峰谷结果", tables["registered_extrema_zh"]), ("怎样理解指标", metric_note),
                ("未局部对齐的整体结果", tables["raw_time_results_zh"]),
                ("未局部对齐的峰谷结果", tables["raw_time_extrema_zh"]),
                ("本次新增实现与参数", params_note), ("结论边界", boundary)]
    text = ["---", "title: 两条基线与各自改进版本的四组点筋力度学习实验", "record_date: 2026-09-10",
            "status: 已完成离线开发性补充实验", "records: 15", "subjects: 1", "hardware: false", "---",
            "", "# 四组点筋力度曲线学习补充实验", ""]
    body = ["<h1>四组点筋力度曲线学习补充实验</h1>", "<p class='date'>2026-09-10 · 离线开发性实验 · 完整方法名称</p>"]
    for title, content in sections:
        text += ["## "+title, "", markdown_table(content) if isinstance(content, pd.DataFrame) else content, ""]
        body += ["<h2>"+html.escape(title)+"</h2>", content.to_html(index=False, border=0) if isinstance(content, pd.DataFrame) else "<p>"+html.escape(content)+"</p>"]
    text += ["## 配对比较摘要", ""]+["- "+line for line in conclusion]+[""]
    body += ["<h2>配对比较摘要</h2><ul>"]+["<li>"+html.escape(line)+"</li>" for line in conclusion]+["</ul>"]
    text += ["## 三条记录全部展示", "", "每幅图左侧为对齐后，右侧为未局部对齐；灰线为该条真实记录。", ""]
    body += ["<h2>三条记录全部展示</h2>"]
    for sid in ("D04", "D11", "D20"):
        text += [f"![{sid} 四方法比较]({(out/'figures'/('force_comparison_'+sid+'.png')).as_posix()})", ""]
        body += [f"<figure><img src='figures/force_comparison_{sid}.png' alt='{sid} 四方法比较'><figcaption>{sid}：同一条测试记录的两种评价条件。不是挑选的最佳示例。</figcaption></figure>"]
    artifacts = ["FOUR_METHOD_PROTOCOL.md", "selected_parameters.json", "validation_search.csv", "summary_primary.csv",
                 "metrics_primary.csv", "summary_all_tolerances.csv", "matched_pairs.csv", "figure_source.csv",
                 "paired_method_effects.csv", "fit_manifest.json", "evaluation_manifest.json", "reproduce/README.md"]
    if manifest.get("original_final_refit_hit_limit"):
        artifacts += ["FOUR_METHOD_CONVERGENCE_AMENDMENT.md", "qa/convergence_amendment.json",
                      "qa/refit_bpnn_dmp_initial_limit.json", "qa/convergence_continuation_result.json"]
    shutil.copy2(Path(__file__).with_name("FOUR_METHOD_PROTOCOL.md"), out/"FOUR_METHOD_PROTOCOL.md")
    shutil.copy2(Path(__file__), out/"reproduce/report_four_method.py")
    shutil.copy2(Path(__file__).with_name("FOUR_METHOD_REPRODUCE.md"), out/"reproduce/README.md")
    shutil.copy2(Path(__file__).with_name("FOUR_METHOD_FIGURE_CONTRACT.md"), out/"FOUR_METHOD_FIGURE_CONTRACT.md")
    text += ["## 数据与复现文件", ""]+[f"- [{name}]({(out/name).as_posix()})" for name in artifacts]
    body += ["<h2>数据与复现文件</h2><ul>"]+[f"<li><a href='{name}'>{name}</a></li>" for name in artifacts]+["</ul>"]
    (out/"REPORT.md").write_text("\n".join(text), encoding="utf-8")
    css = "body{font-family:'Microsoft YaHei',sans-serif;color:#202832;background:#fff;max-width:1440px;margin:32px auto;padding:0 24px;line-height:1.7}h1{font-size:28px}h2{font-size:20px;border-bottom:1px solid #ccd8e5;padding-bottom:8px;margin-top:32px}.date,figcaption{color:#606d7d}table{border-collapse:collapse;width:100%;font-size:14px}th{background:#edf2f7;text-align:left}td,th{border:1px solid #d2dce5;padding:10px}td:first-child{min-width:290px;max-width:480px}figure{margin:22px 0}img{display:block;width:100%;max-width:1120px;margin:auto}a{color:#145ca0}p{max-width:1250px}"
    (out/"RESULTS.html").write_text("<!doctype html><html lang='zh-CN'><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>四组点筋力度学习实验</title><style>"+css+"</style><body>"+"\n".join(body)+"</body></html>", encoding="utf-8")
    print("\n".join(conclusion))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--skill-scripts", type=Path, required=True)
    args = parser.parse_args()
    report(args.output.resolve(), args.skill_scripts.resolve())
