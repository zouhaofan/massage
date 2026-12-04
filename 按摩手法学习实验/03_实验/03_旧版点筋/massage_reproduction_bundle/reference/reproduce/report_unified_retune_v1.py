"""Report frozen retuning results; never fit models or alter selection."""
from __future__ import annotations

import os
import sys
sys.dont_write_bytecode = True
os.environ.setdefault("MPLCONFIGDIR", r"D:\massage\tmp\retune-v1-matplotlib")

import argparse
from datetime import datetime, timezone
import html
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from recompute_unified_metrics import curve_metrics

METHODS = ("gmr_bpnn_dmp", "gmr_kmp", "fsr_dmp_two_module", "fsr_kmp_two_module")
NAMES = dict(zip(METHODS, ("GMR+BPNN-DMP", "GMR+KMP", "FSR-DMP（两模块）", "FSR-KMP（两模块）")))
PLOT_NAMES = dict(zip(METHODS, ("GMR+BPNN-DMP", "GMR+KMP", "FSR-DMP", "FSR-KMP")))
PRIMARY = ("rmse_N", "central_r", "f1")
COLORS = ("#6B83A6", "#B89064", "#8165A5", "#168478")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def markdown_table(frame):
    return "\n".join(["| "+" | ".join(frame.columns)+" |", "|"+"|".join(["---"]*len(frame.columns))+"|"]+
        ["| "+" | ".join(str(x) for x in row)+" |" for row in frame.itertuples(index=False, name=None)])


def format_metrics(summary, version, axis, spread=False):
    rows = []
    for m in METHODS:
        r = summary[(summary.version == version)&(summary.method == m)&(summary.evaluation_axis == axis)].iloc[0]
        row = {"方法": NAMES[m]}
        for metric, title in zip(PRIMARY, ("RMSE / N ↓", "中段相关性 r ↑", "峰谷 F1 ↑")):
            value = f"{r[metric+'_mean']:.3f}"
            if spread:
                value += f" ± {r[metric+'_sd']:.3f}"
            row[title] = value
        rows.append(row)
    return pd.DataFrame(rows)


def plot_curves(out, predictions, test, skill_scripts):
    # Figure contract: show the frozen common reference against all three test
    # shapes, without smoothing, picking a representative record, or hiding dips.
    save(out/"qa/figure_contract.json", {
        "question": "What waveform does each frozen model output after unified retuning?",
        "archetype": "single quantitative panel", "backend": "Python/matplotlib",
        "source": "source_curves.csv", "test_records": ["D04", "D11", "D20"],
        "inference": "descriptive registered-shape comparison, no significance claim",
        "size_mm": [183, 107], "minimum_font_pt": 7, "exports": ["PNG", "PDF", "SVG"],
        "uncertainty": "all three individual test curves shown, not a confidence band",
        "post_plot_smoothing": False, "records_excluded": 0})
    sys.path.insert(0, str(skill_scripts))
    from audit_panel_alignment import require_matplotlib_panel_alignment
    matplotlib.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 8, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "legend.fontsize": 7.5, "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": .7, "pdf.fonttype": 42, "svg.fonttype": "none"})
    fig, ax = plt.subplots(figsize=(7.20472441, 4.21259843))
    fig.subplots_adjust(left=.105, right=.98, bottom=.13, top=.76)
    x = test["t"]*100
    for index, target in enumerate(test["aligned"]):
        ax.plot(x, target, color="#B8C0C8", alpha=.90, linewidth=1.,
                label="Test records (n = 3)" if index == 0 else None, zorder=1)
    for m, color, style in zip(METHODS, COLORS, ("--", ":", "-.", "-")):
        ax.plot(x, predictions[m], color=color, linestyle=style, linewidth=1.6,
                label=PLOT_NAMES[m], zorder=3)
    ax.set(xlim=(0,100), ylim=(-3,35), xlabel="Normalized action time (%)", ylabel="Axial pressing force (N)")
    ax.set_xticks(np.arange(0,101,20))
    ax.set_yticks(np.arange(0,36,5))
    ax.grid(axis="y", color="#E7EBEE", linewidth=.6)
    fig.text(.105,.965,"Unified retuning V1: frozen outputs", fontsize=11, weight="bold", va="top")
    fig.text(.105,.910,"Training 9 / validation 3 / test 3 | Fixed D17 registration", fontsize=8, color="#555F68", va="top")
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc="upper left", bbox_to_anchor=(.095,.865),
               frameon=False, handlelength=2.5, columnspacing=1.6)
    fig.canvas.draw()
    require_matplotlib_panel_alignment(fig, json_out=str(out/"qa/curves_alignment.json"),
        overlay_svg=str(out/"qa/curves_alignment.svg"), tolerance_pt=1.5, gutter_tolerance_pt=1.5, strict=True)
    fig.savefig(out/"figures/retuned_curves.pdf")
    fig.savefig(out/"figures/retuned_curves.svg")
    fig.savefig(out/"figures/retuned_curves.png", dpi=300)
    fig.savefig(out/"figures/retuned_curves.tiff", dpi=600)
    plt.close(fig)


def run(args):
    out, old = args.output.resolve(), args.old.resolve()
    assert (out/"evaluation_manifest.json").exists(), "Never open old/test results before frozen evaluation"
    if (out/"RESULTS.html").exists() and not args.refresh_report:
        raise FileExistsError("Report already exists; retain the original")
    (out/"figures").mkdir(exist_ok=True)
    new = pd.read_csv(out/"test_metrics_per_record.csv")
    new["version"] = "new"
    with np.load(out/"data/alignment_test.npz", allow_pickle=False) as f:
        test = {k: f[k].copy() for k in f.files}
    with np.load(out/"models/frozen_predictions.npz", allow_pickle=False) as f:
        predictions = {m: f[m].copy() for m in METHODS}
    old_rows = []
    with np.load(old/"data/evaluation_curves.npz", allow_pickle=False) as f:
        for key in ("t", "ids", "aligned", "original"):
            np.testing.assert_array_equal(test[key], f[key])
        for axis, key in (("registered_shape", "aligned"), ("raw_time", "original")):
            for m in METHODS:
                for sid, y in zip(f["ids"], f[key]):
                    old_rows.append({"version": "old", "evaluation_axis": axis, "method": m,
                        "sample_id": sid, **curve_metrics(f[m], y, f["t"])[0]})
    old_frame = pd.DataFrame(old_rows)
    archived = pd.read_csv(old/"scores_per_record.csv")
    for method in METHODS:
        a = old_frame[old_frame.method == method].sort_values(["evaluation_axis", "sample_id"])
        b = archived[archived.group == method].sort_values(["evaluation_axis", "sample_id"])
        np.testing.assert_allclose(a[list(PRIMARY)], b[list(PRIMARY)], atol=1e-10, rtol=0)
    both = pd.concat([old_frame,new], ignore_index=True)
    both.to_csv(out/"old_new_per_record.csv", index=False, encoding="utf-8-sig")
    rows = []
    for (version, axis, method), frame in both.groupby(["version", "evaluation_axis", "method"], sort=False):
        row = {"version": version, "evaluation_axis": axis, "method": method, "n": len(frame)}
        for metric in PRIMARY:
            row.update({metric+"_mean": frame[metric].mean(), metric+"_sd": frame[metric].std(ddof=1)})
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(out/"old_new_summary.csv", index=False, encoding="utf-8-sig")
    main = format_metrics(summary, "new", "registered_shape")
    detail = format_metrics(summary, "new", "registered_shape", True)
    raw = format_metrics(summary, "new", "raw_time", True)
    comparison = []
    for m in METHODS:
        a = summary[(summary.method==m)&(summary.version=="old")&(summary.evaluation_axis=="registered_shape")].iloc[0]
        b = summary[(summary.method==m)&(summary.version=="new")&(summary.evaluation_axis=="registered_shape")].iloc[0]
        row = {"方法": NAMES[m]}
        for metric, label in zip(PRIMARY, ("RMSE（旧 → 新）", "中段相关性（旧 → 新）", "峰谷F1（旧 → 新）")):
            row[label] = f"{a[metric+'_mean']:.3f} → {b[metric+'_mean']:.3f}"
        comparison.append(row)
    comparison = pd.DataFrame(comparison)
    for name, frame in (("main_comparison",main), ("main_mean_sd",detail), ("raw_time_comparison",raw), ("old_new_comparison",comparison)):
        frame.to_csv(out/(name+".csv"), index=False, encoding="utf-8-sig")
    merged = new.merge(old_frame, on=["method","evaluation_axis","sample_id"], suffixes=("_new","_old"))
    paired = merged[["method","evaluation_axis","sample_id"]].copy()
    for metric in PRIMARY:
        paired[metric+"_new_minus_old"] = merged[metric+"_new"] - merged[metric+"_old"]
    paired.to_csv(out/"paired_changes.csv", index=False, encoding="utf-8-sig")
    chosen = read(out/"selected_parameters.json")
    protocol = read(out/"selection_protocol.json")
    search = pd.read_csv(out/"validation_search.csv")
    eligible = search[search.eligible].copy()
    params_rows, coverage = [], []
    for m in METHODS:
        p, v = chosen[m]["parameters"], chosen[m]["validation"]
        params_rows.append({"方法": NAMES[m], "选中参数": json.dumps(p,ensure_ascii=False),
            "验证分数 J ↓": f"{v['objective']:.6f}", "验证RMSE/N": f"{v['rmse_N']:.3f}",
            "验证中段r": f"{v['central_r']:.3f}", "验证F1": f"{v['f1']:.3f}"})
        coverage.append({"方法": NAMES[m], "候选数": int((search.method==m).sum()),
            "合格候选": int((eligible.method==m).sum()),
            "未收敛或无效": int(((search.method==m)&~search.eligible).sum())})
    parameters, coverage = pd.DataFrame(params_rows), pd.DataFrame(coverage)
    parameters.to_csv(out/"selected_parameters_table.csv", index=False, encoding="utf-8-sig")
    coverage.to_csv(out/"search_coverage.csv", index=False, encoding="utf-8-sig")
    length_rows = []
    for m in (METHODS[1],METHODS[3]):
        for length in protocol["length_scales"]:
            group = eligible[(eligible.method==m)&eligible.parameters_json.map(lambda s: json.loads(s).get("length_scale")==length)]
            if len(group):
                best = group.sort_values(["objective","rmse_N","central_r","f1","candidate"], ascending=[True,True,False,False,True]).iloc[0]
                length_rows.append({"method":m,"length_scale":length,"best_validation_J":best.objective,
                                   "best_parameters":best.parameters_json,"candidate":int(best.candidate)})
    pd.DataFrame(length_rows).to_csv(out/"kernel_length_validation_profile.csv",index=False,encoding="utf-8-sig")
    curve_rows = []
    for sid,y in zip(test["ids"],test["aligned"]):
        curve_rows.extend({"type":"test","series":sid,"normalized_time":t,"force_N":f}
                          for t,f in zip(test["t"],y))
    for m,y in predictions.items():
        curve_rows.extend({"type":"model","series":m,"normalized_time":t,"force_N":f}
                          for t,f in zip(test["t"],y))
    pd.DataFrame(curve_rows).to_csv(out/"source_curves.csv",index=False,encoding="utf-8-sig")
    plot_curves(out,predictions,test,args.skill_scripts)
    verification = read(out/"qa/prior_archive_verification.json")
    warnings = []
    for m in METHODS:
        p = chosen[m]["parameters"]
        if p.get("length_scale") == min(protocol["length_scales"]):
            warnings.append(f"{NAMES[m]} 选中了搜索下界 {p['length_scale']}；本轮只表明它是候选集合中验证分数最低的值，不能证明全局最优。本轮不再依据测试表现扩大搜索。")
    key = summary[(summary.version=="new")&(summary.method==METHODS[3])&(summary.evaluation_axis=="registered_shape")].iloc[0]
    oldkey = summary[(summary.version=="old")&(summary.method==METHODS[3])&(summary.evaluation_axis=="registered_shape")].iloc[0]
    finding = (f"FSR-KMP 本轮为 RMSE {key.rmse_N_mean:.3f} N、中段相关性 {key.central_r_mean:.3f}、峰谷 F1 {key.f1_mean:.3f}。"
        f"相对旧结果，三项变化分别为 {key.rmse_N_mean-oldkey.rmse_N_mean:+.3f} N、"
        f"{key.central_r_mean-oldkey.central_r_mean:+.3f}、{key.f1_mean-oldkey.f1_mean:+.3f}。"
        "第一项下降才是改善，后两项上升才是改善；不能用一项的改善代替全部指标的结论。")
    interpretation = ("本轮FSR-DMP的三项测试指标均优于其旧结果。FSR-KMP仍在本轮四组中领先，"
        "但相对它自己的旧版本，RMSE和中段相关性略差，峰谷F1不变。"
        "原因不能只凭这一轮确定：新评分改变了取舍，验证集只有3条，且选参后会在12条数据上重新拟合。"
        "验证集分数最低不保证测试集每一项都更好。因此保留这次验证集选出的参数，不按测试结果改选。")
    intro = "保持原数据与划分，四种方法按同一验证集评分重新选参；仅保留两个改进模块，不加入额外波形损失。"
    rule = (f"J = [平均RMSE / {protocol['S_N']:.6f} + (1 − 平均中段r) / 2 + (1 − 平均峰谷F1)] / 3。"
        "越小越好。力值尺度只由9条原时间训练曲线确定，三个分项等权。各项先逐条计算，再平均。"
        "RMSE项无固定上界，因此这是一项事先固定的取舍规则，不代表唯一正确的综合评分。")
    definitions = "RMSE：整段201点力度误差；中段相关性：25%～85%区间去均值后的Pearson相关性；峰谷F1：1 N显著度、同类极值至少间隔8%、同类一对一匹配容差±5个百分点。沿用旧指标代码，没有改变检测阈值。"
    limits = ("本轮仍为开发性复评：测试3条在历史实验中已多次查看，不是新盲测。主表使用已有的完整测试曲线对齐结果，"
        "说明的是离线形状重建效果，不是提前预测未知力度曲线。训练9条用于拟合候选，验证3条用于选参；"
        "参数冻结后用训练+验证12条重新拟合，D17模板和时间映射不重建。所有结果是同3条记录的均值，"
        "样本标准差仅描述这3条记录的差异，不代表跨划分稳定性。不据此宣称统计显著或人体按摩效果。")
    changes = ("相对旧实验，本轮同时更新了验证评分、扩展了小核尺度，并对FSR完整输出进行组合选参。因此旧/新差异是这轮流程调整的总效果，"
        "不能单独归因为某一模块的创新。各算法可调参数不同，搜索数也不同；DMP神经网络仍固定4个隐藏单元和3次确定性初始化，未做架构搜索。")
    parts = ["# 统一三指标选参 V1",intro,"## 本轮结果",markdown_table(main),finding,interpretation,"## 与旧实验并列",markdown_table(comparison),
        "## 选参规则",rule,definitions,"## 选中参数",markdown_table(parameters),"## 搜索覆盖",markdown_table(coverage),
        "核尺度候选：0.005、0.01、0.015、0.02、0.04、0.08、0.12、0.20。没有用测试集分数选择它们。",
        "\n".join(warnings),"## 逐记录差异",markdown_table(detail),"均值 ± 样本标准差，n=3条测试记录；不是3次独立重新训练。",
        "## 未做局部对齐的补充结果",markdown_table(raw),
        "相同的已冻结输出直接与原归一化时间的测试曲线比较，不针对测试目标做反向时间扭曲，也不重新拟合。",
        "## 结论边界",limits,changes,"## 文件与复现",
        f"旧归档校验：{verification['files_checked']}个既有文件内容未改变，忽略运行中的Office临时锁文件。",
        "- PROTOCOL.md / selection_protocol.json：计算前固定的规则与参数网格。",
        "- validation_search.csv / validation_per_record.csv：全部候选及逐条验证得分。",
        "- kernel_length_validation_profile.csv：不同核尺度在验证集上的最佳分数。",
        "- selected_parameters.json / fit_manifest.json：冻结参数与测试打开前的模型哈希。",
        "- models/：训练中间状态、重拟合状态与最终冻结输出。",
        "- test_metrics_per_record.csv / paired_changes.csv：新测试逐条结果及与旧结果的配对差。",
        "- source_curves.csv / figures/：图中使用的全部曲线点及PNG/PDF/SVG。",
        "- qa/：单元测试、源文件保护校验与图表检查。",
        "- reproduce/：本轮源代码快照。运行说明见REPRODUCE.md。"]
    frontmatter = ("---\nexperiment_id: FSR-RETUNE-20260911-V1\n"
        "title: 统一三指标选参 V1\ndate: 2026-09-11\n"
        "sample_batch: point15-recorded-original\nstatus: completed\n"
        "train_records: 9\nvalidation_records: 3\ntest_records: 3\n"
        "hardware: false\nnew_blind_test: false\n---\n\n")
    (out/"EXPERIMENT_RECORD.md").write_text(frontmatter+"\n\n".join(parts),encoding="utf-8")
    html_parts = ["<h1>统一三指标选参 V1</h1>",f"<p>{intro}</p>",
        "<div class='meta'>15条真实记录 · 9/3/3划分 · 2 Hz滤波 · 201点 · D17固定模板</div>",
        "<h2>本轮测试结果</h2>",main.to_html(index=False,escape=True,border=0),f"<p>{finding}</p>",f"<p>{interpretation}</p>",
        "<h2>旧结果与新结果</h2>",comparison.to_html(index=False,escape=True,border=0),
        "<h2>冻结后的力度曲线</h2><img src='figures/retuned_curves.png' alt='四种冻结模型与全部3条测试曲线'>",
        "<p>灰线为全部3条对齐后测试记录；彩线为各模型共同输出，未按某一测试记录单独调整。</p>",
        "<h2>统一选参规则</h2>",f"<p>{rule}</p>",f"<p>{definitions}</p>",
        "<h2>最终选中参数</h2>",parameters.to_html(index=False,escape=True,border=0),
        "<h2>搜索范围与有效性</h2>",coverage.to_html(index=False,escape=True,border=0),
        "<p>核长度尺度：0.005、0.01、0.015、0.02、0.04、0.08、0.12、0.20。</p>",
        "".join(f"<p class='note'>{html.escape(w)}</p>" for w in warnings),
        "<details><summary>查看均值与标准差</summary>",detail.to_html(index=False,escape=True,border=0),
        "<p>均值 ± 样本标准差，n=3条测试记录；不是独立训练重复。</p></details>",
        "<details><summary>查看未做局部对齐的补充结果</summary>",raw.to_html(index=False,escape=True,border=0),"</details>",
        "<h2>如何理解这轮结果</h2>",f"<p>{limits}</p>",f"<p>{changes}</p>",
        f"<p>已校验 {verification['files_checked']} 个旧归档文件：内容未改变。</p>",
        "<p><a href='EXPERIMENT_RECORD.md'>完整实验记录</a> · <a href='validation_search.csv'>全部候选得分</a> · "
        "<a href='test_metrics_per_record.csv'>逐条测试指标</a> · <a href='kernel_length_validation_profile.csv'>核尺度验证结果</a></p>"]
    css = "body{font-family:'Microsoft YaHei',sans-serif;max-width:1140px;margin:30px auto;padding:0 24px;color:#1c2730;line-height:1.75}h1{font-size:28px;color:#17496a}h2{font-size:20px;margin-top:30px}table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}th,td{padding:12px 10px;text-align:left;border-bottom:1px solid #dce3e8;overflow-wrap:anywhere}th{background:#eff4f7}tbody tr:last-child{background:#edf7f4}img{width:100%;max-width:1000px}.meta,.note{padding:12px;background:#f0f5f7}details{margin:22px 0}summary{cursor:pointer}a{color:#106a96}@media(max-width:700px){body{padding:0 12px}table{font-size:12px}th,td{padding:8px 4px}}"
    (out/"RESULTS.html").write_text("<!doctype html><html lang='zh-CN'><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>统一三指标选参 V1</title><style>"+css+"</style><main>"+"\n".join(html_parts)+"</main></html>",encoding="utf-8")
    shutil.copy2(Path(__file__), out/"reproduce"/Path(__file__).name)
    save(out/"qa/report_verification.json", {"created_at":datetime.now(timezone.utc).isoformat(),
        "old_metrics_recomputed_and_match_archive":True,"test_arrays_identical_old_new":True,
        "test_record_count":3,"new_method_count":4,"candidate_count":len(search),
        "source_curve_rows":len(curve_rows),"source_curve_series":7})
    print(main.to_string(index=False))
    print(comparison.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--old",type=Path,required=True)
    parser.add_argument("--skill-scripts",type=Path,required=True)
    parser.add_argument("--refresh-report",action="store_true")
    run(parser.parse_args())
