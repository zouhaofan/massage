"""Build the supplementary event report from frozen numerical artifacts."""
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
GRAY = "#65717C"


def markdown_table(frame):
    return "| " + " | ".join(frame.columns) + " |\n|" + "---|"*len(frame.columns) + "\n" + "\n".join(
        "| " + " | ".join(map(str, row)) + " |" for row in frame.itertuples(index=False, name=None))


def run(out, scripts):
    assert (out / "FIGURE_CONTRACT.md").is_file()
    sys.path.insert(0, str(scripts))
    from audit_panel_alignment import require_matplotlib_panel_alignment
    frozen_path = out / "data/frozen_predictions.json"
    digest = hashlib.sha256(frozen_path.read_bytes()).hexdigest()
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    verification = json.loads((out / "qa/verification.json").read_text(encoding="utf-8"))
    assert verification["status"] == "PASS" and digest == verification["frozen_predictions_sha256"]
    data = np.load(out / "data/alignment_test.npz", allow_pickle=False)
    details = json.loads((out / "event_matching.json").read_text(encoding="utf-8"))
    primary = pd.read_csv(out / "summary_primary.csv")
    sensitivity = pd.read_csv(out / "summary_all_tolerances.csv")
    scores = pd.read_csv(out / "metrics_primary.csv")
    main = primary[primary.evaluation_axis == "registered_shape"].set_index("group")
    raw = primary[primary.evaluation_axis == "raw_time"].set_index("group")
    groups = frozen["groups"]
    ids, x = data["ids"].astype(str), data["t"]*100
    curves = {g: np.asarray(frozen["predictions"][g]) for g in groups}
    figure_source = pd.DataFrame({"time_pct": x, **curves})
    for sid, curve in zip(ids, data["aligned"]):
        figure_source[sid] = curve
    values = figure_source.drop(columns="time_pct").to_numpy()
    assert np.isfinite(values).all() and values.min() >= -5 and values.max() <= 35
    figure_source.to_csv(out / "figure_source.csv", index=False, encoding="utf-8-sig")
    np.testing.assert_allclose(pd.read_csv(out / "figure_source.csv").to_numpy(), figure_source.to_numpy(), atol=1e-12)

    def display(row, metric, percent=False):
        n = int(row[metric+"_valid_records"])
        if not n:
            return "无匹配（有效记录 0/3）"
        scale, digits = (100, 1) if percent else (1, 3)
        mean, sd = scale*row[metric+"_mean"], scale*row[metric+"_std"]
        text = f"{mean:.{digits}f} ± {sd:.{digits}f}" if np.isfinite(sd) else f"{mean:.{digits}f}（SD 不可算）"
        return text + (f"（有效记录 {n}/3）" if n != 3 else "")

    def table(block, methods):
        return pd.DataFrame([{"方法": LABELS[g], "整条 RMSE / N ↓": display(block.loc[g], "rmse_N"),
            "匹配峰谷 MAE / N ↓": display(block.loc[g], "extrema_mae_N"),
            "峰谷匹配 F1 / % ↑": display(block.loc[g], "f1", True),
            "中段起伏相关性 r ↑": display(block.loc[g], "central_r"),
            "匹配 / 真实": f"{int(block.loc[g,'matched_events_total'])} / {int(block.loc[g,'true_events_total'])}",
            "漏检": int(block.loc[g,"missed_events_total"]), "多出": int(block.loc[g,"extra_events_total"])} for g in methods])

    full_table, brief_table, raw_table = table(main, groups), table(main, MAIN), table(raw, groups)
    for filename, frame in [("extrema_results_zh.csv", full_table), ("raw_time_extrema_zh.csv", raw_table)]:
        frame.to_csv(out / filename, index=False, encoding="utf-8-sig")
    separate = pd.DataFrame([{"方法": LABELS[g], "匹配波峰 MAE / N": display(main.loc[g], "peak_mae_N"),
        "匹配波谷 MAE / N": display(main.loc[g], "trough_mae_N"),
        "匹配波峰 / 真实": f"{int(main.loc[g,'matched_peaks_total'])} / {int(main.loc[g,'true_peaks_total'])}",
        "匹配波谷 / 真实": f"{int(main.loc[g,'matched_troughs_total'])} / {int(main.loc[g,'true_troughs_total'])}",
        "最高力值误差 / N": display(main.loc[g], "peak_error_N")} for g in groups])
    separate.to_csv(out / "peak_trough_separate_zh.csv", index=False, encoding="utf-8-sig")
    sensitivity_rows = []
    for g in groups:
        row = {"方法": LABELS[g]}
        for tolerance in (3, 5, 8):
            s = sensitivity[(sensitivity.evaluation_axis == "registered_shape") &
                            (sensitivity.group == g) & (sensitivity.tolerance_pct == tolerance)].iloc[0]
            row[f"容差 {tolerance} pp：MAE / N"] = display(s, "extrema_mae_N")
            row[f"容差 {tolerance} pp：F1 / %"] = display(s, "f1", True)
        sensitivity_rows.append(row)
    sensitivity_table = pd.DataFrame(sensitivity_rows)
    sensitivity_table.to_csv(out / "tolerance_sensitivity_zh.csv", index=False, encoding="utf-8-sig")
    records = scores[scores.evaluation_axis == "registered_shape"].copy()
    record_table = records[["group", "sample_id", "extrema_mae_N", "f1", "matched_events", "true_events", "missed_events", "extra_events"]].copy()
    record_table["group"] = record_table.group.map(LABELS)
    record_table.columns = ["方法", "测试记录", "匹配峰谷 MAE / N", "匹配 F1", "匹配", "真实", "漏检", "多出"]
    record_table.to_csv(out / "per_record_extrema_zh.csv", index=False, encoding="utf-8-sig")

    matplotlib.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Microsoft YaHei", "Arial", "DejaVu Sans"],
        "font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .8,
        "axes.unicode_minus": False, "svg.fonttype": "none", "pdf.fonttype": 42,
        "legend.frameon": False, "savefig.facecolor": "white"})
    audits = []

    def audit(name, command):
        result = subprocess.run([sys.executable]+list(map(str, command)), capture_output=True, encoding="utf-8")
        (out / "qa" / f"{name}.txt").write_text(result.stdout+result.stderr, encoding="utf-8")
        audits.append({"audit": name, "exit_code": result.returncode})
        if result.returncode:
            raise RuntimeError(result.stdout+result.stderr)

    audit("source_preflight", [scripts / "validate_figure.py", Path(__file__)])
    for sid, target in zip(ids, data["aligned"]):
        fig, axes = plt.subplots(2, 2, figsize=(11, 8.6))
        fig.subplots_adjust(left=.085, right=.975, top=.735, bottom=.12, wspace=.23, hspace=.65)
        fig.suptitle(f"{sid}：学到了多少局部峰谷？", x=.085, y=.973, ha="left", fontsize=16, fontweight="bold")
        fig.text(.085, .915, "同一条对齐后测试曲线；四个面板使用同一识别与匹配规则。", fontsize=10, color=GRAY)
        handles = [Line2D([], [], color=GRAY, lw=1.5, label="灰线：真实记录"),
            Line2D([], [], color="#333333", lw=1.8, label="彩线：模型参考"),
            Line2D([], [], color="#333333", lw=0, marker="^", label="三角朝上：波峰"),
            Line2D([], [], color="#333333", lw=0, marker="v", label="三角朝下：波谷"),
            Line2D([], [], color="#999999", lw=1, ls="--", label="虚线：配对成功")]
        fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.075, .88), ncol=3,
                   fontsize=10, columnspacing=1.6, handlelength=2.5)
        for letter, ax, g in zip("abcd", axes.flat, MAIN):
            d = next(d for d in details if d["evaluation_axis"] == "registered_shape" and
                     d["group"] == g and d["sample_id"] == sid and d["tolerance_pct"] == 5)
            s = records[(records.group == g) & (records.sample_id == sid)].iloc[0]
            ax.plot(x, target, color=GRAY, lw=1.5)
            ax.plot(x, curves[g], color=COLORS[g], lw=1.8)
            for p, q in d["pairs"]:
                a, b = d["predicted_events"][p], d["target_events"][q]
                ax.plot([a["time_pct"], b["time_pct"]], [a["force_N"], b["force_N"]],
                        color="#909BA5", lw=.85, ls="--", zorder=2)
            for events, color in [(d["target_events"], GRAY), (d["predicted_events"], COLORS[g])]:
                for kind, marker in [("peak", "^"), ("trough", "v")]:
                    es = [e for e in events if e["kind"] == kind]
                    ax.scatter([e["time_pct"] for e in es], [e["force_N"] for e in es],
                               s=38, marker=marker, facecolors="white", edgecolors=color, linewidths=1.2, zorder=4)
            ax.set_title(f"{LABELS[g]}\n匹配 {int(s.matched_events)}/{int(s.true_events)}；漏检 {int(s.missed_events)}；多出 {int(s.extra_events)}",
                         loc="left", fontsize=10, pad=10, linespacing=1.5)
            ax.annotate(letter, xy=(0, 1), xycoords="axes fraction", xytext=(-26, 11), textcoords="offset points",
                        fontsize=12, fontweight="bold", annotation_clip=False)
            ax.set_xlim(0, 100)
            ax.set_ylim(-5, 35)
            ax.set_xticks([0, 20, 40, 60, 80, 100])
            ax.set_yticks([0, 10, 20, 30])
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#E3E8EC", linewidth=.6)
            ax.set_xlabel("固定训练模板的参考时间 / %")
            ax.set_ylabel("按压力 Fz / N")
        fig.text(.085, .044, "无虚线相连的三角：未匹配的峰谷。数值误差小，不等于整段起伏都被学到。", fontsize=10, color=GRAY)
        fig.canvas.draw()
        name = f"extrema_{sid}"
        require_matplotlib_panel_alignment(fig, json_out=str(out / "qa" / f"{name}.alignment.json"),
            overlay_svg=str(out / "qa" / f"{name}.alignment.svg"), tolerance_pt=1.5,
            gutter_tolerance_pt=1.5, require_panel_labels=True, strict=True)
        for ext in ("pdf", "svg"):
            fig.savefig(out / "figures" / f"{name}.{ext}")
        fig.savefig(out / "figures" / f"{name}.png", dpi=300)
        plt.close(fig)
        audit(name+"_text", [scripts / "audit_pdf_text.py", out / "figures" / f"{name}.pdf", "--min-pt", "5", "--json"])
        audit(name+"_collision", [scripts / "audit_figure_collisions.py", out / "figures" / f"{name}.pdf",
            "--json-out", out / "qa" / f"{name}.collision.json", "--overlay-pdf", out / "qa" / f"{name}.collision.pdf"])

    conclusions = [
        "GMR+BPNN-DMP 和 GMR+KMP 的匹配误差较小，但各只匹配了 20 个真实峰谷中的 3 个，且全部是波峰，未匹配到波谷。不能据此说它们更会学习起伏。",
        "LWR 匹配了 13/20 个峰谷，但漏检 7 个、多出 8 个，匹配峰谷的力度误差约 2.41 N。它能保留更多起伏，但仍有明显的幅度与结构偏差。",
        "完整改进方案同样匹配 13/20 个峰谷，F1 与 LWR 相同；峰谷 MAE 约 2.42 N，整条 RMSE 约 1.52 N。本轮补算仍不支持完整方案优于 LWR。",
        "在 3、5、8 个百分点的时间容差下，两个较平滑基线都只匹配 3 个峰谷。这个诊断不依赖只选某一个匹配容差；其他识别参数的稳定性尚未系统评估。"]
    definitions = [
        "识别：突出度至少 1 N（相对于周围谷底/峰顶的起伏，不是力值大于 1 N）；同类峰或谷至少间隔归一化时长的 8%。扫描完整 0–100% 曲线，端点不算局部极值。",
        "配对：峰只配峰、谷只配谷；按时间先后作一一匹配，相差不超过 5 个百分点。先尽量多匹配，再使总时间偏差最小，不用力度误差挑配对。",
        "匹配峰谷 MAE：逐个计算配对后的力度绝对差，再在每条记录内取平均，最后对三条记录等权平均。没有匹配时不可计算，不记作零。",
        "F1 = 2 × 匹配数 /（模型峰谷数 + 真实峰谷数）。漏掉真实峰谷或多生成峰谷都会降低 F1。先在各条记录上计算，再等权平均；不是把总计数代入后得到的微平均。",
        "匹配/真实、漏检、多出是三条记录的合计；模型同一参考曲线分别与三条记录比较。多出表示在当前规则下未匹配，不自动意味着模型波动就是噪声。",
        "每项连续指标报告记录间均值 ± 样本标准差。有效记录少于 3 条时标出分母；波谷无匹配时不报告一个虚假的零误差。保留 RMSE、中段相关性与最高力值误差用于互补解释。"]
    limitations = [
        "沿用 15 条真实点筋记录与 9/3/3 划分、2 Hz 滤波和固定训练模板，所有模型输出保持冻结。本次没有重新训练、调参、筛数据、平滑或再次对齐。",
        "这些是对既有三条测试记录的补充探索性指标，不是新的盲测。三条记录来自同一受试者，不是三个独立受试者，不进行显著性结论。",
        "主结果需要用完整测试力曲线作离线时间配准，只评价这种条件下的波形相似性；不证明在线预测、真实运动相位识别或真机执行效果。原归一化时间结果也完整保留。",
        "匹配峰谷 MAE 是条件误差：各方法匹配的事件集合不同，不能脱离覆盖率独立排名。新指标没有被用于重新选择旧模型参数；今后若使用它调参，应预先确定规则并仅在训练/验证集开发。",
        "本次使用自定义的峰谷匹配诊断，不把它称作公认的按摩临床达标标准；峰谷形态相似也不等于疗效或机器人安全性。"]
    section_tables = [("主要结果", brief_table), ("全部六组与消融", full_table),
                      ("波峰、波谷分开看", separate), ("时间容差敏感性", sensitivity_table),
                      ("原归一化时间下的补充结果", raw_table), ("逐条记录", record_table.round(4))]
    report = "# 局部峰谷补算结果\n\n模型不变，只新增评价：既看峰谷力度像不像，也看漏了多少、多了多少。\n\n"
    report += "## 结论\n\n"+"\n".join("- "+c for c in conclusions)+"\n\n"
    for title, frame in section_tables:
        report += "## "+title+"\n\n"+markdown_table(frame)+"\n\n"
    report += "## 计算方法\n\n"+"\n".join("- "+c for c in definitions)+"\n\n"
    report += "## 解释边界\n\n"+"\n".join("- "+c for c in limitations)+"\n\n"
    report += "## 配对图\n\n"+"\n\n".join(f"![{sid}](figures/extrema_{sid}.png)" for sid in ids)+"\n\n"
    report += "检测 API：[SciPy find_peaks](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.find_peaks.html)；[突出度定义](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.peak_prominences.html)。配对与汇总规则见 reproduce/EXTREMA_SUPPLEMENT_PROTOCOL.md。\n"
    (out / "REPORT.md").write_text(report, encoding="utf-8")
    parts = ["<!doctype html><html lang='zh-CN'><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>",
        "<title>局部峰谷补算结果</title><style>body{font:16px/1.65 'Microsoft YaHei',Arial,sans-serif;color:#182b38;margin:0;background:white}main{max-width:1320px;margin:auto;padding:30px 24px 70px}h1{font-size:28px;margin:0}h2{font-size:22px;border-bottom:2px solid #2476A5;padding:25px 0 8px;margin:18px 0 12px}p,li{max-width:1120px}li{margin:8px 0}.lead{font-size:18px;color:#405763}.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:14px;margin:12px 0}th{background:#edf3f7;text-align:left}td,th{border:1px solid #c8d4dd;padding:10px 12px;white-space:nowrap}img{max-width:100%;height:auto;display:block}a{color:#176887}details{margin:22px 0}summary{cursor:pointer;font-size:19px;font-weight:600}.note{color:#506573;font-size:14px}figure{margin:22px 0}figcaption{font-size:14px;color:#506573}</style><main>",
        "<h1>局部峰谷补算结果</h1><p class='lead'>模型不变，只新增评价：既看峰谷力度像不像，也看漏了多少、多了多少。</p>",
        "<p class='note'>9 条训练 / 3 条验证 / 3 条测试 · 2 Hz 滤波 · 固定训练模板 · 主匹配容差 5 个百分点</p>",
        "<h2>先看结论</h2><ul>"+"".join("<li>"+html.escape(c)+"</li>" for c in conclusions)+"</ul>",
        "<h2>主要结果</h2><p>均值 ± 记录间标准差；次数为三条记录合计。MAE 只针对匹配成功的峰谷，必须与 F1 一起看。</p>",
        "<div class='scroll'>"+brief_table.to_html(index=False, border=0)+"</div>",
        "<h2>在曲线上直接看配对</h2><p>灰线是真实记录，彩线是模型。三角形标出峰、谷；虚线连接成功配对的极值。没有连线的三角仍计入漏检或多出。</p>"]
    for i, sid in enumerate(ids):
        figure = f"<figure><img src='figures/extrema_{sid}.png' alt='{sid} 四种方法峰谷配对'><figcaption>{sid}：完整显示同一条记录与四种方法，统一坐标与阈值。<a href='figures/extrema_{sid}.pdf'>PDF</a> · <a href='figures/extrema_{sid}.svg'>SVG</a></figcaption></figure>"
        parts.append(figure if i == 0 else f"<details><summary>展开测试记录 {sid}</summary>{figure}</details>")
    for title, frame in section_tables[1:]:
        parts.append(f"<details><summary>{html.escape(title)}</summary><div class='scroll'>"+frame.to_html(index=False, border=0)+"</div></details>")
    for title, lines in [("怎么算", definitions), ("哪些结论现在不能说", limitations)]:
        parts.append("<h2>"+title+"</h2><ul>"+"".join("<li>"+html.escape(c)+"</li>" for c in lines)+"</ul>")
    parts.append("<h2>文件与复核</h2><p><a href='extrema_results_zh.csv'>完整中文表格 CSV</a> · <a href='matched_event_pairs.csv'>逐对峰谷误差</a> · <a href='per_record_extrema_zh.csv'>逐条结果</a> · <a href='REPORT.md'>报告 Markdown</a> · <a href='qa/verification.json'>数值复核</a> · <a href='reproduce/README.md'>复算说明</a></p>")
    parts.append("<p class='note'>识别实现参考 <a href='https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.find_peaks.html'>SciPy find_peaks</a> 与 <a href='https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.peak_prominences.html'>突出度定义</a>；峰谷配对是本项目明确定义的诊断规则。</p></main></html>")
    (out / "RESULTS.html").write_text("\n".join(parts), encoding="utf-8")
    assert hashlib.sha256(frozen_path.read_bytes()).hexdigest() == digest
    shutil.copy2(Path(__file__), out / "reproduce" / Path(__file__).name)
    shutil.copy2(out / "FIGURE_CONTRACT.md", out / "reproduce" / "FIGURE_CONTRACT.md")
    (out / "qa/figure_checks.json").write_text(json.dumps({"status": "PASS", "checks": audits,
        "all_test_records_plotted": ids.tolist(), "primary_preview_selected_by_id_not_score": "D04",
        "frozen_predictions_unchanged": True, "source_curves_csv_verified": True}, indent=2), encoding="utf-8")
    print(brief_table.to_string(index=False))
    print("PASS: report, 3 figures, numeric source readback and final PDF audits")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--qa-scripts", type=Path, required=True)
    args = parser.parse_args()
    run(args.output.resolve(), args.qa_scripts.resolve())
