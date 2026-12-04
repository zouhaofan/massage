"""Publish named incremental ablations from verified, frozen metric records."""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
from html.parser import HTMLParser
import json
import math
from pathlib import Path
import shutil
import statistics


MAIN = ["gmr_bpnn_dmp", "gmr_kmp", "joint_waveform_gmr_bpnn_dmp", "joint_waveform_gmr_kmp"]
STAGES = ["gmr_kmp", "joint_force_slope_gmr_kmp", "joint_output_gmr_kmp", "joint_waveform_gmr_kmp"]
NAMES = {
    "gmr_bpnn_dmp": "GMR+BPNN-DMP",
    "gmr_kmp": "GMR+KMP",
    "joint_waveform_gmr_bpnn_dmp": "FSR-DMP",
    "joint_waveform_gmr_kmp": "FSR-KMP",
    "joint_force_slope_gmr_kmp": "GMR+KMP + 联合建模",
    "joint_output_gmr_kmp": "FSR-KMP（不加波形损失）",
}
FLAGS = {g: [int(i >= j) for j in (1, 2, 3)] for i, g in enumerate(STAGES)}
METRICS = [("rmse_N", "RMSE/N ↓"), ("central_r", "中段相关性 ↑"), ("f1", "峰谷 F1 ↑")]
MODULES = [
    ("联合建模", "不仅学习多大力，还学习力正在怎样增加或减小。",
     "GMM/GMR 联合建模力度和归一化时间变化率；KMP 使用导数核，使力度与变化率来自同一函数。"),
    ("直接拟合", "检查最终输出与医生曲线的差距，再修正最终输出。",
     "在联合参考基础上增加核基函数修正，以示教力度和变化率监督最终曲线；这一步也增加了模型自由度。"),
    ("波形损失", "除逐点差距外，再约束整条曲线的形状和起伏出现的时间。",
     "在直接拟合目标上加入 Soft-DTW divergence 形状项与期望匹配路径时间项；两项作为一个模块共同加入。"),
]


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def table(rows):
    keys = list(rows[0])
    header = "".join(f"<th scope='col'>{html.escape(k)}</th>" for k in keys)
    body = "".join("<tr>" + "".join(f"<td>{html.escape(str(row[k]))}</td>" for k in keys) + "</tr>" for row in rows)
    return f"<div class='table-scroll'><table><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table></div>"


def md_table(rows):
    keys = list(rows[0])
    return "\n".join(["| " + " | ".join(keys) + " |", "|" + "|".join(["---"] * len(keys)) + "|"] +
                     ["| " + " | ".join(str(row[k]) for k in keys) + " |" for row in rows])


def run(source, out):
    if out.exists():
        raise ValueError("Use a new directory; existing reports must be preserved")
    exports = source.parent
    code = Path(__file__).resolve().parent
    files = [source / n for n in ("summary_metrics.csv", "scores_per_record.csv", "metric_protocol.json", "qa/verification.json")]
    files += [exports / "point15_fixed_template_shape_2026-09-09" / n for n in
              ("selected_parameters.json", "models/frozen_predictions.json")]
    files += [code / n for n in ("run_experiment.py", "wave_math.py", "four_method_models.py")]
    hashes = {str(p): digest(p) for p in files}
    assert json.loads(files[3].read_text(encoding="utf-8"))["status"] == "PASS"
    summary, per_record = read_csv(files[0]), read_csv(files[1])
    indexed = {(r["evaluation_axis"], r["group"]): r for r in summary}
    groups = list(dict.fromkeys(MAIN + STAGES))
    checks = 0
    for axis in ("registered_shape", "raw_time"):
        for group in groups:
            rows = [r for r in per_record if r["evaluation_axis"] == axis and r["group"] == group]
            assert {r["sample_id"] for r in rows} == {"D04", "D11", "D20"} and len(rows) == 3
            for field, _ in METRICS:
                values = [float(r[field]) for r in rows]
                for suffix, value in (("mean", statistics.mean(values)), ("sd", statistics.stdev(values))):
                    assert math.isclose(value, float(indexed[axis, group][field + "_" + suffix]), abs_tol=1e-12)
                    checks += 1

    def display(sequence, axis="registered_shape", modules=False, sd=False):
        result = []
        for group in sequence:
            item = indexed[axis, group]
            row = {"方法": NAMES[group]}
            if modules:
                row.update({name: "有" if flag else "无" for (name, *_), flag in zip(MODULES, FLAGS[group])})
            for field, label in METRICS:
                value = f"{float(item[field + '_mean']):.3f}"
                if sd:
                    value += f" ± {float(item[field + '_sd']):.3f}"
                row[label] = value
            result.append(row)
        return result

    main = display(MAIN)
    ablation = display(STAGES, modules=True)
    deviations = display(STAGES, sd=True)
    raw_time = display(STAGES, axis="raw_time")
    diagnostics = []
    for group in STAGES:
        item = indexed["registered_shape", group]
        diagnostics.append({"方法": NAMES[group], "匹配": item["matched_events_total"],
                            "漏掉": item["missed_events_total"], "额外": item["extra_events_total"],
                            "已匹配峰谷幅值MAE/N": f"{float(item['extrema_mae_N_mean']):.3f}"})
    naming = {
        "status": "项目暂定简称；不主张该缩写独占或方法已经证明具有创新性",
        "acronym": "FSR", "english": "Force-Slope Reconstruction", "chinese": "力度与变化率联合重建",
        "meaning": "重建的是按压力参考曲线，不是学习位移或恢复真实接触力传感器读数。",
        "methods": {g: {"short_name": NAMES[g], "original_name": indexed["registered_shape", g]["method"]} for g in groups},
        "FSR-KMP": "联合力度-变化率 GMM/GMR -> 导数核 KMP -> 最终输出拟合 + 形状与时间损失",
        "FSR-DMP": "联合力度-变化率 GMM/GMR -> BPNN-DMP；在 DMP 最终输出上优化力度、变化率及形状与时间损失",
        "DMP_boundary": "简称未删去 GMR 或 BPNN；没有在 DMP 后面添加独立自由修正曲线。DMP 中间模块对照尚缺。",
    }
    for folder in (out, out / "qa", out / "reproduce"):
        folder.mkdir(parents=True, exist_ok=True)
    for name, rows in (("main_comparison.csv", main), ("ablation_comparison.csv", ablation),
                       ("ablation_mean_sd.csv", deviations), ("raw_time_ablation.csv", raw_time),
                       ("ablation_diagnostics.csv", diagnostics)):
        write_csv(out / name, rows)
    renamed = [{**r, "method": NAMES[r["group"]]} for r in summary if r["group"] in groups]
    write_csv(out / "summary_metrics.csv", renamed)
    write_csv(out / "scores_per_record.csv", [{**r, "method": NAMES[r["group"]]} for r in per_record if r["group"] in groups])
    save_json(out / "method_names.json", naming)
    save_json(out / "input_hashes.json", hashes)
    shutil.copy2(source / "metric_protocol.json", out / "metric_protocol.json")
    shutil.copy2(Path(__file__), out / "reproduce" / Path(__file__).name)

    condition = ("沿用 15 条真实点筋记录：9 条训练、3 条验证选参，按原流程合并 12 条重拟合后测试 D04、D11、D20。"
                 "2 Hz 滤波、201 点归一化、仅由训练 9 条确定 D17 对齐模板。本次只核对已有结果并更新名称，没有新增训练或选参。")
    metrics = ("只使用同一套三项主指标：整段 RMSE；25%～85% 中段相关性；峰谷 F1（显著度 ≥1 N、同类间隔 ≥8%、同类匹配 ±5 个百分点）。"
               "主表为 3 条测试记录各自指标的均值，标准差见展开表；3 条记录不是 3 名受试者。")
    limits = ("这是逐步添加模块的增量消融，不是完整模型逐个去掉模块的全套单因素消融。"
              "联合建模步骤同时改变核表示及验证所选参数，直接拟合步骤增加核修正自由度，不能把变化全归因于某个单一理论机制。"
              "所有评分沿用完整测试曲线映射到固定模板后的离线目标，不是在线预测、新盲测或真机验证。")
    conclusions = [
        "加入联合建模：RMSE 从 2.054 降到 1.871，相关性从 0.678 升到 0.735，峰谷 F1 从 0.269 升到 0.465。三项均改善。",
        "再加入直接拟合：RMSE 降到 1.503，相关性升到 0.768，峰谷 F1 升到 0.627。三项进一步改善。",
        "再加入波形损失：RMSE 为 1.516，相关性为 0.756，峰谷 F1 仍为 0.627。本次结果没有显示第三个模块的额外收益，不能宣称三个模块都有效。",
        "FSR-DMP 目前只有基线与完整改进版本的对照，中间两级结果缺失。因此本页不能证明这三个模块在 DMP 路线上各自有效。",
    ]
    module_rows = [{"模块": a, "通俗解释": b, "实际实现": c} for a, b, c in MODULES]
    name_intro = ("FSR = Force-Slope Reconstruction，中文为“力度与变化率联合重建”。"
                  "FSR-KMP 和 FSR-DMP 分别对应原来的两条完整改进方法；名称缩短，不代表删去 GMR 或 BPNN。"
                  "这是项目暂定简称，命名本身不构成创新性证明。")
    bp_structure = ("FSR-DMP 保留 GMR 和 BPNN-DMP，在 DMP 输出端计算损失并调整网络参数；"
                    "FSR-KMP 保留 GMR 和导数核 KMP，并允许附加核修正。两者不是完全相同的参数化结构。")
    body = ["<h1>FSR：模块消融结果</h1><p class='meta'>2026-09-10 · 沿用统一指标 · 已有冻结结果，不新增训练</p>",
            "<p>" + name_intro + "</p>", "<section id='main'><h2>四组对比：只缩短名称，数值不变</h2>", table(main), "</section>",
            "<section id='ablation'><h2>KMP 路线：逐步加入三个模块</h2>",
            "<p>从上往下，每一行增加一个模块。这里只显示三项指标，不新增评分口径。</p>", table(ablation),
            "<p class='note'>表内为三条测试记录的均值；“不加波形损失”仍然包含力度与变化率的逐点拟合损失。</p></section>",
            "<h2>这三个模块分别做什么</h2>", table(module_rows), "<p>" + bp_structure + "</p>",
            "<h2>结果说明</h2><ol>"] + ["<li>" + c + "</li>" for c in conclusions] + ["</ol>",
            "<p class='boundary'>现有证据支持继续研究“联合建模 + 最终输出拟合”；波形损失暂列为待验证模块。"
            "不依据这次测试结果重新选参，也不把测试集上较好版本写成已经完成独立验证的新主方案。</p>",
            "<details><summary>均值 ± 标准差：同样三个指标</summary>", table(deviations), "</details>",
            "<details><summary>保留诊断：峰谷数量和幅值误差</summary><p>幅值误差只针对已匹配事件；匹配对象不同，不能单独排名。"
            "数量是三条记录合计，F1 是逐条计算后取平均。</p>", table(diagnostics), "</details>",
            "<details><summary>未局部对齐的时间域补充结果</summary><p>同一模型输出，与原归一化时间曲线比较，不重新拟合或逆变换输出。</p>",
            table(raw_time), "</details>", "<h2>条件与证据边界</h2><p>" + condition + "</p><p>" + metrics + "</p><p>" + limits + "</p>",
            "<p>当前只是 1 名受试者的数据、3 条测试记录的描述性比较，不报告显著性或临床达标结论。</p>"]
    artifacts = ["REPORT.md", "main_comparison.csv", "ablation_comparison.csv", "ablation_mean_sd.csv", "scores_per_record.csv",
                 "method_names.json", "metric_protocol.json", "qa/verification.json"]
    body += ["<h2>下载与复核</h2><ul>"] + [f"<li><a href='{n}'>{n}</a></li>" for n in artifacts] + [
        f"<li><a href='../{source.name}/RESULTS.html'>原统一指标报告（保留原图与诊断）</a></li></ul>"]
    css = """
    *{box-sizing:border-box}body{font-family:'Microsoft YaHei','Segoe UI',sans-serif;color:#202328;background:#fff;
    max-width:1100px;margin:32px auto;padding:0 28px 40px;line-height:1.65;letter-spacing:0}
    h1{font-size:26px;margin-bottom:6px}h2{font-size:19px;margin-top:30px}p,li{font-size:14px}.meta,.note{color:#666}
    .table-scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:14px;table-layout:fixed}
    th,td{text-align:left;padding:14px 12px;border-bottom:1px solid #e5e7eb;vertical-align:middle;overflow-wrap:anywhere}
    th{font-weight:600;border-bottom:1px solid #ccd2d9;background:white}td:not(:first-child){font-variant-numeric:tabular-nums}
    #main th:first-child{width:52%}#ablation th:first-child{width:31%}#ablation table{min-width:760px}
    #ablation th:nth-child(2),#ablation th:nth-child(3),#ablation th:nth-child(4){width:10%}
    .boundary{border-left:3px solid #167d8d;padding-left:16px}summary{font-size:15px;font-weight:600;cursor:pointer;padding:12px 0}
    details{border-top:1px solid #e5e7eb;margin-top:12px}a{color:#146d87}li{margin:8px 0}
    @media(max-width:600px){body{margin:18px auto;padding:0 16px 28px}h1{font-size:23px}th,td{padding:10px 7px}}
    """
    page = "<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
    page += "<title>FSR 模块消融：统一三指标</title><style>" + css + "</style></head><body>" + "\n".join(body) + "</body></html>"
    (out / "RESULTS.html").write_text(page, encoding="utf-8")
    md = ["---", "title: FSR 方法命名与模块增量消融", "date: 2026-09-10", "retrained: false", "new_blind_test: false", "---", "",
          "# FSR 方法命名与模块增量消融", "", name_intro, "", bp_structure, "", "## 四组主结果", "", md_table(main),
          "", "## 逐步添加模块的消融", "", md_table(ablation), "", "## 模块含义", "", md_table(module_rows),
          "", "## 解释", ""] + [f"{i}. {c}" for i, c in enumerate(conclusions, 1)] + [
          "", "## 条件与边界", "", condition, "", metrics, "", limits, "",
          "不把较好测试结果用作重新调参依据；附加损失的负面结果保留。", "", "## 均值与样本标准差", "", md_table(deviations),
          "", "## 幅值诊断", "", "仅匹配部分幅值误差必须结合漏检及额外峰谷解读。", "", md_table(diagnostics),
          "", "## 未局部对齐补充", "", md_table(raw_time), "", "## 实现定位", "",
          f"- [联合参考与原始选参]({(code / 'run_experiment.py').as_posix()}:71)",
          f"- [导数核与最终输出优化]({(code / 'wave_math.py').as_posix()}:132)",
          f"- [DMP 输出端优化]({(code / 'four_method_models.py').as_posix()}:121)",
          "", "旧方法标识仅用于源文件核对，不在结果表用字母代替方法名称。", ""]
    (out / "REPORT.md").write_text("\n".join(md), encoding="utf-8")
    # Validate the new presentation against the already-verified numerical source.
    links = []
    class LinkParser(HTMLParser):
        def handle_starttag(self, tag, attrs):
            links.extend(v for k, v in attrs if k in ("href", "src"))
    LinkParser().feed(page)
    for value in links:
        if value != "qa/verification.json":
            assert (out / value).is_file(), value
    assert all(digest(Path(p)) == expected for p, expected in hashes.items())
    assert "LWR" not in page and "D0_output" not in page
    assert digest(out / "metric_protocol.json") == digest(source / "metric_protocol.json")
    save_json(out / "qa/verification.json", {"status": "PASS", "summary_values_independently_checked": checks,
        "metrics_unchanged": True, "source_hashes_unchanged": True, "models_refitted": False,
        "parameters_changed": False, "hardware_used": False, "stage_rows": len(ablation), "main_rows": len(main),
        "same_test_ids_all_methods": ["D04", "D11", "D20"], "html_links_checked": len(links),
        "design": "reused incremental ablations, not full leave-one-module-out ablations",
        "bpnn_dmp_intermediate_ablations_available": False})
    print(md_table(ablation))
    print(f"PASS: {checks} numeric summary checks; {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.source.resolve(), args.output.resolve())
