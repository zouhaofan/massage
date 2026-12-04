"""Publish the active two-module FSR comparison and both staged ablations."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shutil
import statistics

from report_fsr_ablation import digest, read_csv, write_csv, save_json, table, md_table


MAIN = ["gmr_bpnn_dmp", "gmr_kmp", "fsr_dmp_two_module", "fsr_kmp_two_module"]
KMP = ["gmr_kmp", "joint_gmr_derivative_kmp", "fsr_kmp_two_module"]
DMP = ["gmr_bpnn_dmp", "joint_gmr_bpnn_dmp", "fsr_dmp_two_module"]
NAMES = {"gmr_bpnn_dmp": "GMR+BPNN-DMP", "gmr_kmp": "GMR+KMP", "fsr_dmp_two_module": "FSR-DMP",
         "fsr_kmp_two_module": "FSR-KMP", "joint_gmr_derivative_kmp": "GMR+KMP + 联合建模",
         "joint_gmr_bpnn_dmp": "GMR+BPNN-DMP + 联合建模"}
METRICS = (("rmse_N", "RMSE/N ↓"), ("central_r", "中段相关性 ↑"), ("f1", "峰谷 F1 ↑"))


def run(out):
    def read(name):
        return json.loads((out / name).read_text(encoding="utf-8"))

    assert read("evaluation_manifest.json")["status"] == "PASS"
    tracked = [out / n for n in ("summary_metrics.csv", "scores_per_record.csv", "models/frozen_predictions.json",
                                "fixed_parameters.json", "fit_manifest.json", "evaluation_manifest.json", "PROTOCOL.md")]
    hashes = {str(p): digest(p) for p in tracked}
    summary, records = read_csv(tracked[0]), read_csv(tracked[1])
    indexed = {(r["evaluation_axis"], r["group"]): r for r in summary}
    checked = 0
    for row in summary:
        values = [r for r in records if (r["evaluation_axis"], r["group"]) == (row["evaluation_axis"], row["group"])]
        assert len(values) == 3 and {r["sample_id"] for r in values} == {"D04", "D11", "D20"}
        for k, _ in METRICS:
            scores = [float(r[k]) for r in values]
            assert math.isclose(statistics.mean(scores), float(row[k + "_mean"]), abs_tol=1e-12)
            assert math.isclose(statistics.stdev(scores), float(row[k + "_sd"]), abs_tol=1e-12)
            checked += 2

    def frame(groups, modules=False, sd=False, axis="registered_shape"):
        result = []
        for i, group in enumerate(groups):
            item = indexed[axis, group]
            row = {"方法": NAMES[group]}
            if modules:
                row.update({"联合建模": "有" if i >= 1 else "无", "最终输出拟合": "有" if i >= 2 else "无"})
            for k, label in METRICS:
                value = f"{float(item[k + '_mean']):.3f}"
                if sd:
                    value += f" ± {float(item[k + '_sd']):.3f}"
                row[label] = value
            result.append(row)
        return result

    main, kmp, dmp = frame(MAIN), frame(KMP, True), frame(DMP, True)
    raw = frame(MAIN, axis="raw_time")
    all_groups = list(dict.fromkeys(MAIN + KMP + DMP))
    deviations = frame(all_groups, sd=True)
    diagnostics = []
    for group in all_groups:
        item = indexed["registered_shape", group]
        diagnostics.append({"方法": NAMES[group], "匹配": item["matched_events_total"], "漏掉": item["missed_events_total"],
                            "额外": item["extra_events_total"], "已匹配峰谷幅值MAE/N": f"{float(item['extrema_mae_N_mean']):.3f}"})
    for name, rows in (("main_comparison.csv", main), ("kmp_ablation.csv", kmp), ("dmp_ablation.csv", dmp),
                       ("all_mean_sd.csv", deviations), ("raw_time_comparison.csv", raw), ("diagnostic_comparison.csv", diagnostics)):
        write_csv(out / name, rows)
    save_json(out / "method_names.json", {"version": "fsr-v2-two-module", "FSR": "Force-Slope Reconstruction",
        "chinese": "力度与变化率联合重建", "names": NAMES,
        "FSR-KMP": "联合力度-变化率 GMM/GMR -> 导数核KMP -> 最终输出的力度、变化率拟合和参数正则",
        "FSR-DMP": "联合力度-变化率 GMM/GMR -> BPNN-DMP -> 通过调整网络参数拟合最终输出的力度、变化率",
        "excluded": ["Soft-DTW shape loss", "expected-path timing loss", "fixed-time local waveform constraint"],
        "historical_three_module_alias": "FSR v1; preserved, not relabelled as v2"})

    intro = ("当前主方案正式调整为两个模块：①力度与变化率联合建模；②最终输出拟合。"
             "附加形状损失、时间匹配损失以及后续固定时间局部波形约束均不纳入。"
             "本页 FSR-KMP、FSR-DMP 指 v2 两模块版本，旧三模块报告作为历史 v1 保留。")
    names = ("FSR = Force-Slope Reconstruction，力度与变化率联合重建。简称没有删去 GMR 或 BPNN；"
             "“无联合建模”只表示没有新增的力与变化率联合模块，不表示原基线没有训练。")
    conditions = ("15条真实点筋记录，9条训练、3条验证选参、按原流程重拟合12条非测试记录；测试 D04、D11、D20。"
                  "2 Hz滤波、201点归一化、训练9确定的D17模板及原有配准全部不变。"
                  "表中是3条测试记录分别评分后的均值，不是3名受试者。")
    metrics = ("评价保持统一：整段 RMSE；25%～85% 中段相关性；原规则峰谷 F1（显著度≥1 N、同类间隔≥8%、同类匹配±5个百分点）。"
               "没有新增主指标。标准差和峰谷幅值诊断保留在展开表及CSV中。")
    explanation = [
        "KMP路线：加上联合建模后，三个指标均改善；再加入最终输出拟合后，三项继续改善。当前FSR-KMP为1.503 N、0.768、0.627。",
        "DMP路线：联合建模中间版本的峰谷F1提高，但RMSE和中段相关性下降；再加入最终输出拟合后，RMSE从2.111降至1.888 N，相关性从0.591小幅变为0.593，但F1从0.488降至0.405。不能把两个模块都写成在DMP上全面改善。",
        "四组主比较中，FSR-KMP在当前三项均值上最好。FSR-DMP相对其原基线改善RMSE与峰谷F1，但中段相关性仍低于原基线。",
        "DMP中间行是原联合参考初始化器的重建结果，未针对这个中间版本单独调参。因此它是初始化器对照，不代表联合建模所能达到的最优效果。",
    ]
    fitting = ("KMP基线、中间版本和两模块版本全部复用原冻结输出；DMP原基线也复用。"
               "本次补跑DMP两模块输出优化，并从已存初始化器重建联合建模中间级。"
               "GMR分量6、隐藏单元4、ridge=0.01与原完整DMP配置相同，不重新搜索参数；仅移除附加波形项。"
               "训练9在168步收敛、重拟合12在198步收敛，均未触及预先设置的2000步上限。"
               "单元测试确认新目标函数不调用被移除的形状或时间计算。")
    boundary = ("本页是逐步添加模块的增量消融，并非每一行都固定相同表示和所有超参数的完整单因素实验。"
                "两条路线的最终输出参数化不同：KMP可加核修正，DMP通过网络参数调整且最终输出仍受DMP约束。"
                "模型冻结后才读本次测试数组，但删模块决定已参考旧测试结果，因此不是新的盲测。"
                "主表为完整测试曲线参与离线配准后的形状评价，不是在线预测、真机验证或临床结论。")
    md = ["---", "title: FSR 两模块主方案对比与消融", "version: fsr-v2-two-module", "date: 2026-09-10",
          "third_module_enabled: false", "new_blind_test: false", "---", "", "# FSR 两模块：对比与消融", "", intro, "", names,
          "", "## 四组主比较", "", md_table(main), "", conditions, "", metrics,
          "", "## KMP 路线消融", "", md_table(kmp), "", "## DMP 路线消融", "", md_table(dmp),
          "", "## 如何解读", ""] + [f"{i}. {text}" for i, text in enumerate(explanation, 1)] + [
          "", "## 复用和补跑范围", "", fitting, "", "## 证据边界", "", boundary,
          "", "## 均值与样本标准差", "", md_table(deviations), "", "## 峰谷诊断", "",
          "条件幅值误差仅针对已匹配部分，须结合漏掉和额外峰谷阅读，不能单独排名。", "", md_table(diagnostics),
          "", "## 原归一化时间补充", "", md_table(raw), ""]
    (out / "REPORT.md").write_text("\n".join(md), encoding="utf-8")
    body = ["<h1>FSR 两模块：对比与消融</h1><p class='meta'>2026-09-10 · 当前方案 v2 · 三个评价指标保持不变</p>",
            "<p>" + intro + "</p><p>" + names + "</p>",
            "<section id='main'><h2>四组主比较</h2>", table(main), "</section>",
            "<p>" + conditions + "</p>",
            "<section class='ablation' id='kmp'><h2>KMP：只保留两个模块</h2>", table(kmp), "</section>",
            "<section class='ablation' id='dmp'><h2>DMP：补全两模块对照</h2>", table(dmp), "</section>",
            "<p class='note'>两张消融表都从上到下逐步添加模块；DMP中间行为联合参考初始化器输出。</p>",
            "<h2>结果说明</h2><ol>"] + ["<li>" + p + "</li>" for p in explanation] + ["</ol>",
            "<h2>本次做了什么</h2><p>" + fitting + "</p>"]
    for title, rows in (("均值 ± 样本标准差", deviations), ("保留诊断：峰谷数量与幅值误差", diagnostics),
                        ("未局部对齐：同样三项指标，分开报告", raw)):
        body += ["<details><summary>" + title + "</summary>", table(rows), "</details>"]
    body += ["<h2>指标与证据边界</h2><p>" + metrics + "</p><p>" + boundary + "</p>"]
    artifacts = ["REPORT.md", "PROTOCOL.md", "main_comparison.csv", "kmp_ablation.csv", "dmp_ablation.csv", "all_mean_sd.csv",
                 "scores_per_record.csv", "method_names.json", "fixed_parameters.json", "fit_manifest.json", "evaluation_manifest.json", "qa/report_verification.json"]
    body += ["<h2>文件与复核</h2><ul>"] + [f"<li><a href='{p}'>{p}</a></li>" for p in artifacts] + [
        "<li><a href='../point15_fsr_ablation_2026-09-10/RESULTS.html'>历史三模块报告（v1，不再作为当前主方案）</a></li></ul>"]
    css = """
    *{box-sizing:border-box}body{font-family:'Microsoft YaHei','Segoe UI',sans-serif;letter-spacing:0;color:#202328;background:#fff;
    max-width:1100px;margin:32px auto;padding:0 28px 40px;line-height:1.7}h1{font-size:26px}h2{font-size:19px;margin-top:30px}
    p,li{font-size:14px}.meta,.note{color:#666}.table-scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:14px;table-layout:fixed}
    th,td{text-align:left;padding:14px 12px;border-bottom:1px solid #e5e7eb;overflow-wrap:anywhere}th{border-bottom-color:#ccd2d9}
    td:not(:first-child){font-variant-numeric:tabular-nums}#main th:first-child{width:52%}.ablation table{min-width:730px}
    .ablation th:first-child{width:37%}.ablation th:nth-child(2),.ablation th:nth-child(3){width:12%}
    details{border-top:1px solid #e5e7eb;margin-top:14px}summary{font-size:15px;font-weight:600;cursor:pointer;padding:12px 0}
    a{color:#146d87}li{margin:8px 0}@media(max-width:600px){body{padding:0 16px 28px}h1{font-size:23px}th,td{padding:10px 7px}}
    """
    page = "<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
    page += "<title>FSR 两模块对比与消融</title><style>" + css + "</style></head><body>" + "\n".join(body) + "</body></html>"
    (out / "RESULTS.html").write_text(page, encoding="utf-8")
    assert "LWR" not in page and "D0_output" not in page
    assert all(digest(Path(p)) == s for p, s in hashes.items())
    for p in artifacts:
        if p != "qa/report_verification.json":
            assert (out / p).is_file()
    save_json(out / "qa/report_verification.json", {"status": "PASS", "summary_values_checked": checked,
        "main_methods": 4, "kmp_ablation_rows": 3, "dmp_ablation_rows": 3, "third_module_enabled": False,
        "numerical_files_unchanged": True, "models_and_parameters_unchanged_after_test": True})
    shutil.copy2(Path(__file__), out / "reproduce" / Path(__file__).name)
    print(md_table(main))
    print(md_table(kmp))
    print(md_table(dmp))
    print(f"PASS: {checked} summary checks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output.resolve())
