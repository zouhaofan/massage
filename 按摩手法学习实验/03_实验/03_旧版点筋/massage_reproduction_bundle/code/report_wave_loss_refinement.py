"""Report a completed, frozen loss-refinement run without changing selection."""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import statistics
import shutil

from report_fsr_ablation import digest, read_csv, write_csv, save_json, table, md_table
import json


NAMES = {
    "gmr_kmp": "原始 GMR+KMP",
    "no_extra_loss": "FSR-KMP（不加额外波形损失）",
    "original_wave_loss": "FSR-KMP（原波形损失）",
    "weak_original": "FSR-KMP（降低原损失权重）",
    "fixed_time_local": "FSR-KMP（固定时间局部波形约束）",
}
METRICS = (("rmse_N", "RMSE/N ↓"), ("central_r", "中段相关性 ↑"), ("f1", "峰谷 F1 ↑"))


def run(out):
    def read(name):
        return json.loads((out / name).read_text(encoding="utf-8"))

    assert read("evaluation_manifest.json")["status"] == "PASS"
    paths = [out / p for p in ("selection.json", "models/frozen_predictions.json", "summary_metrics.csv", "scores_per_record.csv",
                              "training_loss_diagnostics.csv", "validation_search.csv", "old_validation_unified_metrics.csv", "PROTOCOL.md")]
    hashes = {str(p): digest(p) for p in paths}
    rows, per_record = read_csv(paths[2]), read_csv(paths[3])
    selected = read("selection.json")
    indexed = {(r["evaluation_axis"], r["group"]): r for r in rows}
    checks = 0
    for row in rows:
        block = [r for r in per_record if (r["evaluation_axis"], r["group"]) == (row["evaluation_axis"], row["group"])]
        assert len(block) == 3 and {r["sample_id"] for r in block} == {"D04", "D11", "D20"}
        for key, _ in METRICS:
            values = [float(r[key]) for r in block]
            assert math.isclose(statistics.mean(values), float(row[key + "_mean"]), abs_tol=1e-12)
            assert math.isclose(statistics.stdev(values), float(row[key + "_sd"]), abs_tol=1e-12)
            checks += 2

    def summary(axis="registered_shape", sd=False):
        result = []
        for key, name in NAMES.items():
            item = indexed[axis, key]
            row = {"方法": name}
            for field, title in METRICS:
                value = f"{float(item[field + '_mean']):.3f}"
                if sd:
                    value += f" ± {float(item[field + '_sd']):.3f}"
                row[title] = value
            result.append(row)
        return result

    main, deviations, raw = summary(), summary(sd=True), summary(axis="raw_time")
    validation = []
    for row in read_csv(out / "old_validation_unified_metrics.csv"):
        validation.append({"配置": NAMES[row["variant"]], **{label: f"{float(row[k]):.6f}" for k, label in METRICS}})
    for family, item in selected["selected"].items():
        validation.append({"配置": NAMES[family] + f"（权重 {item['weight']:g}）",
                           **{label: f"{float(item[k]):.6f}" for k, label in METRICS}})
    diagnostics = []
    for group, name in NAMES.items():
        item = indexed["registered_shape", group]
        diagnostics.append({"配置": name, "匹配": item["matched_events_total"], "漏掉": item["missed_events_total"],
                            "额外": item["extra_events_total"], "已匹配峰谷幅值MAE/N": f"{float(item['extrema_mae_N_mean']):.3f}"})
    source_diag = read_csv(out / "training_loss_diagnostics.csv")
    loss_rows = []
    for k, label in (("force_fit", "训练力度拟合项"), ("slope_fit", "训练变化率拟合项"),
                     ("shape", "形状损失项"), ("timing", "时间匹配损失项")):
        a, b = float(source_diag[0][k]), float(source_diag[1][k])
        loss_rows.append({"分量（不是新增评价指标）": label, "无额外损失": f"{a:.6f}",
                          "原波形损失": f"{b:.6f}", "相对变化": f"{100 * (b / a - 1):+.2f}%"})
    for name, values in (("main_comparison.csv", main), ("comparison_mean_sd.csv", deviations),
                         ("raw_time_comparison.csv", raw), ("selected_validation_comparison.csv", validation),
                         ("diagnostic_comparison.csv", diagnostics), ("loss_component_comparison.csv", loss_rows)):
        write_csv(out / name, values)

    diagnosis = [
        "下降不是很大：原波形损失使测试 RMSE 从 1.502951 N 增至 1.515586 N，约增加 0.84%；峰谷 F1 没有改变。不能把它解释成模型完全学坏。",
        "训练目标发生了折衷：加入原波形损失后，时间匹配损失下降 13.15%，但训练力度拟合项增加 1.76%，变化率拟合项增加 5.54%。优化器更满足了附加目标，却牺牲了部分原有拟合目标。",
        "旧选参口径不同：旧程序综合整段 RMSE、最高力值误差和整段相关性选权重，并非目前的中段相关性与峰谷 F1。旧完整方案验证峰谷 F1 为 0.910714，反而低于零额外损失版本的 0.916667。",
        "重复时间匹配可能不适合本轮任务：训练目标已经按 D17 做过局部对齐，原损失仍容许 10% 带宽内的软对应；降低这一损失并不等价于提升当前固定时间下的指标。这是实现层面的合理解释，不是已被单独隔离证明的唯一原因。",
        "没有发现明显数值错误：17 项现有及新增数学测试通过。原完整方案中，附加项梯度与基础拟合项梯度几乎相反、合梯度很小，支持已收敛到一个折衷解；这不等于证明求到了全局最优。",
    ]
    changes = [
        "尝试一：只降低原损失权重。固定候选为 0.01、0.05、0.25、1；验证集选出 1，原完整方案是 4。形状与时间项的形式不变。",
        "尝试二：固定时间局部波形约束。先在训练损失中提取局部起伏，再比较同一时刻的起伏差距；不重新移动对应时刻。固定候选为 0.01、0.05、0.25、1、4，验证集选出 4。两类损失的归一化不同，不能仅比较权重数值大小。",
        "这种局部起伏提取只用于定义训练损失，没有修改2 Hz滤波、时间归一化、D17配准或评价目标。主指标仍是原来的三项。",
        "两类都包含原零额外损失回退。只接受验证集三指标均不退步的候选，再按验证RMSE选优。选完后先冻结，才读取本轮测试目标；本次没有根据测试结果追加候选。",
    ]
    conclusion = [
        "降低权重后，RMSE 变为 1.507 N、中段相关性 0.764，减轻了原损失的退步，但没有超过零额外损失版本。",
        "固定时间局部波形约束的 RMSE 为 1.501 N，比原完整方案低约 0.96%；中段相关性为 0.764，较原完整方案有所恢复；峰谷 F1 仍为 0.627。",
        "与零额外损失版本相比，新约束的 RMSE 仅降低约 0.12%，中段相关性反而略低，峰谷数量没有改善。因此只是部分指标的小幅修正，不是第三模块全面有效的证据。",
        "验证集选出的补充候选是固定时间局部波形约束，本页不因测试结果改选。原FSR-KMP定义与消融报告保持不变，新版本仅作为补充候选。",
        "后续要在新采集且未参与调试的记录上检验；若仍无稳定收益，可以保留“联合建模 + 最终输出拟合”，不强行把附加损失当作有效创新。",
    ]
    boundaries = ("本次继续使用原15条真实记录和9/3/3划分，训练9确定D17模板，验证3选参，随后重拟合12条。"
                  "测试是D04、D11、D20三条记录的离线固定模板配准后评价，不是3名受试者。"
                  "这是看过旧测试结果后提出的探索性补充，不是新的独立盲测；不作显著性或临床有效性结论。"
                  "本轮只检查KMP路线，没有改DMP模型。")
    md = ["---", "title: FSR-KMP 波形损失诊断与补充实验", "date: 2026-09-10", "new_blind_test: false",
          "new_fit: output_loss_only", "hardware_used: false", "---", "", "# 波形损失诊断与补充实验", "",
          "## 为什么会退步", ""] + [f"{i}. {p}" for i, p in enumerate(diagnosis, 1)] + [
          "", "## 做了什么改动", ""] + [f"{i}. {p}" for i, p in enumerate(changes, 1)] + [
          "", "## 同三指标测试结果", "", md_table(main), "", "表内为3条记录均值。", "",
          "## 结论", ""] + [f"{i}. {p}" for i, p in enumerate(conclusion, 1)] + [
          "", "## 条件边界", "", boundaries, "", "## 验证集选参", "", md_table(validation),
          "", "## 训练目标诊断", "", md_table(loss_rows), "", "## 均值与样本标准差", "", md_table(deviations),
          "", "## 峰谷幅值与数量诊断", "", "幅值MAE只针对已匹配事件，应与事件数共同阅读。", "", md_table(diagnostics),
          "", "## 原归一化时间补充", "", md_table(raw), "", "详见同目录PROTOCOL.md、selection.json、validation_search.csv及两阶段manifest。", ""]
    (out / "REPORT.md").write_text("\n".join(md), encoding="utf-8")
    body = ["<h1>波形损失：为什么退步，怎样修正</h1><p class='meta'>2026-09-10 · KMP路线补充实验 · 固定三指标</p>",
            "<h2>同条件测试结果</h2><p>三条测试记录的均值；原基线和原FSR结果保持不变。新版本是补充候选。</p>",
            "<section id='main'>", table(main), "</section>", "<h2>为什么加入损失反而退步</h2><ol>"]
    body += ["<li>" + p + "</li>" for p in diagnosis] + ["</ol><h2>本轮两组尝试</h2><ol>"]
    body += ["<li>" + p + "</li>" for p in changes] + ["</ol><h2>结论</h2><ol>"]
    body += ["<li>" + p + "</li>" for p in conclusion] + ["</ol>"]
    for title, values in (("验证集选参：不是测试分数", validation), ("训练目标分量：只作原因诊断", loss_rows),
                          ("均值 ± 样本标准差", deviations), ("峰谷数量与条件幅值误差", diagnostics),
                          ("未局部对齐的补充结果", raw)):
        body += ["<details><summary>" + title + "</summary>", table(values), "</details>"]
    body += ["<h2>评价边界</h2><p>" + boundaries + "</p><h2>复核文件</h2><ul>"]
    artifacts = ["REPORT.md", "PROTOCOL.md", "main_comparison.csv", "comparison_mean_sd.csv", "validation_search.csv",
                 "selection.json", "fit_manifest.json", "evaluation_manifest.json", "qa/report_verification.json"]
    body += [f"<li><a href='{p}'>{p}</a></li>" for p in artifacts]
    body += ["<li><a href='../point15_fsr_ablation_2026-09-10/RESULTS.html'>原FSR消融报告</a></li></ul>"]
    css = """
    *{box-sizing:border-box}body{font-family:'Microsoft YaHei','Segoe UI',sans-serif;letter-spacing:0;color:#202328;
    max-width:1100px;margin:32px auto;padding:0 28px 40px;line-height:1.7;background:white}h1{font-size:26px}h2{font-size:19px;margin-top:30px}
    p,li{font-size:14px}.meta{color:#666}.table-scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;table-layout:fixed;font-size:14px}
    th,td{text-align:left;padding:14px 12px;border-bottom:1px solid #e5e7eb;overflow-wrap:anywhere}th{font-weight:600;border-bottom-color:#ccd2d9}
    th:first-child{width:52%}td:not(:first-child){font-variant-numeric:tabular-nums}li{margin:9px 0}
    summary{font-weight:600;font-size:15px;cursor:pointer;padding:12px 0}details{border-top:1px solid #e5e7eb;margin-top:14px}a{color:#146d87}
    @media(max-width:600px){body{padding:0 16px 24px}h1{font-size:23px}th,td{padding:10px 7px}}
    """
    page = "<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
    page += "<title>波形损失诊断与补充实验</title><style>" + css + "</style></head><body>" + "\n".join(body) + "</body></html>"
    (out / "RESULTS.html").write_text(page, encoding="utf-8")
    assert "LWR" not in page and "D0_output" not in page
    for p in artifacts:
        if p != "qa/report_verification.json":
            assert (out / p).is_file()
    assert all(digest(Path(p)) == value for p, value in hashes.items())
    save_json(out / "qa/report_verification.json", {"status": "PASS", "numeric_checks": checks,
              "selection_and_model_hashes_unchanged": True, "test_used_for_reselection": False,
              "new_candidates_after_test": False, "source_curves_modified": False})
    shutil.copy2(Path(__file__), out / "reproduce" / Path(__file__).name)
    print(md_table(main))
    print(f"PASS: {checks} independent numeric checks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output.resolve())
