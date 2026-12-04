"""Re-evaluate frozen force curves with a fixed, compact reporting protocol."""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
from html.parser import HTMLParser
import io
import json
from pathlib import Path
import shutil
import unittest

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

from extrema_metrics import detect_events, event_scores, match_events

HERE = Path(__file__).resolve().parent
MAIN = ["gmr_bpnn_dmp", "gmr_kmp", "joint_waveform_gmr_bpnn_dmp", "joint_waveform_gmr_kmp"]
ABLATION = ["gmr_kmp", "joint_force_slope_gmr_kmp", "joint_output_gmr_kmp", "joint_waveform_gmr_kmp"]
NAMES = {
    "gmr_bpnn_dmp": "GMR+BPNN-DMP 力度曲线学习方法",
    "gmr_kmp": "GMR+KMP 力度曲线学习方法",
    "joint_waveform_gmr_bpnn_dmp": "基于力度与变化率联合建模及波形保持优化的 GMR+BPNN-DMP 方法",
    "joint_waveform_gmr_kmp": "基于力度与变化率联合建模及波形保持优化的 GMR+KMP 方法",
    "joint_force_slope_gmr_kmp": "力度与变化率联合建模的 GMR+KMP 方法",
    "joint_output_gmr_kmp": "力度与变化率联合建模及最终输出直接拟合的 GMR+KMP 方法",
}
OLD = {"gmr_bpnn_dmp": "B_BPNN", "gmr_kmp": "B_KMP",
       "joint_force_slope_gmr_kmp": "C_FD_KMP", "joint_output_gmr_kmp": "D0_output",
       "joint_waveform_gmr_kmp": "D_waveform"}
METRICS = ("rmse_N", "central_r", "f1", "extrema_mae_N", "mae_N", "peak_error_N")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def curve_metrics(prediction, target, t):
    p, y, t = (np.asarray(v, float) for v in (prediction, target, t))
    if p.shape != y.shape or p.shape != t.shape or not np.isfinite([p, y, t]).all():
        raise ValueError("Invalid frozen curve")
    center = (t >= .25) & (t <= .85)
    a, b = p[center]-p[center].mean(), y[center]-y[center].mean()
    denominator = np.linalg.norm(a)*np.linalg.norm(b)
    r = float(a @ b / denominator) if denominator > 1e-10 else float("nan")
    pe, te = detect_events(p, t), detect_events(y, t)
    pairs = match_events(pe, te, 5.0)
    return {"rmse_N": float(np.sqrt(np.mean((p-y)**2))), "central_r": r,
        "mae_N": float(np.mean(abs(p-y))), "peak_error_N": float(abs(p.max()-y.max())),
        **event_scores(pe, te, pairs)}, pe, te, pairs


class MetricTest(unittest.TestCase):
    def setUp(self):
        self.t = np.linspace(0., 1., 201)
        self.y = 20+3*np.sin(6*np.pi*self.t)

    def test_identity(self):
        m, *_ = curve_metrics(self.y, self.y, self.t)
        self.assertEqual(m["rmse_N"], 0.)
        self.assertAlmostEqual(m["central_r"], 1.)
        self.assertAlmostEqual(m["f1"], 1.)

    def test_offset_is_not_hidden_by_correlation(self):
        m, *_ = curve_metrics(self.y+2, self.y, self.t)
        self.assertAlmostEqual(m["rmse_N"], 2.)
        self.assertAlmostEqual(m["central_r"], 1.)
        self.assertAlmostEqual(m["extrema_mae_N"], 2.)

    def test_constant_correlation_undefined(self):
        m, *_ = curve_metrics(np.full(201, 20.), self.y, self.t)
        self.assertTrue(np.isnan(m["central_r"]))
        self.assertEqual(m["f1"], 0.)
        self.assertTrue(np.isnan(m["extrema_mae_N"]))

    def test_middle_window(self):
        p = self.y.copy()
        p[self.t < .25] += 5
        m, *_ = curve_metrics(p, self.y, self.t)
        self.assertGreater(m["rmse_N"], 0)
        self.assertAlmostEqual(m["central_r"], 1.)

    def test_both_eventless_undefined(self):
        m, *_ = curve_metrics(np.ones(201), np.ones(201), self.t)
        self.assertTrue(np.isnan(m["f1"]))

    def test_invalid_data(self):
        y = self.y.copy()
        y[4] = np.nan
        with self.assertRaises(ValueError):
            curve_metrics(y, self.y, self.t)


def inventory(root):
    directories = [d for d in root.iterdir() if d.is_dir() and
        d.name.startswith(("fz_", "force_redesign_", "reference_force_benchmark_", "point15_"))]
    result = []
    for folder in sorted(directories):
        for path in sorted(folder.rglob("*.csv")):
            if path.name not in ("test_metrics.csv", "metrics.csv", "per_record_metrics.csv", "metrics_primary.csv"):
                continue
            with path.open(encoding="utf-8-sig", newline="") as handle:
                reader = csv.reader(handle)
                fields = next(reader)
                count = sum(1 for _ in reader)
            result.append({"path": str(path), "sha256": digest(path), "rows": count, "columns": fields})
    return result


def formatted(summary, groups, axis, diagnostics=False):
    rows = []
    for group in groups:
        item = summary[(summary.group == group) & (summary.evaluation_axis == axis)].iloc[0]
        row = {"方法": NAMES[group]}
        if diagnostics:
            row.update({"匹配数": int(item.matched_events_total), "漏掉数": int(item.missed_events_total),
                "额外数": int(item.extra_events_total), "已匹配峰谷幅值MAE / N": round(item.extrema_mae_N_mean, 3),
                "幅值MAE有效记录数": int(item.extrema_mae_N_n),
                "整段MAE / N": round(item.mae_N_mean, 3), "最高力值误差 / N": round(item.peak_error_N_mean, 3)})
        else:
            for field, label in (("rmse_N", "整段力度RMSE / N ↓"), ("central_r", "中段波形相关性 r ↑"), ("f1", "峰谷匹配F1 ↑")):
                row[label] = f"{item[field+'_mean']:.3f} ± {item[field+'_sd']:.3f}"
        rows.append(row)
    return pd.DataFrame(rows)


def markdown_table(frame):
    return "\n".join(["| "+" | ".join(frame.columns)+" |", "|"+"|".join(["---"]*len(frame.columns))+"|"]+
        ["| "+" | ".join(str(x) for x in row)+" |" for row in frame.itertuples(index=False, name=None)])


def report(out, summary):
    tables = {
        "main_comparison": formatted(summary, MAIN, "registered_shape"),
        "ablation_comparison": formatted(summary, ABLATION, "registered_shape"),
        "raw_time_comparison": formatted(summary, MAIN, "raw_time"),
        "diagnostic_comparison": formatted(summary, MAIN, "registered_shape", True),
        "ablation_diagnostics": formatted(summary, ABLATION, "registered_shape", True),
    }
    for name, frame in tables.items():
        frame.to_csv(out/(name+".csv"), index=False, encoding="utf-8-sig")
    intro = "固定使用整段力度RMSE、中段波形相关性、峰谷匹配F1。仅重算已有冻结输出，未训练新模型，未改变数据、参数、模板或选参规则。"
    definitions = pd.DataFrame([
        {"主指标": "整段力度 RMSE / N ↓", "回答的问题": "力度大小偏差有多大？", "固定范围": "整段201点", "不能单独说明": "局部起伏是否漏掉"},
        {"主指标": "中段波形相关性 r ↑", "回答的问题": "中间的高低走势是否相似？", "固定范围": "归一化时间25%至85%", "不能单独说明": "加减力幅度是否准确"},
        {"主指标": "峰谷匹配 F1 ↑", "回答的问题": "相近位置的峰谷有没有漏掉或多出来？", "固定范围": "整段内部事件，匹配容差±5个百分点", "不能单独说明": "成功匹配的峰谷力度差多少"},
    ])
    condition = "15条真实完整点筋记录，9条训练、3条验证、3条测试；2 Hz滤波、201点归一化；沿用训练集选出的D17固定模板。表内为D04、D11、D20逐条评分后的均值±样本标准差，不是三名受试者，也不是置信区间。"
    events = "峰谷检测沿用显著度≥1 N、同类间隔≥8%时长；同类、近时、顺序一对一配对。F1是三条记录各自F1的平均。下方事件数量则是合计数，不用合计数再算另一种F1。"
    caveat = "主表是离线配准后形状评价，使用完整测试曲线完成固定模板配准，不是在线预测或新数据独立验证。25%至85%只是固定分析窗口，不代表已确认的按摩阶段。三个指标不合成总分，也没有新设定达标阈值。"
    key = ("统一口径后：KMP完整改进版相对其基线三个主指标均改善；BPNN-DMP改进版的RMSE和F1改善，但中段相关性降低。"
           "KMP消融中，不加额外形状与时间损失的版本RMSE和相关性更好、F1相同，仍不能证明该附加损失有效。"
           "峰谷找回更多不等于幅值也更准，附表的条件幅值误差和额外事件不能忽略。")
    md = ["---", "title: 点筋力度曲线统一指标报告", "record_date: 2026-09-10",
          "metric_version: force-waveform-report-v1-2026-09-10", "status: 已完成冻结模型重新评分",
          "retrained: false", "new_blind_test: false", "---", "", "# 点筋力度曲线统一指标报告", "", intro, "",
          "## 固定三个主指标", "", markdown_table(definitions), "", condition, "", events, "", caveat, ""]
    body = ["<h1>点筋力度曲线：统一指标报告</h1><p class='meta'>2026-09-10 · 固定报告口径 v1 · 不重新训练</p>",
            "<p>"+intro+"</p><h2>以后固定看这三个指标</h2>", definitions.to_html(index=False, border=0),
            "<p>"+condition+"</p>"]
    for title, name in (("四种方法：同条件比较", "main_comparison"), ("KMP路线：此前分阶段消融", "ablation_comparison")):
        md += ["## "+title, "", markdown_table(tables[name]), ""]
        body += ["<h2>"+title+"</h2>", "<div class='table-scroll'>"+tables[name].to_html(index=False, border=0)+"</div>"]
    md += ["## 如何解读", "", key, "", "## 配对事件及幅值诊断", "", events, "",
           "条件幅值MAE只计算成功匹配的峰谷，不能据此单独排名。这里只缩减主表，不隐去退步的幅值指标。", "",
           markdown_table(tables["diagnostic_comparison"]), "", markdown_table(tables["ablation_diagnostics"]), "",
           "## 未局部对齐的补充结果", "", "使用同一批冻结输出，与原归一化时间目标比较，不重新训练或逆向变形预测。", "",
           markdown_table(tables["raw_time_comparison"]), ""]
    body += ["<h2>如何解读</h2><p>"+key+"</p><p>"+events+"</p><p class='boundary'>"+caveat+"</p>",
             "<details><summary>幅值诊断及峰谷数量：保留所有改善和退步</summary><p>条件幅值MAE仅评价成功匹配部分，必须结合漏掉和额外事件阅读，不能独立排名。</p>",
             "<div class='table-scroll'>"+tables["diagnostic_comparison"].to_html(index=False, border=0)+"</div>",
             "<h3>KMP分阶段消融的相同诊断</h3><div class='table-scroll'>"+tables["ablation_diagnostics"].to_html(index=False, border=0)+"</div></details>",
             "<details><summary>未局部对齐：同样三个指标，分开报告</summary><p>仍使用同一组模型输出，只将评价目标换为原归一化时间曲线。不能把两种条件的分数混在一起排名。</p>",
             "<div class='table-scroll'>"+tables["raw_time_comparison"].to_html(index=False, border=0)+"</div></details>"]
    body += ["<details><summary>已有三条测试曲线：原样保留，不重新绘制</summary>"]
    for sid in ("D04", "D11", "D20"):
        name = "figures/force_comparison_"+sid+".png"
        body += [f"<figure><img src='{name}' alt='{sid}四组曲线'><figcaption>{sid}：左为局部对齐后，右为未局部对齐。沿用前次曲线图。</figcaption></figure>"]
    body += ["</details>"]
    rule = "最高力值误差不再作主指标，因为它只检查一个全局最高值；整段MAE与RMSE作用接近，放附表；整段相关性容易被共同加力、卸力趋势抬高。去趋势相关性、导数误差、再次DTW评分属于不同诊断，不再混称为同一种起伏指标。历史20条片段与15条完整记录、不同对齐条件不混排。"
    md += ["## 指标筛选与历史差异", "", rule, "",
           "完整定义、公式、历史字段和不保留为主指标的原因见[指标审计文档]("+(out/"METRIC_AUDIT.md").as_posix()+")。", "",
           "原模型的验证选参目标未改变。该报告为看过历史结果后的回顾性整理，不称为预注册；未使用这三个指标重新挑选模型。", ""]
    body += ["<h2>为什么删减主表指标</h2><p>"+rule+"</p>",
             "<p>原模型的验证选参目标未改变。本次是看过历史结果后的回顾性统一报告，不称为预注册，也不重新挑选有利模型。</p>"]
    artifacts = ["REPORT.md", "METRIC_AUDIT.md", "metric_protocol.json", "main_comparison.csv", "ablation_comparison.csv",
                 "raw_time_comparison.csv", "scores_per_record.csv", "summary_metrics.csv", "matched_events.csv",
                 "metric_inventory.json", "qa/verification.json"]
    md += ["## 文件", ""]+[f"- [{p}]({(out/p).as_posix()})" for p in artifacts if p != "REPORT.md"]
    body += ["<h2>定义、表格和复核记录</h2><ul>"]+[f"<li><a href='{p}'>{p}</a></li>" for p in artifacts]+["</ul>"]
    css = "body{font-family:'Microsoft YaHei',sans-serif;max-width:1400px;margin:32px auto;padding:0 24px;color:#24313d;line-height:1.65;background:white}h1{font-size:27px}h2{font-size:20px;margin-top:30px;border-bottom:1px solid #c9d5df;padding-bottom:8px}h3{font-size:17px}.meta,figcaption{color:#65727c}.table-scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:12px;border:1px solid #cad5df;text-align:left}th{background:#edf2f6}td:first-child{min-width:240px;width:48%;overflow-wrap:anywhere}td:not(:first-child){font-variant-numeric:tabular-nums}summary{font-weight:bold;cursor:pointer;padding:12px 0}details{border-top:1px solid #d4dce4;margin:18px 0}img{width:100%;max-width:1100px;display:block;margin:auto}figure{margin:20px 0}.boundary{border-left:3px solid #697e8d;padding-left:14px}a{color:#195789}"
    (out/"RESULTS.html").write_text("<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>点筋力度曲线统一指标报告</title><style>"+css+"</style></head><body>"+"\n".join(body)+"</body></html>", encoding="utf-8")
    (out/"REPORT.md").write_text("\n".join(md), encoding="utf-8")


def run(root, out):
    four = root/"point15_four_methods_2026-09-10"
    old = root/"point15_fixed_template_shape_2026-09-09"
    extrema = root/"point15_fixed_template_extrema_2026-09-09"
    paths = [four/"models/frozen_predictions.json", four/"data/alignment_test.npz", four/"metrics_primary.csv",
             four/"fit_manifest.json", old/"models/frozen_predictions.json", old/"models/fixed_training_template.json",
             old/"data/alignment_test.npz", extrema/"metrics_primary.csv", HERE/"unified_metric_protocol.json"]
    hashes = {str(p): digest(p) for p in paths}
    if out.exists():
        raise ValueError("Use a new output directory; prior reports are not overwritten")
    recorded_inventory = inventory(root)
    for folder in ("data", "qa", "reproduce", "figures"):
        (out/folder).mkdir(parents=True, exist_ok=True)
    save(out/"input_hashes.json", hashes)
    save(out/"metric_inventory.json", recorded_inventory)
    shutil.copy2(HERE/"unified_metric_protocol.json", out/"metric_protocol.json")
    shutil.copy2(HERE/"UNIFIED_METRIC_AUDIT.md", out/"METRIC_AUDIT.md")
    for filename in (Path(__file__).name, "extrema_metrics.py", "test_extrema_metrics.py"):
        shutil.copy2(HERE/filename, out/"reproduce"/filename)
    from test_extrema_metrics import ExtremaMetricTest
    suite = unittest.TestSuite([unittest.defaultTestLoader.loadTestsFromTestCase(c) for c in (MetricTest, ExtremaMetricTest)])
    stream = io.StringIO()
    tests = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    (out/"qa/unit_tests.txt").write_text(stream.getvalue(), encoding="utf-8")
    if not tests.wasSuccessful():
        raise AssertionError(stream.getvalue())
    frozen, previous = read(paths[0]), read(old/"models/frozen_predictions.json")
    template = read(old/"models/fixed_training_template.json")
    assert template["medoid_id"] == "D17" and len(template["fit_ids"]) == 9
    assert frozen["source_predictions_sha256"] == digest(old/"models/frozen_predictions.json")
    a, b = (np.load(p, allow_pickle=False) for p in (four/"data/alignment_test.npz", old/"data/alignment_test.npz"))
    for key in a.files:
        np.testing.assert_array_equal(a[key], b[key])
    t, ids = a["t"], a["ids"].astype(str)
    assert set(ids) == {"D04", "D11", "D20"} and len(t) == 201
    assert not (set(ids) & set(template["fit_ids"]))
    np.testing.assert_array_equal(t, frozen["time"])
    np.testing.assert_array_equal(t, previous["time"])
    predictions = {g: np.asarray(frozen["predictions"][g]) for g in MAIN}
    for group, original in OLD.items():
        p = np.asarray(previous["predictions"][original])
        if group in predictions:
            np.testing.assert_allclose(predictions[group], p, rtol=0, atol=1e-8)
        else:
            predictions[group] = p
    np.savez_compressed(out/"data/evaluation_curves.npz", t=t, ids=ids, aligned=a["aligned"], original=a["original"], **predictions)
    scores, pairs, events = [], [], []
    for axis, targets in (("registered_shape", a["aligned"]), ("raw_time", a["original"])):
        for group, prediction in predictions.items():
            for sid, target in zip(ids, targets):
                row, pe, te, matches = curve_metrics(prediction, target, t)
                center = (t >= .25) & (t <= .85)
                np.testing.assert_allclose(row["central_r"], pearsonr(prediction[center], target[center]).statistic, atol=1e-12)
                scores.append({"evaluation_axis": axis, "group": group, "method": NAMES[group], "sample_id": sid, **row})
                pairs.extend({"evaluation_axis": axis, "group": group, "sample_id": sid,
                    "kind": pe[i]["kind"], "predicted_time_pct": pe[i]["time_pct"], "target_time_pct": te[j]["time_pct"],
                    "predicted_force_N": pe[i]["force_N"], "target_force_N": te[j]["force_N"]} for i, j in matches)
                for source, values in (("prediction", pe), ("target", te)):
                    events.extend({"evaluation_axis": axis, "group": group, "sample_id": sid, "source": source, **v} for v in values)
    frame = pd.DataFrame(scores)
    assert len(frame) == 36 and not frame.duplicated(["evaluation_axis", "group", "sample_id"]).any()
    checks = []
    for source, mapping in ((pd.read_csv(four/"metrics_primary.csv"), {g:g for g in MAIN}),
                            (pd.read_csv(extrema/"metrics_primary.csv"), OLD)):
        for group, old_group in mapping.items():
            left = frame[frame.group == group].sort_values(["evaluation_axis", "sample_id"])
            right = source[source.group == old_group].sort_values(["evaluation_axis", "sample_id"])
            fields = list(METRICS)+["matched_events", "missed_events", "extra_events"]
            np.testing.assert_allclose(left[fields].to_numpy(float), right[fields].to_numpy(float), atol=1e-10)
            checks.append({"group": group, "record_rows_checked": len(left), "old_scores_unchanged": True})
    summary = []
    for (axis, group), block in frame.groupby(["evaluation_axis", "group"], sort=False):
        row = {"evaluation_axis": axis, "group": group, "method": NAMES[group], "records": len(block)}
        for metric in METRICS:
            values = block[metric].dropna()
            row.update({metric+"_mean": float(values.mean()), metric+"_sd": float(values.std(ddof=1)), metric+"_n": len(values)})
        for count in ("matched_events", "missed_events", "extra_events", "predicted_events", "true_events"):
            row[count+"_total"] = int(block[count].sum())
        summary.append(row)
    summary = pd.DataFrame(summary)
    frame.to_csv(out/"scores_per_record.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(out/"summary_metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(pairs).to_csv(out/"matched_events.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(events).to_csv(out/"detected_events.csv", index=False, encoding="utf-8-sig")
    for sid in ids:
        name = "force_comparison_"+sid+".png"
        shutil.copy2(four/"figures"/name, out/"figures"/name)
        assert digest(four/"figures"/name) == digest(out/"figures"/name)
    report(out, summary)
    for p, sha in hashes.items():
        assert digest(Path(p)) == sha
    class Links(HTMLParser):
        def handle_starttag(self, tag, attrs):
            for key, value in attrs:
                if key in ("href", "src"):
                    if value != "qa/verification.json":
                        assert (out/value).is_file(), value
    content = (out/"RESULTS.html").read_text(encoding="utf-8")
    Links().feed(content)
    assert "LWR" not in content and "D0_output" not in content
    save(out/"qa/verification.json", {"status": "PASS", "metric_version": read(out/"metric_protocol.json")["version"],
        "tests_passed": tests.testsRun, "per_record_rows": len(frame), "summary_rows": len(summary),
        "legacy_score_checks": checks, "source_hashes_unchanged": True, "test_targets_identical": True,
        "same_primary_metrics_all_methods_and_ablations": True, "correlation_independently_checked_with_scipy": True,
        "images_reused_byte_identical": True, "history_files_audited": len(recorded_inventory),
        "fitting_performed": False, "parameters_changed": False, "hardware_used": False,
        "post_hoc_reporting_audit": True})
    print(formatted(summary, MAIN, "registered_shape").to_string(index=False))
    print(formatted(summary, ABLATION, "registered_shape").to_string(index=False))
    print(f"PASS: {tests.testsRun} tests; {len(frame)} record scores; {len(recorded_inventory)} historical files audited")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exports", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.exports.resolve(), args.output.resolve())
