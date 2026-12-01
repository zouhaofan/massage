#!/usr/bin/env python3
"""Convert captured force trials to Excel-compatible CSV reports."""

import argparse
import csv
import json
import math
import statistics
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ACTIONS = {
    "dian_jin": ("点筋", {"hold", "split_sweep"}),
    "fen_jin": ("分筋", {"hold", "split_sweep"}),
    "shun_jin": ("顺筋", {"stroke"}),
    "rou_fa": ("揉法", {"rubbing_rotation"}),
}
DETAIL_FIELDS = (
    "序号", "手法", "手法内试次", "受试者编号", "测试日期", "目标力/N",
    "稳态实测均值/N", "MAE/N", "稳态最大波动/N", "法向软件限力/N",
    "实际触发力/N", "已采样峰值/N", "限力偏差/N",
    "MAE判定", "波动判定", "真人试次结果", "试次状态",
    "有效样本数", "稳态样本数", "执行编号", "备注",
)
SUMMARY_FIELDS = (
    "手法", "计划次数", "已记录试次", "完成评估次数", "达标次数", "达标率",
    "MAE平均/N", "稳态波动平均/N", "中止或部分完成", "待确认或数据无效", "备注",
)
LIMIT_FIELDS = (
    "台架试次编号", "手法", "验证机制", "验证日期", "设定限力/N",
    "实际触发力/N", "停稳前峰值/N", "触发偏差/N", "判定", "证据文件", "备注",
)
NORMAL_LIMIT_CODES = {-2201, -2301, -2401}


def save_csv(path, fields, rows):
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def load_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def read_samples(path):
    with path.open(encoding="utf-8", newline="") as stream:
        for sample in csv.DictReader(stream):
            press = float(sample["press_n"])
            target = float(sample["target_n"])
            limit = float(sample["normal_limit_n"])
            if not all(map(math.isfinite, (press, target, limit))):
                raise ValueError("非有限力值")
            yield sample["phase"], sample["source"], press, target, limit, int(sample["protection_code"])


def judgment(value, limit):
    if value is None or limit is None:
        return ""
    return "达标" if value <= limit or math.isclose(value, limit, abs_tol=1e-9) else "未达标"


def formatted(value):
    return round(value, 4) if value is not None else ""


def summarize_trial(row, directory, manifest, args):
    status = load_json(directory / "result.json")
    action = manifest["action"]
    notes = list(status.get("capture_errors", []))
    if status.get("message"):
        notes.append(str(status["message"]))
    try:
        raw = list(read_samples(directory / "force.csv"))
    except (OSError, ValueError, KeyError, TypeError, csv.Error):
        raw = []
        notes.append("采样文件缺失或无法读取")
    observations = [sample for sample in raw if sample[1] != "python_protection"]
    stable = [sample for sample in observations if sample[0] in ACTIONS[action][1]]
    limits = sorted({sample[4] for sample in raw})
    triggered_sample = next((sample for sample in raw if sample[5] in NORMAL_LIMIT_CODES), None)
    trigger = abs(triggered_sample[2]) if triggered_sample is not None else None
    fixed_target = {round(sample[3], 6) for sample in observations} == {
        round(float(manifest["requested_target_n"]), 6)
    }
    if observations and not fixed_target:
        notes.append("采样目标力与试次设定不一致")
    if len(stable) < 2:
        notes.append("稳态样本不足")
    complete = status.get("status") == "completed"
    any_protection = any(sample[5] != 0 for sample in raw)
    valid = complete and not notes and not any_protection
    mean = statistics.fmean(sample[2] for sample in stable) if len(stable) >= 2 else None
    mae_set = stable if args.mae_window == "stable" else observations
    mae = (
        statistics.fmean(abs(sample[2] - sample[3]) for sample in mae_set)
        if args.mae_window and mae_set else None
    )
    fluctuation = None
    if mean is not None and args.fluctuation:
        if args.fluctuation == "peak-to-peak":
            fluctuation = max(sample[2] for sample in stable) - min(sample[2] for sample in stable)
        else:
            fluctuation = max(abs(sample[2] - mean) for sample in stable)
    mae_judgment = judgment(mae, args.mae_limit) if valid else ""
    fluctuation_judgment = judgment(fluctuation, args.fluctuation_limit) if valid else ""
    if trigger is not None:
        outcome = "法向保护触发"
    elif any_protection:
        outcome = "其他保护触发"
    elif not complete:
        outcome = "中止或未完成"
    elif not valid:
        outcome = "数据需复核"
    elif not mae_judgment or not fluctuation_judgment:
        outcome = "待确认判定口径"
    else:
        outcome = "达标" if mae_judgment == fluctuation_judgment == "达标" else "未达标"

    row.update({
        "受试者编号": manifest["participant"],
        "测试日期": manifest["started_at"],
        "目标力/N": manifest["requested_target_n"],
        "稳态实测均值/N": formatted(mean),
        "MAE/N": formatted(mae),
        "稳态最大波动/N": formatted(fluctuation),
        "法向软件限力/N": " / ".join(f"{value:g}" for value in limits),
        "实际触发力/N": formatted(trigger) if trigger is not None else ("未触发" if raw else ""),
        "已采样峰值/N": formatted(max((abs(sample[2]) for sample in raw), default=None)),
        "限力偏差/N": formatted(trigger - triggered_sample[4]) if triggered_sample is not None else "",
        "MAE判定": mae_judgment, "波动判定": fluctuation_judgment, "真人试次结果": outcome,
        "试次状态": status.get("status", "缺少结束记录"),
        "有效样本数": len(observations), "稳态样本数": len(stable),
        "执行编号": manifest["execution_id"], "备注": "；".join(notes),
    })
    return row


def rows_for_trials(args):
    trials = {}
    for path in sorted(args.data.glob("*/trial.json")):
        trial = load_json(path)
        action, number = trial.get("action"), trial.get("trial_number")
        if action in ACTIONS and isinstance(number, int) and 1 <= number <= 15:
            trials.setdefault((action, number), []).append((path.parent, trial))

    detail = []
    attempts = []
    for action, (name, _) in ACTIONS.items():
        for number in range(1, 16):
            base = {"序号": len(detail) + 1, "手法": name, "手法内试次": number}
            recorded = [summarize_trial(base.copy(), path, trial, args)
                        for path, trial in trials.get((action, number), ())]
            attempts.extend(recorded)
            if len(recorded) == 1:
                base = recorded[0]
            elif len(recorded) > 1:
                base.update({"真人试次结果": "待确认重复试次", "备注": "各次记录见全部尝试表"})
            detail.append(base)
    return detail, attempts


def summarize_methods(rows):
    for name, _ in ACTIONS.values():
        method_rows = [row for row in rows if row["手法"] == name]
        counts = Counter(row.get("真人试次结果", "") for row in method_rows)
        assessed = counts["达标"] + counts["未达标"] + counts["法向保护触发"] + counts["其他保护触发"]
        passed = counts["达标"]
        aborted = counts["中止或未完成"]
        recorded = len(method_rows) - counts[""]
        metric_rows = [row for row in method_rows if row.get("真人试次结果") in {"达标", "未达标"}]

        def mean_for(field):
            values = [row[field] for row in metric_rows if row.get(field) != ""]
            return formatted(statistics.fmean(values)) if values else ""

        yield {
            "手法": name, "计划次数": 15, "已记录试次": recorded, "完成评估次数": assessed,
            "达标次数": passed, "达标率": f"{passed / assessed:.1%}" if assessed else "",
            "MAE平均/N": mean_for("MAE/N"), "稳态波动平均/N": mean_for("稳态最大波动/N"),
            "中止或部分完成": aborted, "待确认或数据无效": recorded - assessed - aborted,
            "备注": "台架限力单列",
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "力控原始数据")
    parser.add_argument("--output", type=Path, default=ROOT / "力控汇总")
    parser.add_argument("--mae-window", choices=("stable", "all-recorded"))
    parser.add_argument("--fluctuation", choices=("peak-to-peak", "max-from-mean"))
    parser.add_argument("--mae-limit", type=float)
    parser.add_argument("--fluctuation-limit", type=float)
    args = parser.parse_args()
    for value in (args.mae_limit, args.fluctuation_limit):
        if value is not None and (not math.isfinite(value) or value < 0):
            parser.error("判定阈值必须是非负有限数")
    args.output.mkdir(parents=True, exist_ok=True)
    rows, attempts = rows_for_trials(args)
    save_csv(args.output / "真人力控测试_60次.csv", DETAIL_FIELDS, rows)
    save_csv(args.output / "真人力控测试_全部尝试.csv", DETAIL_FIELDS, attempts)
    save_csv(args.output / "四手法统计汇总.csv", SUMMARY_FIELDS, summarize_methods(rows))
    bench = args.output / "台架限力验证.csv"
    if not bench.exists():
        save_csv(bench, LIMIT_FIELDS, [])
    print(f"计划行数 {len(rows)}，已读取尝试 {len(attempts)}，输出目录 {args.output}")


if __name__ == "__main__":
    main()
