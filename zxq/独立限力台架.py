#!/usr/bin/env python3
"""Capture one guarded FAIRINO bench trial, or assess saved evidence offline."""

import argparse
import csv
import json
import math
import os
import sys
from bisect import bisect_left
from collections import Counter
from datetime import datetime
from pathlib import Path


LEVELS = (10, 20, 30, 40, 50)
NORMAL_TRIGGER = -2401  # Guarded ServoCartSmooth normal-force protection.
DEVIATION_LIMIT_N = 25
FREQUENCY_HZ = 125
DUMMY_TANGENT_LIMIT_N = 0
DUMMY_MAX_SAMPLE_GAP_S = 0.030
DUMMY_SERVO_DURATION_CAP_S = 40.0
DUMMY_GUARDED_DISTANCE_CAP_MM = 70.0
ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "zxq" / "力控汇总"
SERVICE = os.environ.get("FAIRINO_REMOTE_SERVICE", "fairino_remote_command_service")
REPORT_FIELDS = (
    "试次目录", "试次", "记录类型", "测试时间", "测力来源", "设定限力/N", "生效限力/N",
    "触发码", "触发时刻/s", "停稳时刻/s", "内部触发力/N", "实际触发力/N", "已采样峰值/N", "峰值力/N",
    "限力公差/N", "判定", "回撤结果", "回撤说明", "备注",
)


def finite(value):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("采样或设置包含非有限数值")
    return value


def positive(value):
    value = finite(value)
    if value <= 0:
        raise ValueError("台架参数须大于零")
    return value


def quintic_motion_duration(distance_mm, peak_speed_mm_s, frequency_hz, duration_limit_s):
    """Use the controller's quintic peak-to-average ratio and four-step minimum."""
    distance_mm = positive(distance_mm)
    peak_speed_mm_s = positive(peak_speed_mm_s)
    frequency_hz = positive(frequency_hz)
    duration_limit_s = positive(duration_limit_s)
    required_s = max(4 / frequency_hz, 1.875 * distance_mm / peak_speed_mm_s)
    if required_s > duration_limit_s:
        raise ValueError("实际运动距离无法在已配置的速度与时长上限内完成")
    return min(math.ceil(required_s * 1000) / 1000, duration_limit_s)


def dummy_feed_plan(level_n, configured_duration_s, speed, hover, tolerance, approach_limit):
    """Use the full configured approach envelope for upper force grades."""
    if level_n >= 30:
        travel = hover + approach_limit + tolerance
        if travel > DUMMY_GUARDED_DISTANCE_CAP_MM:
            raise ValueError("配置的贴近范围超出控制器受保护进给范围")
        duration = quintic_motion_duration(travel, speed, FREQUENCY_HZ, DUMMY_SERVO_DURATION_CAP_S)
        return duration, approach_limit, travel
    duration = min(DUMMY_SERVO_DURATION_CAP_S, positive(configured_duration_s))
    travel = speed * duration / 1.875
    return duration, min(approach_limit, travel - hover - tolerance), travel


def pose(values):
    if len(values) != 6:
        raise ValueError("TCP 位姿须有六个分量")
    return [finite(value) for value in values]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_report(path, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, REPORT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def parse_trace(text):
    response, marker, payload = text.strip().partition("|trial_force|")
    truncated, *rows = payload.split(";")
    if not marker or truncated != "0" or not rows:
        raise ValueError("控制器力采样缺失或截断")
    samples = []
    for row in rows:
        elapsed, phase, code, limit, fx, fy, fz, tx, ty, tz = row.split(",")
        elapsed, limit, fx, fy, fz, tx, ty, tz = map(
            finite, (elapsed, limit, fx, fy, fz, tx, ty, tz)
        )
        if phase not in {"0", "2", "3"} or elapsed < 0 or (samples and elapsed <= samples[-1][0]):
            raise ValueError("控制器力采样阶段或时间异常")
        samples.append((elapsed, int(code), limit, abs(fz), phase))
    return int(response.rstrip(",")), samples


def reference_measurements(directory, trigger_s, start_s):
    sync = read_json(directory / "参照时序说明.json")
    if not sync.get("同步证据") or not sync.get("停稳证据"):
        raise ValueError("缺少同步或停稳证据说明")
    stopped_s = finite(sync["停稳时刻/s"])
    uncertainty = finite(sync["对时误差上限/s"])
    max_gap = positive(sync["核准的最大采样间隔/s"])
    if not start_s < trigger_s < stopped_s or not 0 <= uncertainty <= max_gap / 2:
        raise ValueError("停稳时刻或对时误差不符合记录要求")
    with (directory / "参照测力.csv").open(encoding="utf-8-sig", newline="") as stream:
        samples = [(finite(row["elapsed_s"]), abs(finite(row["force_n"])))
                   for row in csv.DictReader(stream)]
    if any(b[0] <= a[0] for a, b in zip(samples, samples[1:])):
        raise ValueError("参照测力时间须严格递增")
    times = [sample[0] for sample in samples]
    left = bisect_left(times, start_s - uncertainty)
    if left == len(times) or times[left] != start_s - uncertainty:
        left -= 1
    right = bisect_left(times, stopped_s + uncertainty)
    if left < 0 or right >= len(times):
        raise ValueError("参照测力未覆盖从加载前到停稳的时间段")
    if any(b - a > max_gap for a, b in zip(times[left:right], times[left + 1:right + 1])):
        raise ValueError("参照测力时序有超出核准间隔的采样缺口")

    def interpolate(at):
        index = bisect_left(times, at)
        if times[index] == at:
            return samples[index][1]
        a, b = samples[index - 1:index + 1]
        return a[1] + (b[1] - a[1]) * (at - a[0]) / (b[0] - a[0])

    peak = max(interpolate(start_s), interpolate(stopped_s),
               *(force for elapsed, force in samples[left:right + 1]
                 if start_s <= elapsed <= stopped_s))
    return interpolate(trigger_s), peak


def dummy_peak(samples, trigger_index):
    before_stop = samples[:trigger_index + 1]
    after_stop = samples[trigger_index + 1:]
    if not after_stop or after_stop[-1][4] != "3":
        raise ValueError("控制器未确认停稳或缺少停稳前力采样")
    if (trigger_index == 0 or any(sample[4] != "0" for sample in before_stop)
            or any(sample[1] or sample[4] != "2" for sample in after_stop[:-1])
            or after_stop[-1][1]):
        raise ValueError("假人试验采样阶段与触发证据不一致")
    if any(b[0] - a[0] > DUMMY_MAX_SAMPLE_GAP_S for a, b in zip(samples, samples[1:])):
        raise ValueError("从进给到停稳的采样存在超过 30 ms 的缺口")
    return max(sample[3] for sample in samples), after_stop[-1][0]


def assess(directory):
    row = {"试次目录": str(directory), "判定": "证据不足"}
    try:
        manifest = read_json(directory / "试次.json")
        level, trial = manifest["设定限力/N"], manifest["试次"]
        if type(level) is not int or level not in LEVELS or type(trial) is not int or trial not in range(1, 11):
            raise ValueError("设定限力或试次编号不在台架矩阵内")
        mode = manifest.get("测力模式", "reference")
        if mode not in {"dummy", "reference"}:
            raise ValueError("试次的测力模式无法识别")
        dummy = mode == "dummy"
        row.update({"设定限力/N": level, "试次": trial, "测试时间": manifest.get("开始时间", ""),
                    "记录类型": "试跑" if manifest.get("试跑") is True else "正式",
                    "测力来源": "机械臂内置传感器" if dummy else "独立参照测力计"})
        recovery = directory / "回撤结果.json"
        if recovery.is_file():
            recovered = read_json(recovery)
            row.update({"回撤结果": recovered.get("状态", ""), "回撤说明": recovered.get("说明", "")})
        error_note = directory / "采集异常.txt"
        if error_note.exists():
            raise ValueError(error_note.read_text(encoding="utf-8").strip())
        ret, samples = parse_trace((directory / "控制器力时序.txt").read_text(encoding="utf-8"))
        limits = {sample[2] for sample in samples}
        if len(limits) == 1:
            row["生效限力/N"] = limits.pop()
        if row.get("生效限力/N") != level:
            raise ValueError("力时序中的生效限力与设定不一致")
        if dummy:
            row["已采样峰值/N"] = max(sample[3] for sample in samples)
        trigger_index = next((index for index, sample in enumerate(samples) if sample[1]), None)
        if trigger_index is None:
            row["触发码"] = ret
            row["判定"] = "未触发" if ret == 0 else "控制器异常"
            if dummy and ret == 0:
                row["备注"] = f"进给到终点未触发 {level:g} N，已采样法向峰值 {row['已采样峰值/N']:.2f} N"
            return row
        first = samples[trigger_index]
        row["触发码"] = first[1]
        if first[1] != ret or first[4] != "0" or (not dummy and first != samples[-1]):
            raise ValueError("控制器返回码与首次触发证据不一致")
        if first[1] != NORMAL_TRIGGER:
            row["判定"] = "其他保护先触发" if first[1] in {-2402, -2403} else "控制器异常"
            return row
        below_threshold = first[3] < level if dummy else first[3] <= level
        if below_threshold or any(sample[3] > level for sample in samples[:trigger_index]):
            raise ValueError("法向触发码与超限读数不一致")
        row["内部触发力/N"] = first[3]
        row["触发时刻/s"] = first[0]
        if dummy:
            row["实际触发力/N"] = first[3]
            peak, stopped_s = dummy_peak(samples, trigger_index)
            row["停稳时刻/s"] = stopped_s
            force = first[3]
        else:
            if any(sample[4] != "0" for sample in samples):
                raise ValueError("参照测力试验收到非预期采样阶段")
            force, peak = reference_measurements(directory, first[0], samples[0][0])
        deviation = abs(force - level)
        row.update({"实际触发力/N": round(force, 6), "峰值力/N": round(peak, 6),
                    "限力公差/N": round(deviation, 6),
                    "判定": "通过" if deviation <= DEVIATION_LIMIT_N else "不通过"})
    except (OSError, ValueError, TypeError, KeyError) as exc:
        row["备注"] = str(exc)
    return row


def capture(args):
    setup = read_json(args.setup)
    start, target = pose(setup["start_tcp"]), pose(setup["end_tcp"])
    duration = positive(setup["duration_s"])
    travel = math.dist(start[:3], target[:3])
    if not 0 < travel <= min(70, positive(setup["approved_travel_mm"])) or duration > 10:
        raise ValueError("台架移动距离或时长超出配置范围")
    if 1.875 * travel / duration > positive(setup["approved_peak_speed_mm_s"]):
        raise ValueError("台架移动的规划峰值速度超过核准值")
    if start[3:] != target[3:]:
        raise ValueError("台架进给的起终点须保持相同姿态")
    dummy = args.mode == "dummy"
    tangent = DUMMY_TANGENT_LIMIT_N if dummy else positive(setup["tangent_limit_n"])
    torque = positive(setup["torque_limit_nm"])
    if tangent > 500 or torque > 50:
        raise ValueError("切向力或力矩限值超出控制服务范围")
    readiness = read_json(ROOT / "robots/fairino/ft_agent_state/current_session.json")
    if readiness.get("status") != "stopped" or readiness.get("worker_alive") is not False:
        raise ValueError("按摩任务未明确停机")
    conditions = "假人已固定、急停可用" if args.mode == "dummy" else "夹具、参照采样和急停均已就位"
    if not sys.stdin.isatty() or input(f"确认{conditions}，且你独占机械臂控制。输入档位开始单次试验：") != str(args.level):
        raise ValueError("现场确认未完成")

    import rclpy
    from fairino_msgs.srv import RemoteCmdInterface

    args.directory.mkdir(parents=True, exist_ok=False)
    write_json(args.directory / "试次.json", {
        "设定限力/N": args.level, "试次": args.trial, "配置": {**setup, "tangent_limit_n": tangent},
        "开始时间": datetime.now().astimezone().isoformat(), "测力模式": args.mode, "试跑": args.pilot,
    })
    rclpy.init()
    node = None
    try:
        node = rclpy.create_node("fairino_force_limit_bench")
        client = node.create_client(RemoteCmdInterface, SERVICE)
        if not client.wait_for_service(timeout_sec=2):
            raise RuntimeError("找不到 FAIRINO 控制服务")

        def call(command, timeout):
            request = RemoteCmdInterface.Request()
            request.cmd_str = command
            future = client.call_async(request)
            rclpy.spin_until_future_complete(node, future, timeout_sec=timeout)
            if not future.done():
                raise RuntimeError("控制服务超时，请现场确认机械臂停稳")
            return future.result().cmd_res

        probe = "DummyForceTraceVersion()" if dummy else "TrialForceTraceVersion()"
        supported_versions = {"0,4", "0,5"} if dummy else {"0,1"}
        if call(probe, 2) not in supported_versions:
            raise RuntimeError("请加载与当前限力测试相匹配的控制服务")
        ret, *values = call("ReadActualTCPPose()", 2).split(",")
        actual = pose(values)
        if ret != "0" or math.dist(actual[:3], start[:3]) > 0.1 or any(
            abs((a - b + 180) % 360 - 180) > 0.1 for a, b in zip(actual[3:], start[3:])
        ):
            raise RuntimeError("实测 TCP 与已核准的台架起点不一致")
        ret, *values = call("FT_GetForceTorqueRCS(1)", 2).split(",")
        fx, fy, fz, tx, ty, tz = pose(values)
        if (ret != "0" or abs(fz) > positive(setup["zero_tolerance_n"])
                or abs(fz) >= args.level or (not dummy and math.hypot(fx, fy) >= tangent)
                or max(abs(tx), abs(ty), abs(tz)) >= torque):
            raise RuntimeError("起点力读数或保护余量异常")
        parameters = (*target, duration, FREQUENCY_HZ, args.level, tangent, torque)
        mode_flag = ",dummy" if args.mode == "dummy" else ""
        command = "ServoCartSmooth(" + ",".join(map(str, parameters)) + mode_flag + ",trial_force)"
        (args.directory / "控制器力时序.txt").write_text(call(command, duration + 5), encoding="utf-8")
    except (RuntimeError, ValueError, OSError) as exc:
        (args.directory / "采集异常.txt").write_text(f"{exc}\n", encoding="utf-8")
        raise
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()
    row = assess(args.directory)
    if args.mode == "dummy":
        write_report(args.directory / "试次报告.csv", [row])
    print(json.dumps(row, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    live = commands.add_parser("capture", help="现场间隔复位后采集单次台架试验")
    live.add_argument("--setup", type=Path, default=REPORT_DIR / "台架配置.json",
                      help="台架配置，默认 zxq/力控汇总/台架配置.json")
    live.add_argument("--level", type=int, choices=LEVELS, required=True)
    live.add_argument("--trial", type=int, choices=range(1, 11), required=True)
    live.add_argument("--mode", choices=("dummy", "reference"), default="dummy",
                      help="默认假人和机械臂内置传感器；reference 使用独立参照测力计")
    live.add_argument("--pilot", action="store_true", help="记录为试跑并从正式统计中排除")
    live.add_argument("directory", type=Path, nargs="?",
                      help="试次目录，默认 zxq/力控汇总/台架证据/档位N-试次")
    report = commands.add_parser("assess", help="离线评估一个或多个试次目录")
    report.add_argument("directories", type=Path, nargs="+")
    report.add_argument("--csv", type=Path, help="另存 Excel 可读的逐次台架报表")
    args = parser.parse_args()
    try:
        if args.command == "capture":
            if args.directory is None:
                pilot_label = "试跑-" if args.pilot else ""
                args.directory = REPORT_DIR / "台架证据" / f"{args.level}N-{pilot_label}{args.trial:02}"
            capture(args)
            return
        directories = {}
        for path in args.directories:
            path = path.resolve()
            trials = [path] if (path / "试次.json").is_file() else sorted(
                manifest.parent for manifest in path.rglob("试次.json")
            )
            directories.update(dict.fromkeys(trials or [path]))
        rows = [assess(directory) for directory in directories]
        if args.csv is not None:
            write_report(args.csv, rows)
        summary = {}
        for level in LEVELS:
            attempts = [row for row in rows if row.get("设定限力/N") == level and row["记录类型"] != "试跑"]
            assessed = [row for row in attempts if "限力公差/N" in row]
            counts = Counter(row["试次"] for row in assessed)
            valid = [row for row in assessed if counts[row["试次"]] == 1]
            summary[level] = {
                "按状态计数": dict(Counter(row["判定"] for row in attempts)),
                "有效试次": len(valid), "通过试次": sum(row["判定"] == "通过" for row in valid),
                "最大偏差/N": max((row["限力公差/N"] for row in valid), default=None),
                "重复有效记录待复核": sorted(trial for trial, count in counts.items() if count > 1),
            }
        print(json.dumps({"试次": rows, "各档按状态计数": summary}, ensure_ascii=False, indent=2))
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
