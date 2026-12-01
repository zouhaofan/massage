"""Write force observations from one explicitly selected trial."""

import csv
import json
import math
import time
from pathlib import Path


FIELDS = (
    "elapsed_s", "source", "phase", "point_index", "repeat_index", "step_index",
    "target_n", "normal_limit_n", "fx_n", "fy_n", "fz_n", "tx_nm", "ty_nm",
    "tz_nm", "press_n", "protection_code",
)
TRACE_PHASES = {
    "ServoCartForceApproach": ("approach", "approach"),
    "ServoCartForceFenJin": ("split_entry", "split_sweep"),
    "ServoCartForceRouFa": ("rubbing_transition", "rubbing_rotation"),
    "ServoCartSmooth": ("withdrawal", "withdrawal"),
}


class ForceTrialRecorder:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.start = time.monotonic()
        self.errors = set()
        self.samples = 0
        self.last_sample_s = 0.0
        self.stream = (self.directory / "force.csv").open("x", encoding="utf-8", newline="", buffering=262144)
        self.writer = csv.writer(self.stream)
        try:
            self.writer.writerow(FIELDS)
            self.stream.flush()
        except OSError:
            self.stream.close()
            raise

    def sample(self, demo, timestamp, source, phase, limit, values, code=0):
        from ft import FORCE_AXIS_SIGN

        if not all(math.isfinite(value) for value in (*values, timestamp, limit)):
            self.errors.add("invalid_force_sample")
            return
        elapsed = max(self.last_sample_s, timestamp - self.start)
        try:
            self.writer.writerow((
                f"{elapsed:.6f}", source, phase,
                demo._agent_control_point_index, demo._agent_control_repeat_index,
                demo._agent_control_step_index, demo._current_force_target_n(), limit,
                *values, FORCE_AXIS_SIGN * values[2], code,
            ))
            self.samples += 1
            self.last_sample_s = elapsed
        except OSError:
            self.errors.add("force_file_write_failed")

    def install(self, demo):
        raw_call = demo.robot._call
        ret, response = raw_call("TrialForceTraceVersion()", raise_on_error=False)
        if ret != 0 or response != "0,1":
            raise RuntimeError("ROS2 控制服务缺少力控试验采样接口，请先重建控制服务")

        def traced_call(command, *args, **kwargs):
            name = command.partition("(")[0]
            if name not in TRACE_PHASES:
                return raw_call(command, *args, **kwargs)
            guarded = name != "ServoCartSmooth" or command.count(",") == 10
            if not guarded:
                return raw_call(command, *args, **kwargs)

            started = time.monotonic()
            try:
                ret, response = raw_call(command[:-1] + ",trial_force)", *args, **kwargs)
            except RuntimeError:
                self.errors.add(f"{name}:controller_call_failed")
                raise
            base, marker, payload = response.partition("|trial_force|")
            if not marker:
                self.errors.add(f"{name}:missing_controller_trace")
                return ret, response

            try:
                truncated, *rows = payload.split(";")
                if truncated == "1":
                    self.errors.add(f"{name}:truncated_controller_trace")
                if not rows:
                    self.errors.add(f"{name}:empty_controller_trace")
                for row in rows:
                    relative, phase, code, limit, *force = row.split(",")
                    if len(force) != 6 or phase not in {"0", "1"}:
                        raise ValueError("unexpected trace sample format")
                    self.sample(
                        demo, started + float(relative), "servo_read",
                        TRACE_PHASES[name][int(phase)], float(limit),
                        tuple(map(float, force)), int(code),
                    )
            except (OSError, ValueError):
                self.errors.add(f"{name}:unreadable_controller_trace")
            return ret, base.rstrip(",")

        demo.robot._call = traced_call

    def finish(self, result):
        try:
            self.stream.close()
        except OSError:
            self.errors.add("force_file_write_failed")
        report = (result.get("execute") or {}).get("report") or {}
        outcome = report.get("status") or ("completed" if result.get("ok") else "error")
        if outcome == "completed" and not result.get("ok"):
            outcome = "error"
        if not self.samples:
            self.errors.add("no_force_samples")
        summary = {
            "status": outcome,
            "samples": self.samples,
            "capture_errors": sorted(self.errors),
            "message": result.get("error") or report.get("error"),
        }
        pending = self.directory / "result.json.tmp"
        pending.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        pending.replace(self.directory / "result.json")
        return summary
