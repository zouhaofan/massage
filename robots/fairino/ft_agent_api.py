#!/usr/bin/env python3
"""
Programmatic agent interface for ft.py.

This module intentionally keeps ft.py unchanged. It wraps the existing
LastTimeRos2Demo implementation with importable methods and a JSON CLI.
"""

import argparse
import json
import math
import os
import socket
import time
from collections import deque
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np

import ft


BACK_DETECTION_TIMEOUT_S = float(os.environ.get("BACK_DETECTION_TIMEOUT_S", "30.0"))
BACK_STABLE_FRAMES = int(os.environ.get("BACK_STABLE_FRAMES", "5"))
BACK_DEPTH_WINDOW = 5
BACK_MAX_CAPTURE_ATTEMPTS = 3
DETECTION_WINDOW_X = int(os.environ.get("FT_DETECTION_WINDOW_X", "60"))
DETECTION_WINDOW_Y = int(os.environ.get("FT_DETECTION_WINDOW_Y", "80"))
MASSAGE_ACTION_SEQUENCE = ("dian_jin", "fen_jin", "shun_jin")
OPTIONAL_MASSAGE_ACTIONS = ("rou_fa",)
AGENT_FORCE_READING_MAX_ABS_N = float(os.environ.get("FT_AGENT_FORCE_READING_MAX_ABS_N", "1000.0"))
AGENT_FORCE_READING_MAX_ABS_NM = float(os.environ.get("FT_AGENT_FORCE_READING_MAX_ABS_NM", "1000.0"))
AGENT_FORCE_READING_RETRIES = max(1, int(os.environ.get("FT_AGENT_FORCE_READING_RETRIES", "2")))
AGENT_FORCE_TELEMETRY_HOST = os.environ.get("FT_AGENT_FORCE_TELEMETRY_HOST", "127.0.0.1")
AGENT_FORCE_TELEMETRY_PORT = int(os.environ.get("FT_AGENT_FORCE_TELEMETRY_PORT", "45822"))
AGENT_FORCE_GUI_TELEMETRY_PORT = int(os.environ.get("FT_AGENT_FORCE_GUI_TELEMETRY_PORT", "45823"))
AGENT_FORCE_TELEMETRY_HZ = max(1.0, float(os.environ.get("FT_AGENT_FORCE_TELEMETRY_HZ", "20.0")))
SHUN_TRACE_HZ = 20.0
SHUN_TRACE_MAX_SAMPLES = 1000
BACK_SHUN_FEEDBACK_STEP_MM = 4.0
BACK_SHUN_FEEDBACK_STEP_DEG = 3.0
BACK_SHUN_OVERPRESSURE_MARGIN_N = 3.0
BACK_SHUN_PRESSURE_RELIEF_STEP_MM = 0.5
BACK_SHUN_MAX_PRESSURE_RELIEF_STEPS = 3
CAMERA_TO_ROBOT_FILE = (
    Path(ft.__file__).resolve().parents[2] / "shared" / "calibration" / "camera_to_robot.json"
)


class _FusedBackDepth:
    """Aligned depth in meters, with no estimate where most frames lack depth."""

    def __init__(self, aligned_depth, scale_m):
        valid = aligned_depth * scale_m > 0.1
        self.valid_count = valid.sum(axis=0, dtype=np.uint8)
        supported = self.valid_count > len(aligned_depth) // 2
        self.meters = np.zeros(aligned_depth.shape[1:], dtype=np.float32)
        if supported.any():
            samples = np.where(valid[:, supported], aligned_depth[:, supported], np.nan)
            self.meters[supported] = np.nanmedian(samples, axis=0) * scale_m

    def get_width(self):
        return self.meters.shape[1]

    def get_height(self):
        return self.meters.shape[0]

    def get_distance(self, x, y):
        return float(self.meters[y, x])


class MassageExecutionInterrupted(RuntimeError):
    """Raised internally when an external controller pauses or stops execution."""

    def __init__(self, status, checkpoint):
        super().__init__(status)
        self.status = status
        self.checkpoint = dict(checkpoint or {})


def normalize_massage_action(value):
    text = str(value or "").strip().lower().replace("-", "_").replace(" ", "_")
    if text in {"dian", "dianjin", "dian_jin", "point", "point_press", "press", "点筋", "点压"}:
        return "dian_jin"
    if text in {"fen", "fenjin", "fen_jin", "split", "split_press", "separate", "分筋"}:
        return "fen_jin"
    if text in {"shun", "shunjin", "shun_jin", "stroke", "follow", "line_stroke", "顺筋"}:
        return "shun_jin"
    if text in {"rou", "roufa", "rou_fa", "rub", "揉法", "按揉"}:
        return "rou_fa"
    raise ValueError(f"未知按摩动作: {value!r}; 支持 dian_jin/fen_jin/shun_jin/rou_fa")


def normalize_massage_actions(actions=None):
    if actions is None:
        return list(MASSAGE_ACTION_SEQUENCE)

    if isinstance(actions, str):
        text = actions.strip()
        if text.lower().replace("-", "_") in {"", "all", "full", "sequence", "full_sequence", "全部", "全套"}:
            return list(MASSAGE_ACTION_SEQUENCE)
        raw_items = [item.strip() for item in text.replace("，", ",").split(",") if item.strip()]
    else:
        raw_items = list(actions)

    requested = {normalize_massage_action(item) for item in raw_items}
    if not requested:
        return list(MASSAGE_ACTION_SEQUENCE)
    return [action for action in MASSAGE_ACTION_SEQUENCE + OPTIONAL_MASSAGE_ACTIONS if action in requested]


def infer_massage_target_from_trajectory(path):
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    text = f"{data.get('trajectory_type', '')} {data.get('target', '')}".lower()
    if "inner" in text:
        return "leg_inner"
    if "thigh" in text or "leg" in text:
        return "leg"
    return "back"


@contextmanager
def temporary_ft_globals(**overrides):
    previous = {}
    try:
        for name, value in overrides.items():
            previous[name] = getattr(ft, name)
            setattr(ft, name, value)
        yield
    finally:
        for name, value in previous.items():
            setattr(ft, name, value)


def json_default(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


def _stage_for_actions(actions):
    point_actions = [action for action in actions if action in {"dian_jin", "fen_jin"}]
    if point_actions:
        return "point_actions"
    if "shun_jin" in actions:
        return "shun_jin"
    if "rou_fa" in actions:
        return "rou_fa"
    return "completed"


class AgentFTMassageDemo(ft.LastTimeRos2Demo):
    """Small extension layer over ft.LastTimeRos2Demo for agent calls."""

    def __init__(self, massage_target="back"):
        super().__init__(massage_target=massage_target)
        self.last_raw_confirmation_path = None
        self.last_trajectory_path = None
        self.last_action_report = {}
        self._agent_control = None
        self._agent_control_stage = None
        self._agent_control_action = None
        self._agent_control_point_index = 0
        self._agent_pause_pending = False
        self._agent_stop_pending = False
        self._agent_last_checkpoint = {}
        self._agent_point_actions = []
        self._agent_run_shun = False
        self._agent_point_count = 0
        self._agent_control_repeat_index = 0
        self._agent_control_step_index = 0
        self._agent_applied_force_adjust_seqs = set()
        self._agent_force_telemetry_socket = None
        self._agent_force_telemetry_last_at = {}
        self._agent_force_state_subscription = None
        self._shun_segment_trace = None
        self._shun_trace_pending = []
        self.force_trial_recorder = None
        self._force_trial_phase = "other"
        self.session_force_target_n = None

    def _force_target_for_session_action(self, action):
        if self.session_force_target_n not in (None, ""):
            return float(self.session_force_target_n)
        if str(action or "").strip().lower() == "rou_fa":
            from massage_methods.roufa import config_from_environment

            return float(config_from_environment().force_target_n)
        return float(
            ft._force_target_for_massage_action(self.massage_target, action)
        )

    def _agent_force_reading_valid(self, data):
        if not isinstance(data, (list, tuple)) or len(data) < 6:
            return False
        try:
            values = [float(v) for v in data[:6]]
        except (TypeError, ValueError):
            return False
        if not all(math.isfinite(v) for v in values):
            return False
        force_max = max(abs(v) for v in values[:3])
        torque_max = max(abs(v) for v in values[3:6])
        return (
            force_max <= AGENT_FORCE_READING_MAX_ABS_N
            and torque_max <= AGENT_FORCE_READING_MAX_ABS_NM
        )

    def _publish_force_telemetry(self, values, source="state"):
        now = time.monotonic()
        if now - self._agent_force_telemetry_last_at.get(source, 0.0) < 1.0 / AGENT_FORCE_TELEMETRY_HZ:
            return
        self._agent_force_telemetry_last_at[source] = now

        try:
            if self._agent_force_telemetry_socket is None:
                telemetry_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                telemetry_socket.setblocking(False)
                self._agent_force_telemetry_socket = telemetry_socket
            payload = json.dumps(
                {
                    "version": 1,
                    "timestamp": time.time(),
                    "session_id": getattr(self._agent_control, "session_id", None),
                    "force": [float(v) for v in values[:6]],
                    "source": source,
                    "press_n": ft.FORCE_AXIS_SIGN * float(values[2]),
                    "target_n": float(self._current_force_target_n()),
                },
                separators=(",", ":"),
            ).encode("utf-8")
            for port in {AGENT_FORCE_TELEMETRY_PORT, AGENT_FORCE_GUI_TELEMETRY_PORT}:
                try:
                    self._agent_force_telemetry_socket.sendto(
                        payload, (AGENT_FORCE_TELEMETRY_HOST, port)
                    )
                except OSError:
                    continue
        except (OSError, TypeError, ValueError):
            # Telemetry is observational and must never affect force control.
            return

    def _record_shun_segment_sample(self, values, pose, source):
        trace = getattr(self, "_shun_segment_trace", None)
        if trace is None or not self._agent_force_reading_valid(values):
            return
        try:
            pose = [float(value) for value in pose[:6]]
            if len(pose) != 6 or not all(math.isfinite(value) for value in pose):
                return
        except (TypeError, ValueError):
            return
        now = time.monotonic()
        if source == "state" and now - trace["last_state_sample_at"] < 1.0 / SHUN_TRACE_HZ:
            return
        if len(trace["samples"]) >= SHUN_TRACE_MAX_SAMPLES:
            return
        if source == "state":
            trace["last_state_sample_at"] = now
        force = [float(value) for value in values[:6]]
        trace["samples"].append(
            {
                "elapsed_s": round(now - trace["started_monotonic"], 4),
                "source": source,
                "force": force,
                "tangential_n": math.hypot(force[0], force[1]),
                "tcp_pose": pose,
            }
        )

    def _begin_shun_segment_trace(self, point_no, substep_no, substep_count, target_pose, offset_mm):
        control = getattr(self, "_agent_control", None)
        execution_id = getattr(control, "execution_id", None)
        if not isinstance(execution_id, str) or not execution_id:
            return
        self._shun_segment_trace = {
            "execution_id": execution_id,
            "point": int(point_no),
            "substep": int(substep_no),
            "substep_count": int(substep_count),
            "target_pose": [float(value) for value in target_pose[:6]],
            "contact_offset_mm": float(offset_mm),
            "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "started_monotonic": time.monotonic(),
            "last_state_sample_at": 0.0,
            "samples": [],
        }

    def _finish_shun_segment_trace(self, move_ok, tangent_n):
        trace = getattr(self, "_shun_segment_trace", None)
        self._shun_segment_trace = None
        if trace is None:
            return
        trace["duration_s"] = round(time.monotonic() - trace.pop("started_monotonic"), 4)
        trace.pop("last_state_sample_at", None)
        trace["move_ok"] = bool(move_ok)
        trace["tangential_after_n"] = None if tangent_n is None else float(tangent_n)
        if not hasattr(self, "_shun_trace_pending"):
            self._shun_trace_pending = []
        self._shun_trace_pending.append(trace)

    def _flush_shun_segment_traces(self):
        pending = getattr(self, "_shun_trace_pending", [])
        if not pending:
            return
        control = getattr(self, "_agent_control", None)
        state_path = getattr(control, "state_path", None)
        if state_path is None:
            return
        try:
            safe_id = "".join(
                character if character.isalnum() or character in "-_" else "_"
                for character in pending[0]["execution_id"]
            )
            path = Path(state_path).parent / "diagnostics" / f"{safe_id}-shun.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as output:
                for trace in pending:
                    output.write(json.dumps(trace, ensure_ascii=False, separators=(",", ":")) + "\n")
            print(f"[ShunTrace] 已保存 {len(pending)} 个子段的力和 TCP 位姿: {path}")
            self._shun_trace_pending = []
        except (OSError, TypeError, ValueError) as exc:
            print(f"[ShunTrace] 诊断记录写入失败: {exc}")

    def init_robot(self):
        super().init_robot()
        if self.force_trial_recorder is not None:
            if not ft.LASTTIME_ROS2_FORCE:
                raise RuntimeError("力控试验需要启用 ROS2 恒力控制")
            self.force_trial_recorder.install(self)

    def _read_trial_force_axis(self, context, phase):
        previous = getattr(self, "_force_trial_phase", "other")
        self._force_trial_phase = phase
        try:
            return self._read_force_axis(context)
        finally:
            self._force_trial_phase = previous

    def _install_force_read_guard(self):
        controller = getattr(self, "force_controller", None)
        if controller is None or getattr(controller, "_agent_read_guard_installed", False):
            return

        raw_read = controller.read

        recorder = getattr(self, "force_trial_recorder", None)
        if recorder is not None:
            def observe_limit(values, code):
                recorder.sample(
                    self, recorder.start + recorder.last_sample_s, "python_protection",
                    self._force_trial_phase,
                    controller.config.software_force_limit, values, code,
                )

            controller.force_limit_observer = observe_limit

        def guarded_read():
            last_invalid = None
            for attempt in range(AGENT_FORCE_READING_RETRIES):
                data = raw_read()
                if self._agent_force_reading_valid(data):
                    values = [float(v) for v in data[:6]]
                    trace = getattr(self, "_shun_segment_trace", None)
                    if trace is not None and self.robot is not None:
                        try:
                            self._record_shun_segment_sample(
                                values,
                                ft._state_pose(self.robot.latest_state),
                                "controller_read",
                            )
                        except (RuntimeError, TypeError, ValueError):
                            pass
                    if recorder is not None:
                        recorder.sample(
                            self, time.monotonic(), "python_read", self._force_trial_phase,
                            controller.config.software_force_limit, values,
                        )
                    self._publish_force_telemetry(values, source="controller_read")
                    return values
                last_invalid = data
                if data is not None:
                    print(f"[Force] 丢弃异常六维力读数 attempt={attempt + 1}: {data}")
                time.sleep(0.02)
            if last_invalid is not None:
                print("[Force] 连续读到异常六维力数据，按传感器读数异常处理")
            return None

        controller.read = guarded_read
        controller._agent_read_guard_installed = True

    def init_force_controller(self):
        result = super().init_force_controller()
        self._install_force_read_guard()
        if self._agent_force_state_subscription is None and self.robot is not None:
            def publish_state_force(msg):
                try:
                    values = [
                        ft._state_field(msg, field)
                        for field in (
                            "ft_fx_data", "ft_fy_data", "ft_fz_data",
                            "ft_tx_data", "ft_ty_data", "ft_tz_data",
                        )
                    ]
                    if self._agent_force_reading_valid(values):
                        if getattr(self, "_shun_segment_trace", None) is not None:
                            self._record_shun_segment_sample(
                                values, ft._state_pose(msg), "state"
                            )
                        self._publish_force_telemetry(values)
                except Exception:
                    pass

            try:
                self._agent_force_state_subscription = self.robot.node.create_subscription(
                    ft.RobotNonrtState, ft.ROS2_STATE_TOPIC, publish_state_force, 10
                )
            except Exception as exc:
                print(f"[Force] 实时力度显示订阅失败: {exc}")
        return result

    def _apply_live_force_adjustment(self, adjustment):
        if not isinstance(adjustment, dict):
            return None

        seq = str(adjustment.get("seq") or adjustment.get("id") or "").strip()
        if seq and seq in self._agent_applied_force_adjust_seqs:
            return None

        previous = self._current_force_target_n()
        if adjustment.get("target_force_n") not in (None, ""):
            requested = abs(float(adjustment["target_force_n"]))
        else:
            delta_n = float(adjustment.get("delta_n") or 0.0)
            requested = previous + delta_n

        old_force, new_force = self.set_force_target_n(
            requested,
            context=str(adjustment.get("source") or "语音力度调整"),
        )
        if self.session_force_target_n not in (None, ""):
            self.session_force_target_n = float(new_force)
        if seq:
            self._agent_applied_force_adjust_seqs.add(seq)

        applied_delta = float(new_force) - float(old_force)
        result = {
            "seq": seq or None,
            "requested_delta_n": float(adjustment.get("delta_n") or applied_delta),
            "applied_delta_n": applied_delta,
            "previous_force_target_n": float(old_force),
            "force_target_n": float(new_force),
            "changed": abs(applied_delta) > 1e-6,
            "created_at": adjustment.get("created_at"),
        }
        if result["changed"]:
            print(
                f"[Agent] 语音力度调整: {old_force:.1f}N -> {new_force:.1f}N "
                f"(delta={applied_delta:+.1f}N)"
            )
        else:
            print(f"[Agent] 语音力度调整已到边界: {new_force:.1f}N")
        return result

    def capture_back_trajectory(self, timeout_s=None, stable_frames=None, display=False):
        timeout_s = BACK_DETECTION_TIMEOUT_S if timeout_s is None else float(timeout_s)
        stable_frames = BACK_STABLE_FRAMES if stable_frames is None else max(1, int(stable_frames))
        display = bool(display)
        print("等待背部膀胱经检测稳定...")
        print(
            f"背部参数: stable_frames={stable_frames}, "
            f"timeout={timeout_s:.1f}s, min_depth_ratio={ft.BACK_MIN_DEPTH_RATIO:.2f}"
        )

        if self.detector is None:
            self.init_vision()

        stable_count = 0
        depth_window = deque(maxlen=BACK_DEPTH_WINDOW)
        attempts = 0
        deadline = time.monotonic() + timeout_s

        if display:
            try:
                cv2.namedWindow("Detection", cv2.WINDOW_NORMAL)
                cv2.moveWindow("Detection", DETECTION_WINDOW_X, DETECTION_WINDOW_Y)
            except Exception:
                pass

        try:
            while time.monotonic() < deadline:
                frames = self.detector.pipeline.wait_for_frames()
                native_depth = frames.get_depth_frame()
                frames = self.detector.align.process(frames)
                depth_frame = frames.get_depth_frame()
                color_frame = frames.get_color_frame()
                if not native_depth or not depth_frame or not color_frame:
                    stable_count = 0
                    depth_window.clear()
                    continue

                img = np.asanyarray(color_frame.get_data())
                self.frame_idx += 1
                analysis = self._analyze_visual_frame(img)
                analysis = self._attach_back_depth_samples(analysis, depth_frame, require_depth=True)
                ready = bool(analysis.get("visual_motion_ready", False))
                stable_count = stable_count + 1 if ready else 0
                if ready:
                    depth_window.append((
                        np.asanyarray(native_depth.get_data()).copy(),
                        np.asanyarray(depth_frame.get_data()).copy(),
                        depth_frame.get_timestamp(),
                    ))
                else:
                    depth_window.clear()
                depth_window_ready = len(depth_window) == BACK_DEPTH_WINDOW
                tracking_label = "READY" if ready else str(analysis.get("visual_status", "search")).upper()
                self._set_preview_tracking_state(
                    spine_line=analysis.get("spine_line"),
                    meridian_lines=analysis.get("meridian_lines"),
                    outer_meridian_lines=analysis.get("outer_meridian_lines"),
                    tracking_label=tracking_label,
                )

                manual_lock = False
                if display:
                    detection = self._draw_detection_overlay(img, analysis)
                    self._draw_command_banner(
                        detection,
                        [
                            f"BACK | status={tracking_label} | stable={stable_count}/{stable_frames}",
                            "s lock now | q quit",
                        ],
                    )
                    cv2.imshow("Detection", detection)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q"):
                        return False
                    if key == ord("s") and depth_window_ready:
                        manual_lock = True
                        print("手动锁定当前背部膀胱经")

                if not (manual_lock or (depth_window_ready and stable_count >= stable_frames)):
                    continue
                attempts += 1
                print(f"背部检测候选 {attempts}/{BACK_MAX_CAPTURE_ATTEMPTS}，检查深度和法向")
                if self._check_back_capture(img, depth_frame.get_units(), depth_window, analysis):
                    return True
                if attempts >= BACK_MAX_CAPTURE_ATTEMPTS:
                    print("背部检测候选均未通过质量检查")
                    return False
                stable_count = 0
                depth_window.clear()

            print("背部膀胱经检测超时")
            return False
        finally:
            if display:
                try:
                    cv2.destroyWindow("Detection")
                except Exception:
                    pass

    def _check_back_capture(self, image, scale_m, depth_window, analysis):
        raw_frames, aligned_frames, timestamps_ms = zip(*depth_window)
        aligned_depth = np.stack(aligned_frames)
        self.stable_depth_frame = _FusedBackDepth(aligned_depth, scale_m)
        self.locked_color_frame = image.copy()
        self.spine_line = analysis["spine_line"]
        self.meridian_lines = analysis["meridian_lines"]
        self.outer_meridian_lines = analysis["outer_meridian_lines"]
        self._set_preview_tracking_state(
            spine_line=self.spine_line,
            meridian_lines=self.meridian_lines,
            outer_meridian_lines=self.outer_meridian_lines,
            tracking_label="LOCKED",
        )
        accepted = False
        candidate_frames = []
        try:
            if self.capture_trajectory():
                self._annotate_back_depth_diagnostics()
                candidate_frames = list(self.massage_frames)
                accepted = self._filter_back_trajectory_quality()
            return accepted
        finally:
            self._save_back_depth_diagnostics(
                raw_frames, aligned_depth, timestamps_ms, scale_m, analysis, candidate_frames, accepted
            )

    def _save_back_depth_diagnostics(
        self, raw_frames, aligned_depth, timestamps_ms, scale_m, analysis, frames, accepted
    ):
        directory = ft.SCRIPT_DIR / "ft_agent_state" / "diagnostics"
        path = directory / f"back-detect-{time.strftime('%Y%m%d-%H%M%S')}-{uuid4().hex[:8]}"
        try:
            directory.mkdir(parents=True, exist_ok=True)
            fused = self.stable_depth_frame
            np.savez_compressed(
                path.with_suffix(".npz"), native_z16=np.stack(raw_frames), aligned_z16=aligned_depth,
                timestamps_ms=np.asarray(timestamps_ms),
                scale_m=scale_m, fused_m=fused.meters, valid_frame_count=fused.valid_count,
            )
            with path.with_suffix(".json").open("w", encoding="utf-8") as output:
                json.dump({
                    "accepted": accepted,
                    "accepted_point_indices": [frame["index"] for frame in self.massage_frames] if accepted else [],
                    "sample_pixels": analysis.get("back_sample_pixels"),
                    "last_frame_depth_m": analysis.get("back_sample_depths"),
                    "color_intrinsics": str(self.detector.intrinsics),
                    "camera_to_robot": self.detector.camera_to_robot,
                    "frames": frames,
                }, output, ensure_ascii=False, indent=2, default=json_default)
            print(f"[BackDetect] 深度与法向诊断已保存: {path.with_suffix('.json')}")
        except (OSError, ValueError) as exc:
            print(f"[BackDetect] 诊断写入失败: {exc}")

    def capture_thigh_trajectory_for_agent(self, timeout_s=None, stable_frames=None, display=False):
        if getattr(self, "thigh_pose_detector", None) is None:
            self.init_leg_vision()
        overrides = {"THIGH_DISPLAY": bool(display)}
        if timeout_s is not None:
            overrides["THIGH_DETECTION_TIMEOUT_S"] = float(timeout_s)
        if stable_frames is not None:
            overrides["THIGH_STABLE_FRAMES"] = max(1, int(stable_frames))
        with temporary_ft_globals(**overrides):
            return self.capture_thigh_trajectory()

    def save_current_trajectory(self):
        if not self.massage_frames:
            raise RuntimeError("当前没有已锁定轨迹，无法保存")

        if self.massage_target == "back":
            label = "back"
            extra = {"trajectory_type": "bladder_meridian"}
        else:
            label = self._thigh_trajectory_type()
            thigh_offset_mm = ft._thigh_offset_for_massage_target(self.massage_target)
            thigh_line_shift_mm = ft._thigh_line_shift_for_massage_target(self.massage_target)
            extra = {
                "trajectory_type": self._thigh_trajectory_type(),
                "raw_confirmation_json": str(self.last_raw_confirmation_path)
                if self.last_raw_confirmation_path is not None
                else None,
                "thigh_side": ft._thigh_side_for_massage_target(self.massage_target),
                "thigh_offset_mm": float(thigh_offset_mm),
                "thigh_line_shift_mm": float(thigh_line_shift_mm),
                "thigh_direction": ft.THIGH_DIRECTION,
                "thigh_inner_skip_points": int(ft.THIGH_INNER_SKIP_POINTS)
                if self.massage_target == "leg_inner"
                else 0,
                "thigh_inner_tail_skip_points": int(ft.THIGH_INNER_TAIL_SKIP_POINTS)
                if self.massage_target == "leg_inner"
                else 0,
            }

        self.last_trajectory_path = self._save_locked_trajectory(label, extra=extra)
        return self.last_trajectory_path

    def trajectory_summary(self, trajectory_path=None):
        path = trajectory_path if trajectory_path is not None else self.last_trajectory_path
        return {
            "target": self.massage_target,
            "target_label": ft._massage_target_label(self.massage_target),
            "trajectory_path": str(path) if path is not None else None,
            "point_count": len(self.massage_frames),
            "hover_height_mm": float(self.hover_height_mm),
            "force_target_n": float(self.force_target_n),
            "tool_tip_length_mm": float(ft.TOOL_TIP_LENGTH_MM),
        }

    def robot_state_snapshot(self):
        snapshot = {}
        robot = getattr(self, "robot", None)
        if robot is None:
            return snapshot
        try:
            snapshot["tcp_pose"] = robot.get_actual_tcp_pose()
        except Exception:
            pass
        try:
            snapshot["joints_deg"] = robot.get_actual_joint_positions_deg()
        except Exception:
            pass
        return snapshot

    def _control_checkpoint(
        self,
        control,
        stage,
        current_action=None,
        current_point_index=None,
        next_stage=None,
        next_point_index=None,
        message=None,
        safe_to_pause=True,
        extra=None,
    ):
        if control is None:
            return "continue"
        checkpoint = {
            "stage": stage,
            "current_action": current_action,
            "current_point_index": current_point_index,
            "next_stage": next_stage if next_stage is not None else stage,
            "next_point_index": next_point_index
            if next_point_index is not None
            else current_point_index,
            "message": message,
            "safe_to_pause": bool(safe_to_pause),
            "robot_state": self.robot_state_snapshot(),
            "force_target_n": float(self.force_target_n),
        }
        if extra:
            checkpoint.update(extra)
        self._agent_last_checkpoint = dict(checkpoint)

        raw_request = None
        if hasattr(control, "checkpoint"):
            raw_request = control.checkpoint(checkpoint)
        elif callable(control):
            raw_request = control(checkpoint)

        force_update = None
        if isinstance(raw_request, dict):
            force_adjustment = raw_request.get("force_adjustment") or raw_request.get("force_adjust")
            if force_adjustment:
                force_update = self._apply_live_force_adjustment(force_adjustment)
            request = str(raw_request.get("request") or "continue").strip().lower()
        else:
            request = str(raw_request or "continue").strip().lower()

        if force_update:
            checkpoint["force_target_n"] = float(self.force_target_n)
            checkpoint["last_force_adjustment"] = force_update
            self._agent_last_checkpoint = dict(checkpoint)
            if hasattr(control, "force_target_changed"):
                control.force_target_changed(force_update, checkpoint)

        if request in {"pause", "paused", "stop", "stopped"}:
            status = "paused" if request in {"pause", "paused"} else "stopped"
            raise MassageExecutionInterrupted(status, checkpoint)
        return request

    def _set_agent_control_context(
        self,
        stage=None,
        action=None,
        point_index=None,
        repeat_index=None,
        step_index=None,
    ):
        if stage is not None:
            self._agent_control_stage = stage
        if action is not None:
            self._agent_control_action = action
        if point_index is not None:
            self._agent_control_point_index = int(point_index or 0)
        if repeat_index is not None:
            self._agent_control_repeat_index = int(repeat_index or 0)
        if step_index is not None:
            self._agent_control_step_index = int(step_index or 0)

    def _agent_control_checkpoint(
        self,
        message=None,
        safe_to_pause=False,
        stage=None,
        action=None,
        point_index=None,
        repeat_index=None,
        step_index=None,
        next_stage=None,
        next_point_index=None,
        next_action=None,
        next_repeat_index=None,
        next_step_index=None,
    ):
        control = self._agent_control
        if control is None:
            return "continue"

        if (
            stage is not None
            or action is not None
            or point_index is not None
            or repeat_index is not None
            or step_index is not None
        ):
            self._set_agent_control_context(
                stage,
                action,
                point_index,
                repeat_index,
                step_index,
            )

        stage = self._agent_control_stage or "point_actions"
        action = self._agent_control_action
        point_index = self._agent_control_point_index
        repeat_index = self._agent_control_repeat_index
        step_index = self._agent_control_step_index
        extra = {
            "current_repeat_index": repeat_index,
            "current_step_index": step_index,
            "next_repeat_index": repeat_index if next_repeat_index is None else int(next_repeat_index or 0),
            "next_step_index": step_index if next_step_index is None else int(next_step_index or 0),
        }
        if next_action is not None:
            extra["next_action"] = next_action
        request = self._control_checkpoint(
            control,
            stage=stage,
            current_action=action,
            current_point_index=point_index,
            next_stage=next_stage if next_stage is not None else stage,
            next_point_index=next_point_index if next_point_index is not None else point_index,
            message=message,
            safe_to_pause=safe_to_pause,
            extra=extra,
        )
        if request == "pause_pending":
            self._agent_pause_pending = True
        elif request == "stop_pending":
            self._agent_stop_pending = True
        return request

    def _is_hover_pause_context(self, context):
        text = str(context or "")
        return "悬空位" in text or "回悬空位" in text or "卸力" in text

    def _next_resume_after_point_action(self, action_name):
        current_index = int(self._agent_control_point_index or 0)
        if action_name == "dian_jin" and "fen_jin" in self._agent_point_actions:
            return "point_actions", "fen_jin", current_index
        next_index = current_index + 1
        if next_index < int(self._agent_point_count or 0) and self._agent_point_actions:
            return "point_actions", "move_to_hover", next_index
        if self._agent_run_shun:
            return "shun_jin", "move_to_shun_start", 0
        return "completed", "completed", 0

    def _next_resume_after_repeat(self, action_name, repeat_idx):
        current_index = int(self._agent_control_point_index or 0)
        if action_name == "dian_jin":
            repeat_count = int(ft.DIAN_JIN_REPEAT_COUNT)
        elif action_name == "fen_jin":
            repeat_count = int(ft.FEN_JIN_REPEAT_COUNT)
        else:
            repeat_count = 1

        next_repeat = int(repeat_idx) + 1
        if next_repeat < repeat_count:
            return "point_actions", action_name, current_index, next_repeat, 0

        next_stage, next_action, next_point = self._next_resume_after_point_action(action_name)
        return next_stage, next_action, next_point, 0, 0

    def _move_force_pose_checked(
        self,
        pose,
        context,
        vel=ft.MOVE_VEL_SLOW,
        close_success=False,
        close_pos_tol=ft.ROS2_MOTION_DONE_POSE_TOL_MM,
        close_ori_tol=ft.ROS2_MOTION_DONE_ORI_TOL_DEG,
    ):
        request = self._agent_control_checkpoint(
            message=f"{context}: 准备运动",
            safe_to_pause=False,
        )
        if request in {"pause_pending", "stop_pending"} and not self._is_hover_pause_context(context):
            return False
        ok = super()._move_force_pose_checked(
            pose,
            context,
            vel=vel,
            close_success=close_success,
            close_pos_tol=close_pos_tol,
            close_ori_tol=close_ori_tol,
        )
        if ok:
            request = self._agent_control_checkpoint(
                message=f"{context}: 运动完成",
                safe_to_pause=False,
            )
            if request in {"pause_pending", "stop_pending"} and not self._is_hover_pause_context(context):
                status = "stopped" if request == "stop_pending" else "paused"
                raise MassageExecutionInterrupted(status, self._agent_last_checkpoint)
        return ok

    def _move_to_hover_for_force(self, frame, context):
        ok = super()._move_to_hover_for_force(frame, context)
        if ok:
            self._agent_control_checkpoint(
                message=f"{context}: 悬空位检查完成，可暂停",
                safe_to_pause=True,
            )
        return ok

    @staticmethod
    def _roufa_equivalent_target(start_pose, target_pose):
        """Choose the target's Euler representation nearest the current pose."""
        start = [float(value) for value in start_pose]
        target = [float(value) for value in target_pose]
        candidates = (
            target[3:6],
            [target[3] + 180.0, 180.0 - target[4], target[5] + 180.0],
        )
        def euler_span(candidate):
            return max(
                abs(ft._shortest_angle_delta_deg(start[axis + 3], candidate[axis]))
                for axis in range(3)
            )

        if euler_span(candidates[0]) <= euler_span(candidates[1]):
            return target
        return target[:3] + [ft._normalize_angle_deg(angle) for angle in candidates[1]]

    @classmethod
    def _roufa_motion_waypoints(cls, start_pose, target_pose, config, high_transit=False):
        target = cls._roufa_equivalent_target(start_pose, target_pose)
        distance_mm, orientation_deg = ft._servo_interpolation_metrics(
            start_pose, target
        )
        angle_step_deg = config.transit_orientation_step_deg if high_transit else 2.0
        euler_step_deg = max(
            abs(ft._shortest_angle_delta_deg(start_pose[axis], target[axis]))
            for axis in range(3, 6)
        )
        step_count = max(
            1,
            int(math.ceil(distance_mm / config.motion_step_mm)),
            int(math.ceil(orientation_deg / angle_step_deg)),
            int(math.ceil(euler_step_deg / angle_step_deg)),
        )
        start = [float(value) for value in start_pose]
        waypoints = []
        for step_index in range(1, step_count + 1):
            fraction = step_index / step_count
            waypoints.append([
                start[axis] + (target[axis] - start[axis]) * fraction
                if axis < 3
                else ft._normalize_angle_deg(
                    ft._interpolate_angle_deg(start[axis], target[axis], fraction)
                )
                for axis in range(6)
            ])
        waypoints[-1] = target
        return waypoints

    @classmethod
    def _roufa_high_transit_targets(cls, start_pose, target_pose, config):
        """Split a larger unloaded transfer into two separately guarded legs.

        The total path remains bounded. Both preflight and execution use these
        exact intermediate poses, so a validated route cannot differ from the
        route sent to the controller.
        """
        target = cls._roufa_equivalent_target(start_pose, target_pose)
        distance_mm, orientation_deg = ft._servo_interpolation_metrics(start_pose, target)
        total_distance_limit = min(180.0, 2.0 * config.transit_max_distance_mm)
        total_orientation_limit = min(70.0, 2.0 * config.transit_max_orientation_deg)
        if distance_mm > total_distance_limit or orientation_deg > total_orientation_limit:
            raise ValueError(
                f"点间转场跨度异常：{distance_mm:.1f}mm / {orientation_deg:.1f}°，"
                f"限值 {total_distance_limit:.0f}mm / {total_orientation_limit:.0f}°"
            )
        if (distance_mm <= config.transit_max_distance_mm
                and orientation_deg <= config.transit_max_orientation_deg):
            return [target]
        midpoint = [
            (float(start_pose[axis]) + float(target[axis])) / 2.0
            if axis < 3 else ft._normalize_angle_deg(
                ft._interpolate_angle_deg(start_pose[axis], target[axis], 0.5)
            )
            for axis in range(6)
        ]
        for leg_start, leg_end in ((start_pose, midpoint), (midpoint, target)):
            leg_mm, leg_deg = ft._servo_interpolation_metrics(leg_start, leg_end)
            if leg_mm > config.transit_max_distance_mm or leg_deg > config.transit_max_orientation_deg:
                raise ValueError(
                    f"高位分段跨度异常：{leg_mm:.1f}mm / {leg_deg:.1f}°"
                )
        return [midpoint, target]

    @staticmethod
    def _roufa_tip_clearance_mm(waypoint, frames):
        """Distance from the tool tip to the sampled back centerline polyline."""
        tip = np.asarray(waypoint[:3], dtype=np.float64) + float(ft.TOOL_TIP_LENGTH_MM) * np.asarray(
            ft._tool_z_unit_from_rpy(*waypoint[3:6]), dtype=np.float64
        )
        points = [np.asarray(frame["point_mm"], dtype=np.float64) for frame in frames]
        minimum_mm = min(float(np.linalg.norm(tip - point)) for point in points)
        for start, end in zip(points, points[1:]):
            edge = end - start
            length_sq = float(np.dot(edge, edge))
            if length_sq < 1e-9:
                continue
            fraction = float(np.clip(np.dot(tip - start, edge) / length_sq, 0.0, 1.0))
            minimum_mm = min(minimum_mm, float(np.linalg.norm(tip - (start + fraction * edge))))
        return minimum_mm

    def _move_roufa_pose_checked(
        self,
        pose,
        context,
        config,
        max_distance_mm,
        max_orientation_deg=5.0,
        require_unloaded=False,
    ):
        """Keep rubbing moves short and refuse an unverified MoveCart fallback."""
        if self.force_controller is None:
            raise RuntimeError(f"{context}: 力传感器未初始化")
        try:
            start_pose = self.robot.get_controller_tcp_pose()
        except Exception as exc:
            raise RuntimeError(f"{context}: 无法直接读取控制器位姿，拒绝揉法运动 ({exc})") from exc
        if (
            start_pose is None or len(start_pose) < 6
            or not all(math.isfinite(float(value)) for value in start_pose[:6])
        ):
            raise RuntimeError(f"{context}: 无法读取机械臂当前位置，拒绝揉法运动")
        if len(pose) < 6 or not all(math.isfinite(float(value)) for value in pose[:6]):
            raise RuntimeError(f"{context}: 揉法目标位姿无效，拒绝运动")
        distance_mm, orientation_deg = ft._servo_interpolation_metrics(start_pose, pose)
        if distance_mm > max_distance_mm or orientation_deg > max_orientation_deg:
            raise RuntimeError(
                f"{context}: 揉法运动跨度异常，距离={distance_mm:.1f}mm "
                f"姿态差={orientation_deg:.1f}°，"
                f"限值={max_distance_mm:.1f}mm/{max_orientation_deg:.1f}°"
            )
        # The first hover target can already be reached by the preceding MoveL.
        # A zero-length ServoCartSmooth still re-reads the controller pose and
        # can fail its independent short-move gate; no servo command is needed.
        if distance_mm <= 0.2 and orientation_deg <= 0.1:
            self.force_controller.check_limits(f"{context} 已到位检查")
            if require_unloaded:
                _force_n, data = self._read_force_axis(f"{context} 卸力检查")
                if max(abs(float(value)) for value in data[:3]) > 3.0:
                    raise RuntimeError(f"{context}: 高位转场检测到接触力，停止揉法")
            return True
        if not getattr(self.robot, "_servo_interpolation_available", False):
            raise RuntimeError(f"{context}: 平滑插值不可用，拒绝回退到普通 MoveCart")

        waypoints = self._roufa_motion_waypoints(
            start_pose, pose, config, high_transit=require_unloaded
        )
        for step_index, waypoint in enumerate(waypoints, start=1):
            request = self._agent_control_checkpoint(
                message=f"{context}: 分段{step_index}/{len(waypoints)}准备运动",
                safe_to_pause=False,
            )
            if request in {"pause_pending", "stop_pending"} and not self._is_hover_pause_context(context):
                return False
            self.force_controller.check_limits(f"{context} 分段{step_index}运动前")
            if require_unloaded:
                _force_n, data = self._read_force_axis(f"{context} 分段{step_index}卸力检查")
                if max(abs(float(value)) for value in data[:3]) > 3.0:
                    raise RuntimeError(f"{context}: 高位转场检测到接触力，停止揉法")
                if not self._pose_ik_ok(waypoint):
                    raise RuntimeError(f"{context}: 高位转场第{step_index}段逆解不可达，停止揉法")
            if max_distance_mm <= 8.0:
                _tangent_n, release = self._check_roufa_tangential_force(
                    f"{context} 分段{step_index}运动前", config
                )
                if release:
                    raise RuntimeError(f"{context}: 切向力超限，停止揉法接触运动")
            ret = self.robot.MoveCartInterpolated(
                desc_pos=waypoint,
                tool=ft.ROS2_TOOL,
                user=ft.ROS2_USER,
                vel=(
                    config.transit_speed_percent
                    if require_unloaded
                    else config.motion_speed_percent
                ),
                controller_feedback=True,
            )
            if ret != 0:
                raise RuntimeError(
                    f"{context}: 平滑插值分段{step_index}/{len(waypoints)}失败 "
                    f"(err={ret})，拒绝 MoveCart 回退"
                )
            self.force_controller.check_limits(f"{context} 分段{step_index}运动后")
            if require_unloaded:
                _force_n, data = self._read_force_axis(f"{context} 分段{step_index}卸力检查")
                if max(abs(float(value)) for value in data[:3]) > 3.0:
                    raise RuntimeError(f"{context}: 高位转场检测到接触力，停止揉法")
            if max_distance_mm <= 8.0:
                _tangent_n, release = self._check_roufa_tangential_force(
                    f"{context} 分段{step_index}运动后", config
                )
                if release:
                    raise RuntimeError(f"{context}: 切向力超限，停止揉法接触运动")
        return True

    def _move_to_roufa_released_hover(self, frame, context, config, retract=False):
        """Reach a rubbing hover pose and prove that it is genuinely unloaded.

        Position tolerance alone is insufficient near a compliant dummy: the
        tool can be numerically close to its hover pose while still touching.
        Do not start another local ellipse until the residual normal force is
        suitably below the rubbing target; retreat farther along the verified
        outward normal if necessary.
        """
        release_limit_n = max(0.8, min(2.0, self._current_force_target_n() * 0.5))
        # All offsets point away from the body.  The terminal offset is a
        # bounded safety retreat, not a new contact movement.
        for extra_retreat_mm in (0.0, 5.0, 10.0, 15.0, 20.0):
            pose = self._pose_from_frame_offset(
                frame,
                -float(self.hover_height_mm) - extra_retreat_mm,
            )
            label = context
            if extra_retreat_mm > 0.0:
                label = f"{context} 追加退离{extra_retreat_mm:.0f}mm"
            if retract:
                moved = self._move_roufa_retract(frame, pose, label, config)
            else:
                moved = self._move_roufa_pose_checked(pose, label, config, max_distance_mm=70.0)
            if not moved:
                return False
            time.sleep(max(0.05, float(self.force_controller._monitor_period)))
            press_n, data = self._read_force_axis(f"{label} 卸力检查")
            if press_n <= release_limit_n:
                print(
                    f"[Force] {context}: 悬空位已卸力 "
                    f"Fx={data[0]:.2f} Fy={data[1]:.2f} Fz={data[2]:.2f}N, "
                    f"press={press_n:.2f}N"
                )
                return True
            print(
                f"[Force] {context}: 悬空位仍有残余接触力 "
                f"press={press_n:.2f}N > {release_limit_n:.2f}N"
            )
        print(
            f"[Force] {context}: 追加退离20mm后仍未卸力，停止揉法以避免带力转场"
        )
        return False

    def _move_roufa_retract(self, frame, pose, context, config):
        start = self.robot.get_controller_tcp_pose()
        if start is None or len(start) < 6 or not all(math.isfinite(float(v)) for v in start[:6]):
            raise RuntimeError(f"{context}: 无法读取有效的退离起始位姿")
        distance, angle = ft._servo_interpolation_metrics(start, pose)
        normal, _ = self._motion_axes_from_frame(frame)
        normal = np.asarray(normal, dtype=np.float64)
        normal_length = np.linalg.norm(normal)
        if not math.isfinite(normal_length) or normal_length < 1e-9:
            raise RuntimeError(f"{context}: 退离法向无效")
        normal /= normal_length
        delta = np.asarray(pose[:3]) - np.asarray(start[:3])
        axial = float(np.dot(delta, normal))
        lateral = float(np.linalg.norm(delta - axial * normal))
        if distance <= config.motion_step_mm or axial >= 0.0 or lateral > config.motion_step_mm:
            return self._move_roufa_pose_checked(pose, context, config, max_distance_mm=70.0)
        if distance > 70.0 or angle > 5.0:
            raise RuntimeError(f"{context}: 退离超出已验证的运动范围")

        # Preserve the existing force limits during withdrawal, including recovery
        # from a rubbing-specific lateral force fault.
        self.force_controller.check_limits(f"{context} 连续退离前")
        ret = self.robot.MoveCartInterpolated(
            desc_pos=pose,
            vel=config.motion_speed_percent,
            controller_feedback=True,
            retract_force_limits=(
                self.force_controller.config.software_force_limit,
                self.force_controller.tangential_force_limit,
                ft.FORCE_SOFTWARE_TORQUE_LIMIT_NM,
            ),
        )
        if ret != 0:
            raise RuntimeError(f"{context}: 连续退离失败 (err={ret})")
        self.force_controller.check_limits(f"{context} 连续退离后")
        return True

    def _move_to_roufa_hover_for_force(self, frame, context, config):
        ok = self._move_to_roufa_released_hover(frame, context, config)
        if ok:
            self._agent_control_checkpoint(
                message=f"{context}: 悬空位检查完成，可暂停",
                safe_to_pause=True,
            )
        return ok

    def _hold_target_force(self, frame, split_offset_mm, start_offset_mm, seconds, context):
        offset = float(start_offset_mm)
        max_offset = max(float(self.force_approach_max_offset_mm), float(ft.FORCE_CONTACT_OFFSET_MM))
        min_offset = -float(self.hover_height_mm)
        deadline = time.time() + max(0.0, float(seconds))
        last_print = 0.0

        while time.time() < deadline:
            request = self._agent_control_checkpoint(
                message=f"{context}: 保压中",
                safe_to_pause=False,
            )
            if request in {"pause_pending", "stop_pending"}:
                action_text = "停止" if request == "stop_pending" else "暂停"
                print(f"[Force] {context}: 收到{action_text}请求，提前结束保压并回悬空位")
                return offset, False
            target_n = self._current_force_target_n()
            force_n, data = self._read_trial_force_axis(context, "hold")
            err_n = target_n - force_n
            if abs(err_n) > ft.FORCE_TARGET_TOL_N:
                delta = ft.FORCE_HOLD_KP_MM_PER_N * err_n
                delta = max(-ft.FORCE_HOLD_MAX_STEP_MM, min(ft.FORCE_HOLD_MAX_STEP_MM, delta))
                next_offset = max(min_offset, min(max_offset, offset + delta))
                if abs(next_offset - offset) > 1e-4:
                    offset = next_offset
                    pose = self._pose_from_frame_offset(frame, offset, split_offset_mm)
                    if not self._move_force_pose_checked(pose, f"{context} 恒力微调"):
                        return offset, False

            now = time.time()
            if now - last_print > 0.4:
                print(
                    f"[Force] {context}: offset={offset:+.1f}mm "
                    f"Fz={data[2]:.2f}N press={force_n:.2f}N target={target_n:.1f}N"
                )
                last_print = now
            time.sleep(self.force_controller._monitor_period)

        return offset, True

    def _retract_to_hover(
        self,
        frame,
        context,
        roufa_config=None,
        next_stage=None,
        next_action=None,
        next_point_index=None,
        next_repeat_index=None,
        next_step_index=None,
    ):
        ok = (
            self._move_to_roufa_released_hover(frame, context, roufa_config, retract=True)
            if roufa_config is not None
            else super()._retract_to_hover(frame, context)
        )
        if ok:
            self._agent_control_checkpoint(
                message=f"{context}: 已回到悬空位，可暂停",
                safe_to_pause=True,
                next_stage=next_stage,
                next_action=next_action,
                next_point_index=next_point_index,
                next_repeat_index=next_repeat_index,
                next_step_index=next_step_index,
            )
        return ok

    def execute_dian_jin(self, frame, start_repeat_index=0):
        hover_pose = self._pose_from_frame_offset(frame, -self.hover_height_mm)
        dian_jin_pose = self._pose_from_frame_offset(
            frame,
            -(self.hover_height_mm - ft.DIAN_JIN_DEPTH_MM),
        )
        use_small_fen = ft.DIAN_JIN_MODE in {"small_fen", "small-fen", "small_split", "split", "fen"}
        small_fen_lateral_mm = abs(float(ft.DIAN_AS_SMALL_FEN_LATERAL_MM))
        repeat_count = int(ft.DIAN_JIN_REPEAT_COUNT)
        start_repeat_index = max(0, min(repeat_count, int(start_repeat_index or 0)))
        if start_repeat_index >= repeat_count:
            return True

        for repeat_idx in range(start_repeat_index, repeat_count):
            round_text = f"{repeat_idx + 1}/{repeat_count}"
            self._set_agent_control_context(
                "point_actions",
                "dian_jin",
                self._agent_control_point_index,
                repeat_idx,
                0,
            )
            action_label = "点筋小幅上下拨动" if use_small_fen else "点筋"
            self.update_preview_status(f"{action_label} {round_text}", frame.get("index"))

            if ft.LASTTIME_ROS2_FORCE:
                ok = False
                repeat_completed = False
                next_stage = "point_actions"
                next_action = "dian_jin"
                next_point = self._agent_control_point_index
                next_repeat = repeat_idx
                next_step = 0
                try:
                    if not self._move_to_hover_for_force(frame, f"点筋悬空位 {round_text}"):
                        return False
                    offset, reached = self._approach_to_target_force(frame, f"{action_label}中心 {round_text}")
                    if not reached:
                        return False
                    if use_small_fen:
                        request = self._agent_control_checkpoint(
                            message=f"{action_label}上下连续拨动 {round_text}: 准备运动",
                            safe_to_pause=False,
                        )
                        if request in {"pause_pending", "stop_pending"}:
                            return False
                        continuous_result = self._continuous_fen_round(
                            frame,
                            offset,
                            f"{action_label}上下连续拨动 {round_text}",
                            1,
                            amplitude_mm=small_fen_lateral_mm,
                        )
                        if continuous_result is not None:
                            offset, ok = continuous_result
                            if not ok:
                                return False
                        else:
                            for label, split_offset in (
                                (f"{action_label}上端 {round_text}", small_fen_lateral_mm),
                                (f"{action_label}下端 {round_text}", -small_fen_lateral_mm),
                            ):
                                pose = self._pose_from_frame_offset(frame, offset, split_offset)
                                if not self._move_force_pose_checked(pose, label):
                                    return False
                                offset, ok = self._hold_target_force(
                                    frame,
                                    split_offset,
                                    offset,
                                    ft.FORCE_FEN_DWELL_S,
                                    f"{label}保压",
                                )
                                if not ok:
                                    return False
                    else:
                        offset, ok = self._hold_target_force(
                            frame,
                            0.0,
                            offset,
                            ft.FORCE_DIAN_DWELL_S,
                            f"点筋保压 {round_text}",
                        )
                    repeat_completed = bool(ok)
                except MassageExecutionInterrupted:
                    raise
                except Exception as exc:
                    print(f"    警告：{action_label}{round_text}力控失败 ({exc})")
                    return False
                finally:
                    if repeat_completed:
                        (
                            next_stage,
                            next_action,
                            next_point,
                            next_repeat,
                            next_step,
                        ) = self._next_resume_after_repeat("dian_jin", repeat_idx)
                    if not self._retract_to_hover(
                        frame,
                        f"点筋结束回悬空位 {round_text}",
                        next_stage=next_stage,
                        next_action=next_action,
                        next_point_index=next_point,
                        next_repeat_index=next_repeat,
                        next_step_index=next_step,
                    ):
                        ok = False
                if not ok:
                    return False
                continue

            if use_small_fen:
                for label, split_offset in (
                    (f"点筋小幅上下拨动上端 {round_text}", small_fen_lateral_mm),
                    (f"点筋小幅上下拨动下端 {round_text}", -small_fen_lateral_mm),
                ):
                    self._agent_control_checkpoint(
                        message=f"{label}: 准备运动",
                        safe_to_pause=False,
                    )
                    pose = self._pose_from_frame_offset(
                        frame,
                        -(self.hover_height_mm - ft.DIAN_JIN_DEPTH_MM),
                        split_offset_mm=split_offset,
                    )
                    ret = self.robot.MoveCart(
                        desc_pos=pose,
                        tool=ft.ROS2_TOOL,
                        user=ft.ROS2_USER,
                        vel=ft.MOVE_VEL_SLOW,
                        blendT=ft.BLEND_BLOCKING,
                    )
                    if ret != 0:
                        print(f"    警告：{label}失败 (err={ret})")
                        return False
                    time.sleep(0.2)

                ret = self.robot.MoveCart(
                    desc_pos=hover_pose,
                    tool=ft.ROS2_TOOL,
                    user=ft.ROS2_USER,
                    vel=ft.MOVE_VEL_SLOW,
                    blendT=ft.BLEND_BLOCKING,
                )
                if ret != 0:
                    print(f"    警告：点筋小幅上下拨动{round_text}回到悬空位失败 (err={ret})")
                    return False
                next_stage, next_action, next_point, next_repeat, next_step = self._next_resume_after_repeat(
                    "dian_jin",
                    repeat_idx,
                )
                self._agent_control_checkpoint(
                    message=f"点筋小幅上下拨动{round_text}: 已回到悬空位，可暂停",
                    safe_to_pause=True,
                    next_stage=next_stage,
                    next_action=next_action,
                    next_point_index=next_point,
                    next_repeat_index=next_repeat,
                    next_step_index=next_step,
                )
                continue

            self._agent_control_checkpoint(
                message=f"点筋{round_text}: 准备下压",
                safe_to_pause=False,
            )
            ret = self.robot.MoveCart(
                desc_pos=dian_jin_pose,
                tool=ft.ROS2_TOOL,
                user=ft.ROS2_USER,
                vel=ft.MOVE_VEL_SLOW,
                blendT=ft.BLEND_BLOCKING,
            )
            if ret != 0:
                print(f"    警告：点筋{round_text}失败 (err={ret})")
                return False
            time.sleep(0.3)

            ret = self.robot.MoveCart(
                desc_pos=hover_pose,
                tool=ft.ROS2_TOOL,
                user=ft.ROS2_USER,
                vel=ft.MOVE_VEL_SLOW,
                blendT=ft.BLEND_BLOCKING,
            )
            if ret != 0:
                print(f"    警告：点筋{round_text}回到悬空位失败 (err={ret})")
                return False
            next_stage, next_action, next_point, next_repeat, next_step = self._next_resume_after_repeat(
                "dian_jin",
                repeat_idx,
            )
            self._agent_control_checkpoint(
                message=f"点筋{round_text}: 已回到悬空位，可暂停",
                safe_to_pause=True,
                next_stage=next_stage,
                next_action=next_action,
                next_point_index=next_point,
                next_repeat_index=next_repeat,
                next_step_index=next_step,
            )
        return True

    def execute_fen_jin(self, frame, start_repeat_index=0, start_step_index=0):
        self.update_preview_status("分筋", frame.get("index"))
        hover_pose = self._pose_from_frame_offset(frame, -self.hover_height_mm)
        repeat_count = int(ft.FEN_JIN_REPEAT_COUNT)
        force_steps = (
            ("分筋上端", ft.FORCE_FEN_LATERAL_MM),
            ("分筋下端", -ft.FORCE_FEN_LATERAL_MM),
        )
        start_repeat_index = max(0, min(repeat_count, int(start_repeat_index or 0)))
        start_step_index = max(0, min(len(force_steps) - 1, int(start_step_index or 0)))
        if start_repeat_index >= repeat_count:
            return True

        if ft.LASTTIME_ROS2_FORCE:
            ok = False
            next_stage = "point_actions"
            next_action = "fen_jin"
            next_point = self._agent_control_point_index
            next_repeat = start_repeat_index
            next_step = start_step_index
            try:
                self._set_agent_control_context(
                    "point_actions",
                    "fen_jin",
                    self._agent_control_point_index,
                    start_repeat_index,
                    start_step_index,
                )
                if not self._move_to_hover_for_force(frame, "分筋悬空位"):
                    return False
                offset, reached = self._approach_to_target_force(frame, "分筋中心")
                if not reached:
                    return False
                if self._agent_pause_pending:
                    return False

                remaining_repeats = repeat_count - start_repeat_index
                continuous_completed = False
                if start_step_index == 0:
                    request = self._agent_control_checkpoint(
                        message=f"分筋上下连续拨动 {remaining_repeats}轮: 准备运动",
                        safe_to_pause=False,
                    )
                    if request in {"pause_pending", "stop_pending"}:
                        return False
                    continuous_result = self._continuous_fen_round(
                        frame,
                        offset,
                        "分筋上下连续拨动",
                        remaining_repeats,
                    )
                    if continuous_result is not None:
                        offset, ok = continuous_result
                        if not ok:
                            return False
                        (
                            next_stage,
                            next_action,
                            next_point,
                            next_repeat,
                            next_step,
                        ) = self._next_resume_after_repeat("fen_jin", repeat_count - 1)
                        self._agent_control_checkpoint(
                            message=f"分筋上下连续拨动 {remaining_repeats}轮: 运动完成",
                            safe_to_pause=False,
                            next_stage=next_stage,
                            next_action=next_action,
                            next_point_index=next_point,
                            next_repeat_index=next_repeat,
                            next_step_index=next_step,
                        )
                        continuous_completed = True

                if not continuous_completed:
                    for repeat_idx in range(start_repeat_index, repeat_count):
                        round_text = f"{repeat_idx + 1}/{repeat_count}"
                        first_step = start_step_index if repeat_idx == start_repeat_index else 0
                        for step_idx in range(first_step, len(force_steps)):
                            label_prefix, split_offset = force_steps[step_idx]
                            label = f"{label_prefix} {round_text}"
                            self._set_agent_control_context(
                                "point_actions",
                                "fen_jin",
                                self._agent_control_point_index,
                                repeat_idx,
                                step_idx,
                            )
                            next_stage = "point_actions"
                            next_action = "fen_jin"
                            next_point = self._agent_control_point_index
                            next_repeat = repeat_idx
                            next_step = step_idx
                            pose = self._pose_from_frame_offset(frame, offset, split_offset)
                            if not self._move_force_pose_checked(pose, label):
                                return False
                            offset, ok = self._hold_target_force(
                                frame,
                                split_offset,
                                offset,
                                ft.FORCE_FEN_DWELL_S,
                                f"{label}保压",
                            )
                            if not ok:
                                return False
                            if self._agent_pause_pending:
                                return False
                            if step_idx + 1 < len(force_steps):
                                next_step = step_idx + 1
                            else:
                                (
                                    next_stage,
                                    next_action,
                                    next_point,
                                    next_repeat,
                                    next_step,
                                ) = self._next_resume_after_repeat("fen_jin", repeat_idx)
            except MassageExecutionInterrupted:
                raise
            except Exception as exc:
                print(f"    警告：分筋力控失败 ({exc})")
                return False
            finally:
                if not self._retract_to_hover(
                    frame,
                    "分筋结束回悬空位",
                    next_stage=next_stage,
                    next_action=next_action,
                    next_point_index=next_point,
                    next_repeat_index=next_repeat,
                    next_step_index=next_step,
                ):
                    ok = False
            if not ok:
                return False
            return True

        positive_pose = self._pose_from_frame_offset(
            frame,
            -self.hover_height_mm,
            split_offset_mm=ft.FEN_JIN_LATERAL_MM,
        )
        negative_pose = self._pose_from_frame_offset(
            frame,
            -self.hover_height_mm,
            split_offset_mm=-ft.FEN_JIN_LATERAL_MM,
        )

        non_force_steps = (
            ("分筋上端", positive_pose),
            ("分筋下端", negative_pose),
        )
        start_step_index = max(0, min(len(non_force_steps) - 1, int(start_step_index or 0)))
        for repeat_idx in range(start_repeat_index, repeat_count):
            round_text = f"{repeat_idx + 1}/{repeat_count}"
            first_step = start_step_index if repeat_idx == start_repeat_index else 0
            for step_idx in range(first_step, len(non_force_steps)):
                label_prefix, pose = non_force_steps[step_idx]
                label = f"{label_prefix} {round_text}"
                self._set_agent_control_context(
                    "point_actions",
                    "fen_jin",
                    self._agent_control_point_index,
                    repeat_idx,
                    step_idx,
                )
                if step_idx + 1 < len(non_force_steps):
                    next_stage = "point_actions"
                    next_action = "fen_jin"
                    next_point = self._agent_control_point_index
                    next_repeat = repeat_idx
                    next_step = step_idx + 1
                else:
                    next_stage, next_action, next_point, next_repeat, next_step = (
                        self._next_resume_after_repeat("fen_jin", repeat_idx)
                    )
                self._agent_control_checkpoint(
                    message=f"{label}: 准备运动",
                    safe_to_pause=False,
                    next_stage=next_stage,
                    next_action=next_action,
                    next_point_index=next_point,
                    next_repeat_index=next_repeat,
                    next_step_index=next_step,
                )
                ret = self.robot.MoveCart(
                    desc_pos=pose,
                    tool=ft.ROS2_TOOL,
                    user=ft.ROS2_USER,
                    vel=ft.MOVE_VEL_SLOW,
                    blendT=ft.BLEND_BLOCKING,
                )
                if ret != 0:
                    print(f"    警告：{label}失败 (err={ret})")
                    return False
                self._agent_control_checkpoint(
                    message=f"{label}: 运动完成",
                    safe_to_pause=False,
                    next_stage=next_stage,
                    next_action=next_action,
                    next_point_index=next_point,
                    next_repeat_index=next_repeat,
                    next_step_index=next_step,
                )
                time.sleep(0.2)
        next_stage, next_action, next_point, next_repeat, next_step = (
            self._next_resume_after_repeat("fen_jin", repeat_count - 1)
        )
        ret = self.robot.MoveCart(
            desc_pos=hover_pose,
            tool=ft.ROS2_TOOL,
            user=ft.ROS2_USER,
            vel=ft.MOVE_VEL_SLOW,
            blendT=ft.BLEND_BLOCKING,
        )
        if ret != 0:
            print(f"    警告：分筋结束回悬空位失败 (err={ret})")
            return False
        self._agent_control_checkpoint(
            message="分筋结束: 已回到悬空位，可暂停",
            safe_to_pause=True,
            next_stage=next_stage,
            next_action=next_action,
            next_point_index=next_point,
            next_repeat_index=next_repeat,
            next_step_index=next_step,
        )
        return True

    def execute_shun_jin(self, frames=None, start_index=0, control=None):
        with ft._RobotMotionSpeedScaleOverride(ft.SHUN_JIN_MOTION_SPEED_SCALE):
            return self._execute_shun_jin(frames, start_index=start_index, control=control)

    def _slide_back_shun_subsegment(self, start, end, offset, context, record_retract_frame):
        """Bound each position move and use force feedback before moving again."""
        start_pose = self._pose_from_frame_offset(start, offset)
        end_pose = self._pose_from_frame_offset(end, offset)
        travel_mm, rotation_deg = ft._pose_distance(start_pose, end_pose)
        # Include tool-axis rotation in the bound, even when endpoint TCPs are close.
        surface_mm = ft._massage_frame_distance_mm(start, end)
        axis_angle = ft._angle_between_unit_vectors(start["tool_z_unit"], end["tool_z_unit"])
        path_mm = surface_mm + abs(ft.TOOL_TIP_LENGTH_MM - offset) * math.radians(axis_angle)
        steps = max(
            1,
            math.ceil(max(travel_mm, path_mm) / BACK_SHUN_FEEDBACK_STEP_MM),
            math.ceil(rotation_deg / BACK_SHUN_FEEDBACK_STEP_DEG),
        )
        min_offset = -float(self.hover_height_mm)
        max_offset = max(float(self.force_approach_max_offset_mm), float(ft.FORCE_CONTACT_OFFSET_MM))
        current_frame = start
        record_retract_frame(start)
        for step in range(steps + 1):
            for relief_step in range(BACK_SHUN_MAX_PRESSURE_RELIEF_STEPS + 1):
                pressure, force = self._read_trial_force_axis(context, "stroke")
                target = self._current_force_target_n()
                tangent = ft._tangential_force_n(force)
                if abs(pressure) >= target + BACK_SHUN_OVERPRESSURE_MARGIN_N or (
                    step < steps and tangent >= target
                ):
                    print(
                        f"[Force] {context}: 滑动保护停止 step={step}/{steps} "
                        f"press={pressure:.2f}N Ft={tangent:.2f}N target={target:.2f}N"
                    )
                    return offset, False
                if pressure <= target + ft.FORCE_TARGET_TOL_N:
                    break

                relief_offset = max(min_offset, offset - BACK_SHUN_PRESSURE_RELIEF_STEP_MM)
                if relief_step == BACK_SHUN_MAX_PRESSURE_RELIEF_STEPS or relief_offset >= offset:
                    print(f"[Force] {context}: 原位减压后仍偏高 {pressure:.2f}N，结束滑动")
                    return offset, False
                print(f"[Force] {context}: press={pressure:.2f}N，原位减压后复测")
                if not self._move_force_pose_checked(
                    self._pose_from_frame_offset(current_frame, relief_offset),
                    f"{context} 原位法向减压", ft.MOVE_VEL_SLOW,
                ):
                    return offset, False
                offset = relief_offset

            if step == steps:
                return offset, True

            error = target - pressure
            if abs(error) > ft.FORCE_TARGET_TOL_N:
                limit = abs(ft.FORCE_HOLD_MAX_STEP_MM)
                correction = max(-limit, min(limit, ft.FORCE_HOLD_KP_MM_PER_N * error))
                offset = max(min_offset, min(max_offset, offset + correction))
            next_frame = ft._interpolate_shun_frame(start, end, (step + 1) / steps)
            if not self._move_force_pose_checked(
                self._pose_from_frame_offset(next_frame, offset), context, ft.MOVE_VEL_SLOW
            ):
                return offset, False
            current_frame = next_frame
            record_retract_frame(next_frame)

    def _execute_shun_jin(self, frames=None, start_index=0, control=None):
        print("顺筋动作...")
        frames = list(frames) if frames is not None else list(self.massage_frames)
        if not frames:
            print("    警告：顺筋没有可用点")
            return ft.FT_CONTINUE_ON_POINT_ERROR
        if len(frames) < max(1, ft.FT_SHUN_MIN_POINTS):
            print(f"    警告：顺筋候选点不足 {ft.FT_SHUN_MIN_POINTS} 个，将按可用点继续")

        start_index = min(max(0, int(start_index or 0)), len(frames) - 1)

        if ft.LASTTIME_ROS2_FORCE:
            last_hover_pose = None

            def record_retract_frame(frame):
                nonlocal last_hover_pose
                last_hover_pose = self._pose_from_frame_offset(frame, -self.hover_height_mm)

            found_start_index = None
            offset = -float(self.hover_height_mm)

            for candidate_index in range(start_index, len(frames)):
                start_frame = frames[candidate_index]
                point_no = int(start_frame.get("index", candidate_index)) + 1
                self._set_agent_control_context("shun_jin", "find_shun_start", candidate_index)
                self._control_checkpoint(
                    control,
                    stage="shun_jin",
                    current_action="find_shun_start",
                    current_point_index=candidate_index,
                    next_stage="shun_jin",
                    next_point_index=candidate_index,
                    message=f"准备寻找顺筋起点 点{point_no}",
                )
                last_hover_pose = self._pose_from_frame_offset(start_frame, -self.hover_height_mm)
                try:
                    if not self._move_to_hover_for_force(start_frame, f"顺筋悬空起点 点{point_no}"):
                        print(f"    警告：顺筋起点 点{point_no} 悬空位失败")
                        if not ft.FT_CONTINUE_ON_POINT_ERROR:
                            return False
                        continue
                    offset, reached = self._approach_to_target_force(
                        start_frame,
                        f"顺筋起点 点{point_no}",
                    )
                    if reached:
                        found_start_index = candidate_index
                        break
                    print(f"    警告：顺筋起点 点{point_no} 未达到目标力，尝试下一个候选点")
                    if not self._retract_to_hover(start_frame, f"顺筋起点失败回悬空位 点{point_no}"):
                        print(f"    警告：顺筋起点 点{point_no} 回悬空位失败")
                    if not ft.FT_CONTINUE_ON_POINT_ERROR:
                        return False
                except MassageExecutionInterrupted:
                    raise
                except Exception as exc:
                    print(f"    警告：顺筋起点 点{point_no} 力控失败 ({exc})")
                    return False

            if found_start_index is None:
                print("    警告：顺筋没有找到可贴近的起点")
                return ft.FT_CONTINUE_ON_POINT_ERROR

            ok = True
            moved_count = 0
            skipped_points = []
            safety_abort = False
            previous_contact_frame = None
            consecutive_tangent_releases = 0
            try:
                for i in range(found_start_index, len(frames)):
                    frame = frames[i]
                    point_no = int(frame.get("index", i)) + 1
                    has_next_frame = i + 1 < len(frames)
                    self._set_agent_control_context("shun_jin", "shun_jin", i)
                    self._control_checkpoint(
                        control,
                        stage="shun_jin",
                        current_action="shun_jin",
                        current_point_index=i,
                        next_stage="shun_jin",
                        next_point_index=i,
                        message=f"准备顺筋移动 点{point_no}",
                    )
                    self.update_preview_status("顺筋", frame.get("index", point_no - 1))
                    print(f"  移动到点{point_no}...")
                    motion_frames = ft._subdivide_shun_edge(
                        previous_contact_frame,
                        frame,
                        ft.FORCE_SHUN_SEGMENT_LENGTH_MM,
                    )
                    motion_failed = False
                    recontact_failed = False
                    point_tangent_release = False
                    segment_start_frame = previous_contact_frame
                    for substep_index, motion_frame in enumerate(motion_frames):
                        substep_no = substep_index + 1
                        substep_count = len(motion_frames)
                        self._set_agent_control_context(
                            "shun_jin",
                            "shun_jin",
                            i,
                            step_index=substep_index,
                        )
                        last_hover_pose = self._pose_from_frame_offset(
                            motion_frame,
                            -self.hover_height_mm,
                        )
                        pose = self._pose_from_frame_offset(motion_frame, offset)
                        move_context = (
                            f"顺筋移动 点{point_no}"
                            if substep_count == 1
                            else f"顺筋移动 点{point_no} 子段{substep_no}/{substep_count}"
                        )
                        self._begin_shun_segment_trace(
                            point_no, substep_no, substep_count, pose, offset
                        )
                        move_ok = False
                        tangent_n = None
                        try:
                            if (
                                getattr(self, "massage_target", None) == "back"
                                and segment_start_frame is not None
                            ):
                                offset, move_ok = self._slide_back_shun_subsegment(
                                    segment_start_frame, motion_frame, offset, move_context,
                                    record_retract_frame,
                                )
                                safety_abort = not move_ok
                            else:
                                move_ok = self._move_force_pose_checked(pose, move_context)
                            if not move_ok:
                                motion_failed = True
                                break
                            segment_start_frame = motion_frame
                            tangent_n, tangent_release = self._check_shun_tangential_force(
                                f"顺筋切向力检查 点{point_no} 子段{substep_no}/{substep_count}"
                            )
                        finally:
                            self._finish_shun_segment_trace(move_ok, tangent_n)
                        if tangent_release:
                            consecutive_tangent_releases += 1
                            point_tangent_release = True
                        has_more_contact_motion = substep_no < substep_count or has_next_frame
                        segment_release = (
                            previous_contact_frame is not None
                            and has_more_contact_motion
                            and ft.FORCE_SHUN_SEGMENT_LENGTH_MM > 0.0
                            and ft.FORCE_SHUN_RELEASE_LIFT_MM > 0.0
                        )
                        if tangent_release and not has_more_contact_motion:
                            print(
                                f"    警告：顺筋末段切向力 {tangent_n:.2f}N 超限，"
                                "立即结束并返回悬空位"
                            )
                            safety_abort = True
                            motion_failed = True
                            break
                        if has_more_contact_motion and (segment_release or tangent_release):
                            if tangent_release:
                                reason = f"切向力 {tangent_n:.2f}N 超限"
                            else:
                                reason = (
                                    f"接触子段完成（上限 {ft.FORCE_SHUN_SEGMENT_LENGTH_MM:.1f}mm）"
                                )
                            print(
                                f"  顺筋点{point_no} 子段{substep_no}/{substep_count}"
                                f"触发卸力：{reason}"
                            )
                            self._set_agent_control_context(
                                "shun_jin",
                                "segment_release",
                                i,
                                step_index=substep_index,
                            )
                            release_offset, release_ok = self._release_shun_contact(
                                motion_frame,
                                offset,
                                f"顺筋分段 点{point_no} 子段{substep_no}/{substep_count}",
                            )
                            if not release_ok:
                                safety_abort = True
                                motion_failed = True
                                break
                            resume_point_index = (
                                max(found_start_index, i - 1)
                                if substep_no < substep_count
                                else i
                            )
                            self._control_checkpoint(
                                control,
                                stage="shun_jin",
                                current_action="segment_release",
                                current_point_index=i,
                                next_stage="shun_jin",
                                next_point_index=resume_point_index,
                                message=(
                                    f"顺筋点{point_no} 子段{substep_no}/{substep_count}"
                                    "已卸力，可安全暂停"
                                ),
                                safe_to_pause=True,
                                extra={"current_step_index": substep_index},
                            )
                            if tangent_release and consecutive_tangent_releases >= 2:
                                print(
                                    f"    警告：顺筋连续 {consecutive_tangent_releases} 次切向力超限，"
                                    "已卸力并停止后续顺筋，请检查接触路径"
                                )
                                safety_abort = True
                                motion_failed = True
                                break
                            offset, reached = self._recontact_shun_after_release(
                                motion_frame,
                                release_offset,
                                f"顺筋下一段起点 点{point_no} 子段{substep_no}/{substep_count}",
                            )
                            if not reached:
                                print(
                                    f"    警告：顺筋点{point_no} 子段{substep_no}/{substep_count}"
                                    "卸力后未重新达到目标力"
                                )
                                # The contact was lost, but the robot is still in a
                                # recoverable state.  Retract to hover and let the
                                # next point search for contact from scratch.
                                recontact_failed = True
                                motion_failed = True
                                break

                    if motion_failed:
                        skipped_points.append(point_no)
                        ok = False
                        if recontact_failed:
                            recovered = (
                                last_hover_pose is not None
                                and self._move_force_pose_checked(
                                    last_hover_pose,
                                    f"顺筋点{point_no}重新贴合失败回悬空位",
                                    ft.MOVE_VEL_SLOW,
                                )
                            )
                            if not recovered:
                                print(
                                    f"    警告：顺筋点{point_no}重新贴合失败后回悬空位失败，"
                                    "停止后续顺筋"
                                )
                                safety_abort = True
                                break
                            previous_contact_frame = None
                            offset = -float(self.hover_height_mm)
                            if not ft.FT_CONTINUE_ON_POINT_ERROR:
                                break
                            print(
                                f"    警告：顺筋点{point_no}重新贴合失败，"
                                "已回悬空位，跳到下一个点重新寻找接触"
                            )
                            continue
                        if safety_abort or not ft.FT_CONTINUE_ON_POINT_ERROR:
                            break
                        recovered = (
                            last_hover_pose is not None
                            and self._move_force_pose_checked(
                                last_hover_pose,
                                f"顺筋点{point_no}移动失败回悬空位",
                                ft.MOVE_VEL_SLOW,
                            )
                        )
                        if not recovered:
                            print(f"    警告：顺筋点{point_no}移动失败后无法退离，停止后续顺筋")
                            safety_abort = True
                            break
                        previous_contact_frame = None
                        offset = -float(self.hover_height_mm)
                        print(f"    警告：顺筋点{point_no}移动失败，跳过该点继续")
                        continue
                    # After a segment recontact failure we deliberately reset the
                    # path anchor and offset.  The next point must approach from
                    # hover even when the optional per-point recontact is disabled.
                    needs_start_recontact = (
                        previous_contact_frame is None
                        and offset <= -float(self.hover_height_mm) + 1e-6
                    )
                    if needs_start_recontact or getattr(ft, "FORCE_SHUN_RECONTACT", True):
                        self._set_agent_control_context("shun_jin", "shun_recontact", i)
                        self._control_checkpoint(
                            control,
                            stage="shun_jin",
                            current_action="shun_recontact",
                            current_point_index=i,
                            next_stage="shun_jin",
                            next_point_index=i,
                            message=f"顺筋点{point_no}重新贴合目标力",
                        )
                        offset, reached = self._approach_to_target_force(
                            frame,
                            f"顺筋贴近补偿 点{point_no}",
                            start_offset_mm=offset,
                        )
                        if not reached:
                            skipped_points.append(point_no)
                            ok = False
                            if not ft.FT_CONTINUE_ON_POINT_ERROR:
                                break
                            recovered = (
                                last_hover_pose is not None
                                and self._move_force_pose_checked(
                                    last_hover_pose,
                                    f"顺筋点{point_no}重新贴合失败回悬空位",
                                    ft.MOVE_VEL_SLOW,
                                )
                            )
                            if not recovered:
                                safety_abort = True
                                break
                            previous_contact_frame = None
                            offset = -float(self.hover_height_mm)
                            print(
                                f"    警告：顺筋点{point_no}未重新达到目标力，"
                                "已回悬空位，跳到下一个点重新寻找接触"
                            )
                            continue
                    offset, hold_ok = self._hold_target_force(
                        frame,
                        0.0,
                        offset,
                        ft.FORCE_SHUN_DWELL_S,
                        f"顺筋保压 点{point_no}",
                    )
                    if not hold_ok:
                        skipped_points.append(point_no)
                        ok = False
                        if not ft.FT_CONTINUE_ON_POINT_ERROR:
                            break
                        hover_pose = self._pose_from_frame_offset(frame, -self.hover_height_mm)
                        if not self._move_force_pose_checked(
                            hover_pose,
                            f"顺筋点{point_no}保压失败回悬空位",
                            ft.MOVE_VEL_SLOW,
                        ):
                            print(f"    警告：顺筋点{point_no}保压失败后无法退离，停止后续顺筋")
                            safety_abort = True
                            break
                        previous_contact_frame = None
                        offset = -float(self.hover_height_mm)
                        print(f"    警告：顺筋点{point_no}保压失败，跳过该点继续")
                        continue
                    moved_count += 1
                    if not point_tangent_release:
                        consecutive_tangent_releases = 0
                    previous_contact_frame = frame
                    next_index = i + 1
                    request = self._control_checkpoint(
                        control,
                        stage="shun_jin",
                        current_action="shun_complete",
                        current_point_index=i,
                        next_stage="shun_jin" if next_index < len(frames) else "completed",
                        next_point_index=next_index if next_index < len(frames) else 0,
                        message=f"顺筋点{point_no}完成",
                        safe_to_pause=False,
                    )
                    if request == "pause_pending":
                        pause_hover_pose = self._pose_from_frame_offset(frame, -self.hover_height_mm)
                        if not self._move_force_pose_checked(pause_hover_pose, "顺筋暂停回悬空位"):
                            ok = False
                            if not ft.FT_CONTINUE_ON_POINT_ERROR:
                                break
                        self._set_agent_control_context("shun_jin", "pause_hover", i)
                        self._control_checkpoint(
                            control,
                            stage="shun_jin",
                            current_action="pause_hover",
                            current_point_index=i,
                            next_stage="shun_jin" if next_index < len(frames) else "completed",
                            next_point_index=next_index if next_index < len(frames) else 0,
                            message=f"顺筋点{point_no}已回到悬空位，可暂停",
                            safe_to_pause=True,
                        )
                if skipped_points:
                    print(f"    警告：顺筋跳过点: {skipped_points}")
                if moved_count <= 0:
                    print("    警告：顺筋没有完成任何候选点")
                    ok = False
            except MassageExecutionInterrupted:
                raise
            except Exception as exc:
                print(f"    警告：顺筋力控失败 ({exc})")
                ok = False
            finally:
                try:
                    if last_hover_pose is not None:
                        if not self._move_force_pose_checked(last_hover_pose, "顺筋结束回悬空位"):
                            if ft.FT_CONTINUE_ON_POINT_ERROR:
                                print("    警告：顺筋结束回悬空位失败，将继续返回安全位置")
                            else:
                                ok = False
                finally:
                    self._flush_shun_segment_traces()
            return ok

        moved_count = 0
        skipped_points = []
        for i in range(start_index, len(frames)):
            frame = frames[i]
            point_no = int(frame.get("index", i)) + 1
            self._set_agent_control_context("shun_jin", "shun_jin", i)
            self._control_checkpoint(
                control,
                stage="shun_jin",
                current_action="shun_jin",
                current_point_index=i,
                next_stage="shun_jin",
                next_point_index=i,
                message=f"准备顺筋移动 点{point_no}",
            )
            self.update_preview_status("顺筋", frame.get("index", i))
            print(f"  移动到点{point_no}...")
            pose = self._pose_from_frame_offset(frame, -self.hover_height_mm)
            ret = self.robot.MoveCart(
                desc_pos=pose,
                tool=ft.ROS2_TOOL,
                user=ft.ROS2_USER,
                vel=ft.MOVE_VEL_SLOW,
                blendT=ft.BLEND_BLOCKING,
            )
            if ret != 0:
                print(f"    警告：顺筋点{point_no}移动失败 (err={ret})")
                skipped_points.append(point_no)
                if not ft.FT_CONTINUE_ON_POINT_ERROR:
                    return False
                continue
            moved_count += 1
            next_index = i + 1
            self._control_checkpoint(
                control,
                stage="shun_jin",
                current_action="shun_complete",
                current_point_index=i,
                next_stage="shun_jin" if next_index < len(frames) else "completed",
                next_point_index=next_index if next_index < len(frames) else 0,
                message=f"顺筋点{point_no}完成",
            )
        if skipped_points:
            print(f"    警告：顺筋跳过点: {skipped_points}")
        return moved_count > 0 or ft.FT_CONTINUE_ON_POINT_ERROR

    def _roufa_pose_from_frame(
        self,
        frame,
        normal_offset_mm,
        long_offset_mm,
        short_offset_mm,
    ):
        """Build a local tangent-plane rubbing pose from a locked trajectory frame."""
        pose = self._pose_from_frame_offset(
            frame,
            normal_offset_mm,
            split_offset_mm=long_offset_mm,
        )
        normal_axis, long_axis = self._motion_axes_from_frame(frame)
        normal_axis = np.asarray(normal_axis, dtype=np.float64)
        long_axis = np.asarray(long_axis, dtype=np.float64)
        normal_norm = float(np.linalg.norm(normal_axis))
        long_norm = float(np.linalg.norm(long_axis))
        if normal_norm < 1e-9 or long_norm < 1e-9:
            raise RuntimeError("揉法轨迹帧缺少有效法向或长轴")
        normal_axis /= normal_norm
        long_axis /= long_norm
        short_axis = np.cross(normal_axis, long_axis)
        short_norm = float(np.linalg.norm(short_axis))
        if short_norm < 1e-9:
            raise RuntimeError("揉法轨迹帧的法向与长轴不能构成局部切平面")
        short_axis /= short_norm
        position = np.asarray(pose[:3], dtype=np.float64) + short_axis * float(short_offset_mm)
        pose[:3] = [float(value) for value in position]
        return pose

    def _roufa_sync_contact_offset(self, frame, reported_offset_mm, config, context):
        """Anchor the first ellipse to measured TCP feedback after force approach."""
        actual_pose = self.robot.get_controller_tcp_pose()
        if (
            actual_pose is None or len(actual_pose) < 6
            or not all(math.isfinite(float(value)) for value in actual_pose[:6])
        ):
            raise RuntimeError(f"{context}: 贴近后没有有效位姿反馈")
        normal_axis, _long_axis = self._motion_axes_from_frame(frame)
        normal_axis = np.asarray(normal_axis, dtype=np.float64)
        norm = float(np.linalg.norm(normal_axis))
        if norm < 1e-9:
            raise RuntimeError(f"{context}: 轨迹法向无效")
        normal_axis /= norm
        point = np.asarray(frame["point_mm"], dtype=np.float64)
        actual = np.asarray(actual_pose[:3], dtype=np.float64)
        measured_offset_mm = float(np.dot(actual - point, normal_axis) + ft.TOOL_TIP_LENGTH_MM)
        expected_center = point + normal_axis * (measured_offset_mm - ft.TOOL_TIP_LENGTH_MM)
        lateral_error_mm = float(np.linalg.norm(actual - expected_center))
        offset_error_mm = abs(measured_offset_mm - float(reported_offset_mm))
        if (
            not math.isfinite(measured_offset_mm)
            or measured_offset_mm < -float(self.hover_height_mm) - 2.0
            or measured_offset_mm > float(self.force_approach_max_offset_mm) + 2.0
            or lateral_error_mm > config.motion_step_mm
            or offset_error_mm > config.motion_step_mm
        ):
            raise RuntimeError(
                f"{context}: 贴近后位姿与报告不一致 "
                f"(法向偏差={offset_error_mm:.1f}mm, 横向偏差={lateral_error_mm:.1f}mm)"
            )
        return measured_offset_mm

    def _check_roufa_tangential_force(self, context, config):
        """Apply rubbing-specific lateral-force limits after the global hard checks."""
        if self.force_controller is None:
            return 0.0, False
        data = self.force_controller.check_limits(context)
        tangent_n = math.hypot(float(data[0]), float(data[1]))
        if config.tangent_release_n > 0.0 and tangent_n >= config.tangent_release_n:
            print(
                f"[Force] {context}: 揉法切向力达到停止阈值 "
                f"Ft={tangent_n:.2f}N >= {config.tangent_release_n:.2f}N"
            )
            return tangent_n, True
        if config.tangent_warn_n > 0.0 and tangent_n >= config.tangent_warn_n:
            print(
                f"[Force] {context}: 揉法切向力预警 "
                f"Ft={tangent_n:.2f}N >= {config.tangent_warn_n:.2f}N"
            )
        return tangent_n, False

    def _run_roufa_continuous_circle(self, frame, offset, config, context, circle_count=1):
        """Run consecutive ellipses with force correction inside the servo loop."""
        normal_axis, long_axis = self._motion_axes_from_frame(frame)
        normal_axis = np.asarray(normal_axis, dtype=np.float64)
        long_axis = np.asarray(long_axis, dtype=np.float64)
        normal_norm = float(np.linalg.norm(normal_axis))
        long_norm = float(np.linalg.norm(long_axis))
        if normal_norm < 1e-9 or long_norm < 1e-9:
            raise RuntimeError(f"{context}: 揉法局部轴无效")
        normal_axis /= normal_norm
        long_axis /= long_norm
        max_offset = max(float(self.force_approach_max_offset_mm), float(ft.FORCE_CONTACT_OFFSET_MM))
        tangent_limit = (
            config.tangent_release_n if config.tangent_release_n > 0.0
            else min(40.0, float(self.force_controller.tangential_force_limit))
        )
        result = self.force_controller.continuous_roufa(
            long_axis.tolist(),
            normal_axis.tolist(),
            config.radius_long_mm,
            config.radius_short_mm,
            config.circle_duration_s,
            min(0.0, max(-5.0, -float(self.hover_height_mm) - float(offset))),
            max(0.0, min(5.0, max_offset - float(offset))),
            tangent_limit,
            context,
            circle_count=circle_count,
        )
        _tangent_n, release = self._check_roufa_tangential_force(
            f"{context} 结束检查", config
        )
        if release:
            raise RuntimeError(f"{context}: 切向力达到揉法停止阈值")
        expected_offset = float(offset) + float(result["normal_correction_mm"])
        measured_offset = self._roufa_sync_contact_offset(
            frame, expected_offset, config, context
        )
        data = result["force"]
        print(
            f"[Force] {context}: 连续揉动完成 "
            f"elapsed={result['elapsed_s']:.2f}s, "
            f"normal_correction={result['normal_correction_mm']:+.2f}mm, "
            f"Fz={data[2]:.2f}N"
        )
        return measured_offset

    def execute_rou_fa(
        self,
        frames=None,
        start_index=0,
        start_repeat_index=0,
        start_step_index=0,
        config=None,
    ):
        """Execute short, force-controlled local ellipses and retract after every point."""
        from massage_methods.roufa import config_from_environment

        config = config or config_from_environment()
        config.validate()
        frames = list(frames) if frames is not None else list(self.massage_frames)
        if not frames:
            raise RuntimeError("揉法没有可用轨迹")
        if not ft.LASTTIME_ROS2_FORCE:
            raise RuntimeError("揉法必须使用 ROS2 恒力控制，拒绝非力控执行")

        start_index = min(max(0, int(start_index or 0)), len(frames) - 1)
        start_repeat_index = max(0, min(config.circles_per_point - 1, int(start_repeat_index or 0)))
        self._roufa_skipped_points = []

        for point_index in range(start_index, len(frames)):
            frame = frames[point_index]
            point_no = int(frame.get("index", point_index)) + 1
            if point_index > start_index:
                previous_frame = frames[point_index - 1]
                clearance_offset = -float(self.hover_height_mm) - config.transit_clearance_mm
                previous_high_pose = self._pose_from_frame_offset(
                    previous_frame, clearance_offset
                )
                target_high_pose = self._pose_from_frame_offset(frame, clearance_offset)
                if not self._move_roufa_pose_checked(
                    previous_high_pose,
                    f"揉法点间转场 点{point_no} 前点抬高",
                    config,
                    max_distance_mm=config.transit_max_distance_mm,
                    max_orientation_deg=config.transit_max_orientation_deg,
                    require_unloaded=True,
                ):
                    return False
                for leg_index, transit_pose in enumerate(
                    self._roufa_high_transit_targets(previous_high_pose, target_high_pose, config),
                    start=1,
                ):
                    if not self._move_roufa_pose_checked(
                        transit_pose,
                        f"揉法点间转场 点{point_no} 高位平移第{leg_index}段",
                        config,
                        max_distance_mm=config.transit_max_distance_mm,
                        max_orientation_deg=config.transit_max_orientation_deg,
                        require_unloaded=True,
                    ):
                        return False
            circle_start = start_repeat_index if point_index == start_index else 0
            step_start = 0

            offset = -float(self.hover_height_mm)
            point_ok = True
            contact_unreached = False
            retracted = False
            next_circle = circle_start
            next_step = step_start
            try:
                self._set_agent_control_context("rou_fa", "move_to_hover", point_index, circle_start, step_start)
                self.update_preview_status("揉法移动到悬空位", frame.get("index", point_index))
                if not self._move_to_roufa_hover_for_force(
                    frame,
                    f"揉法悬空位 点{point_no}",
                    config,
                ):
                    point_ok = False
                else:
                    offset, reached = self._approach_to_target_force(
                        frame,
                        f"揉法贴近中心 点{point_no}",
                    )
                    if not reached:
                        point_ok = False
                        contact_unreached = True
                    else:
                        offset = self._roufa_sync_contact_offset(
                            frame, offset, config, f"揉法贴近中心 点{point_no}"
                        )

                # Standard two-circle rubbing fits in one block. Longer settings
                # retain intermediate control checkpoints.
                block_limit = max(1, int(5.0 / config.circle_duration_s))
                circle_index = circle_start
                while point_ok and circle_index < config.circles_per_point:
                    circle_count = min(block_limit, config.circles_per_point - circle_index)
                    last_circle = circle_index + circle_count
                    circle_label = (
                        str(last_circle) if circle_count == 1
                        else f"{circle_index + 1}–{last_circle}"
                    )
                    circle_context = f"揉法 点{point_no} 圈{circle_label}/{config.circles_per_point}"
                    next_circle = circle_index
                    next_step = 0
                    self._set_agent_control_context(
                        "rou_fa", "ellipse", point_index, circle_index, 0
                    )
                    request = self._agent_control_checkpoint(
                        message=f"{circle_context} 连续揉动准备",
                        safe_to_pause=False,
                        next_stage="rou_fa",
                        next_action="ellipse",
                        next_point_index=point_index,
                        next_repeat_index=circle_index,
                        next_step_index=0,
                    )
                    if request in {"pause_pending", "stop_pending"}:
                        point_ok = False
                        break
                    offset = self._run_roufa_continuous_circle(
                        frame,
                        offset,
                        config,
                        circle_context,
                        circle_count=circle_count,
                    )
                    circle_index = last_circle
                    next_circle = circle_index
                    next_step = 0
            except MassageExecutionInterrupted:
                raise
            except Exception as exc:
                print(f"    警告：揉法点{point_no}力控失败 ({exc})")
                if isinstance(getattr(self, "last_action_report", None), dict):
                    self.last_action_report.update(
                        status="error", error=f"揉法点{point_no}力控失败：{exc}",
                        roufa_ok=False, success=False,
                    )
                point_ok = False
            finally:
                # A failed approach may still be touching the body.  Always
                # retract before returning, as the point-press action does.
                next_point = point_index + 1
                completed_point = point_ok and next_circle >= config.circles_per_point
                if completed_point:
                    next_circle = 0
                    next_step = 0
                retracted = self._retract_to_hover(
                    frame,
                    f"揉法结束回悬空位 点{point_no}",
                    roufa_config=config,
                    next_stage="rou_fa" if next_point < len(frames) else "completed",
                    next_action="move_to_hover" if next_point < len(frames) else "completed",
                    next_point_index=next_point if next_point < len(frames) else 0,
                    next_repeat_index=next_circle,
                    next_step_index=next_step,
                )
                if not retracted:
                    point_ok = False

            if not point_ok:
                if contact_unreached and retracted and ft.FT_CONTINUE_ON_POINT_ERROR:
                    self._roufa_skipped_points.append(point_no)
                    print(
                        f"[RouFa] 点{point_no}到法向偏移{offset:+.1f}mm仍未达到"
                        f"{self._current_force_target_n():.1f}N，已回悬空位并跳过"
                    )
                    start_repeat_index = 0
                    start_step_index = 0
                    continue
                # Contact anomalies and pause/stop requests never skip to another point.
                if isinstance(getattr(self, "last_action_report", None), dict):
                    self.last_action_report.update(roufa_ok=False, success=False)
                    if self.last_action_report.get("status") != "error":
                        self.last_action_report.update(
                            status="error", error=f"揉法点{point_no}未完成，已停止后续揉法"
                        )
                return False

            start_repeat_index = 0
            start_step_index = 0
        return True

    def _validate_roufa_reachability(self, frames, config):
        """Reject the entire rubbing action if any local ellipse pose is unreachable."""
        from massage_methods.roufa import ellipse_offsets

        def reject(message):
            print(f"[RouFaReach] {message}")
            if isinstance(self.last_action_report, dict):
                self.last_action_report.update(status="error", error=message)
            return False

        max_offset = max(float(self.force_approach_max_offset_mm), float(ft.FORCE_CONTACT_OFFSET_MM))
        probes = [(0.0, 0.0)] + list(ellipse_offsets(config))
        for fallback_index, frame in enumerate(frames):
            point_no = int(frame.get("index", fallback_index)) + 1
            hover_pose = self._roufa_pose_from_frame(
                frame,
                -float(self.hover_height_mm),
                0.0,
                0.0,
            )
            if not self._pose_ik_ok(hover_pose):
                return reject(f"揉法点{point_no}悬空位不可达，拒绝执行")
            transit_pose = self._pose_from_frame_offset(
                frame,
                -float(self.hover_height_mm) - config.transit_clearance_mm,
            )
            if not self._pose_ik_ok(transit_pose):
                return reject(f"揉法点{point_no}高位转场点不可达，拒绝执行")
            if fallback_index > 0:
                if getattr(self, "massage_target", None) == "back":
                    point_gap_mm = float(np.linalg.norm(
                        np.asarray(frame["point_mm"], dtype=np.float64)
                        - np.asarray(frames[fallback_index - 1]["point_mm"], dtype=np.float64)
                    ))
                    if not math.isfinite(point_gap_mm) or point_gap_mm > 80.0:
                        return reject(
                            f"揉法点{point_no}与前一可执行点相距 {point_gap_mm:.1f}mm，"
                            "超过 80mm，拒绝跨越缺失点"
                        )
                previous_pose = self._pose_from_frame_offset(
                    frames[fallback_index - 1],
                    -float(self.hover_height_mm) - config.transit_clearance_mm,
                )
                try:
                    transit_targets = self._roufa_high_transit_targets(
                        previous_pose, transit_pose, config
                    )
                except ValueError as exc:
                    return reject(f"揉法点{point_no}{exc}，拒绝执行")
                if len(transit_targets) > 1:
                    print(f"[RouFaReach] 点{point_no}高位转场拆为 {len(transit_targets)} 段")
                ik_config = int(
                    (getattr(self, "back_posture_seed", None) or {}).get(
                        "ik_config", getattr(self.robot, "default_ik_config", -1)
                    )
                )
                ret, previous_joints = self.robot.inverse_kin_joints_deg(
                    previous_pose, config=ik_config
                )
                if ret != 0 or previous_joints is None or len(previous_joints) != 6:
                    return reject(f"揉法点{point_no}高位转场起点关节逆解失败，拒绝执行")
                route_waypoints = []
                leg_start = previous_pose
                for leg_target in transit_targets:
                    route_waypoints.extend(self._roufa_motion_waypoints(
                        leg_start, leg_target, config, high_transit=True
                    ))
                    leg_start = route_waypoints[-1]
                if getattr(self, "massage_target", None) == "back":
                    for segment_index, waypoint in enumerate(route_waypoints, start=1):
                        clearance_mm = self._roufa_tip_clearance_mm(waypoint, frames)
                        if clearance_mm < float(self.hover_height_mm):
                            return reject(
                                f"揉法点{point_no}高位转场第{segment_index}段按摩头"
                                f"距背部轨迹仅 {clearance_mm:.1f}mm，"
                                f"低于 {self.hover_height_mm:.1f}mm 悬空要求，拒绝执行"
                            )
                for segment_index, waypoint in enumerate(route_waypoints, start=1):
                    ret, joints = self.robot.inverse_kin_joints_deg(
                        waypoint, config=ik_config
                    )
                    if ret != 0 or joints is None or len(joints) != 6:
                        return reject(
                            f"揉法点{point_no}高位转场第{segment_index}段不可达，拒绝执行"
                        )
                    joint_step_deg = max(
                        abs(float(after) - float(before))
                        for before, after in zip(previous_joints, joints)
                    )
                    if not math.isfinite(joint_step_deg) or joint_step_deg > config.transit_joint_step_deg:
                        return reject(
                            f"揉法点{point_no}高位转场第{segment_index}段关节跳变 "
                            f"{joint_step_deg:.1f}° 超过 {config.transit_joint_step_deg:.1f}°，拒绝执行"
                        )
                    previous_joints = joints
            for long_offset_mm, short_offset_mm in probes:
                pose = self._roufa_pose_from_frame(
                    frame,
                    max_offset,
                    long_offset_mm,
                    short_offset_mm,
                )
                if not self._pose_ik_ok(pose):
                    return reject(
                        f"揉法点{point_no}椭圆包络不可达 "
                        f"(long={long_offset_mm:+.1f}mm, short={short_offset_mm:+.1f}mm)，拒绝执行"
                    )
        print(f"[RouFaReach] {len(frames)} 个点的悬空位和完整椭圆包络均可达")
        return True

    def execute_massage_actions(
        self,
        actions=None,
        frames=None,
        control=None,
        start_stage=None,
        start_point_index=0,
        start_action=None,
        start_repeat_index=0,
        start_step_index=0,
    ):
        actions = normalize_massage_actions(actions)
        use_current_frames = frames is None
        frames = list(frames) if frames is not None else list(self.massage_frames)
        if not frames:
            raise RuntimeError("没有可执行按摩轨迹，请先完成经络检测/轨迹锁定")

        print("\n开始执行按摩动作接口...")
        print(f"动作列表: {', '.join(actions)}")
        self.last_action_report = {
            "actions": actions,
            "point_count": len(frames),
            "point_failures": [],
            "shun_ok": None,
            "roufa_ok": None,
            "success": False,
            "status": "running",
        }

        point_actions = [action for action in actions if action in {"dian_jin", "fen_jin"}]
        run_shun = "shun_jin" in actions
        run_roufa = "rou_fa" in actions
        roufa_config = None
        if run_roufa:
            # This is deliberately before every robot/force-controller initialization.
            from massage_methods.roufa import config_from_environment, require_enabled

            require_enabled()
            roufa_config = config_from_environment()
        dian_action_text = (
            "点筋小幅上下拨动"
            if ft.DIAN_JIN_MODE in {"small_fen", "small-fen", "small_split", "split", "fen"}
            else "点筋"
        )
        point_failures = []
        shun_candidate_frames = []
        shun_ok = True
        roufa_ok = None
        all_roufa_points_missed = False
        start_stage = start_stage or _stage_for_actions(actions)
        start_point_index = max(0, int(start_point_index or 0))
        start_repeat_index = max(0, int(start_repeat_index or 0))
        start_step_index = max(0, int(start_step_index or 0))
        previous_agent_control = self._agent_control
        previous_agent_stage = self._agent_control_stage
        previous_agent_action = self._agent_control_action
        previous_agent_point_index = self._agent_control_point_index
        previous_agent_repeat_index = self._agent_control_repeat_index
        previous_agent_step_index = self._agent_control_step_index
        previous_agent_pause_pending = self._agent_pause_pending
        previous_agent_stop_pending = self._agent_stop_pending
        previous_agent_last_checkpoint = self._agent_last_checkpoint
        previous_agent_point_actions = self._agent_point_actions
        previous_agent_run_shun = self._agent_run_shun
        previous_agent_point_count = self._agent_point_count
        self._agent_control = control
        self._agent_pause_pending = False
        self._agent_stop_pending = False
        self._agent_last_checkpoint = {}
        self._agent_point_actions = list(point_actions)
        self._agent_run_shun = bool(run_shun)
        self._agent_point_count = len(frames)
        resume_from_local_hover = bool(
            start_action
            or start_repeat_index > 0
            or start_step_index > 0
            or (start_stage == "shun_jin" and start_point_index > 0)
            or (start_stage == "rou_fa" and start_point_index > 0)
        )
        roufa_hover_recovery = False
        # A previous guarded run can stop at a locked hover pose.  A
        # generic vertical lift from that low, back-facing pose is not always
        # kinematically reachable.  Only for rubbing, recognise that exact
        # already-safe pose and confirm it again below instead of attempting
        # the unrelated lift.  Any other starting pose retains the normal
        # complete safe-height transit.
        if run_roufa and not resume_from_local_hover and start_stage == "rou_fa":
            hover_matches = []
            for frame_index, frame in enumerate(frames):
                hover_pose = self._pose_from_frame_offset(
                    frame,
                    -float(self.hover_height_mm),
                )
                at_hover, pos_dist, ori_dist = self._current_pose_close_to(
                    hover_pose,
                    pos_tol=3.0,
                    ori_tol=3.0,
                )
                if at_hover:
                    hover_matches.append((frame_index, pos_dist, ori_dist))
            if hover_matches:
                hover_index, pos_dist, ori_dist = min(hover_matches, key=lambda item: item[1])
                start_point_index = hover_index
                start_repeat_index = 0
                start_step_index = 0
                resume_from_local_hover = True
                roufa_hover_recovery = True
                print(
                    f"[RouFa] 当前已在锁定轨迹点{hover_index + 1}悬空位，"
                    f"跳过原地安全高度抬升 (pos={pos_dist:.2f}mm, ori={ori_dist:.2f}deg)"
                )

        self._set_agent_control_context(
            start_stage,
            "prepare",
            start_point_index,
            start_repeat_index,
            start_step_index,
        )

        try:
            if resume_from_local_hover:
                if roufa_hover_recovery:
                    checkpoint_message = "揉法已在锁定悬空位，跳过原地安全高度抬升"
                    print("从锁定揉法悬空位开始，跳过安全高度抬升...")
                    self.update_preview_status("从锁定揉法悬空位开始")
                else:
                    checkpoint_message = "从暂停悬空位继续，跳过安全高度抬升"
                    print("从暂停悬空位继续，跳过安全高度抬升...")
                    self.update_preview_status("从暂停悬空位继续")
                self._control_checkpoint(
                    control,
                    stage=start_stage,
                    current_action="prepare",
                    current_point_index=start_point_index,
                    next_stage=start_stage,
                    next_point_index=start_point_index,
                    message=checkpoint_message,
                )
                current_pose = self.robot.get_actual_tcp_pose()
                safe_pose = [float(v) for v in current_pose]
                self.motion_orientation = [safe_pose[3], safe_pose[4], safe_pose[5]]
                safe_z = float(getattr(ft, "ROS2_LIFT_SAFE_Z_MM", 300.0))
                if safe_pose[2] < safe_z:
                    safe_pose[2] = safe_z
            else:
                print("移动到安全高度...")
                self.update_preview_status("移动到安全高度")
                self._control_checkpoint(
                    control,
                    stage=start_stage,
                    current_action="prepare",
                    current_point_index=start_point_index,
                    next_stage=start_stage,
                    next_point_index=start_point_index,
                    message="准备移动到安全高度",
                )
                safe_pose, should_move_to_safe = self._build_session_safe_pose()
                if run_roufa and start_stage == "rou_fa":
                    if should_move_to_safe and not self._move_cart_checked(
                        safe_pose,
                        "揉法移动到安全高度",
                        roufa_config.motion_speed_percent,
                    ):
                        return False
                elif not self._move_to_initial_safe_pose(safe_pose, should_move_to_safe):
                    return False

            if not self._activate_back_posture_seed():
                return False
            if not self._adjust_leg_frames_for_reachability():
                return False
            if not self._adjust_back_frames_for_reachability():
                return False
            if run_roufa and use_current_frames:
                point_failures.extend(
                    (point, "预检不可达")
                    for point in getattr(self, "_back_preflight_skipped_points", [])
                )
                self.last_action_report["point_failures"] = [
                    {"point": int(point), "stage": str(stage)}
                    for point, stage in point_failures
                ]
            if use_current_frames:
                frames = list(self.massage_frames)
                self.last_action_report["point_count"] = len(frames)
                self._agent_point_count = len(frames)

            if run_roufa and not self._validate_roufa_reachability(frames, roufa_config):
                return False

            if ft.LASTTIME_ROS2_FORCE:
                if not resume_from_local_hover or run_roufa:
                    initial_action = (
                        "shun_jin"
                        if start_stage == "shun_jin" and run_shun
                        else "rou_fa"
                        if start_stage == "rou_fa" and run_roufa
                        else "point_actions"
                    )
                    self.set_force_target_n(
                        self._force_target_for_session_action(initial_action),
                        context="顺筋目标力"
                        if initial_action == "shun_jin"
                        else "揉法目标力"
                        if initial_action == "rou_fa"
                        else "点筋/分筋目标力",
                    )
                print(f"初始化 {self.force_target_n:.1f}N 恒力控制（请确认末端悬空无接触）...")
                self.init_force_controller()

            if start_stage == "point_actions" and point_actions:
                first_index = min(start_point_index, len(frames) - 1)
            elif start_stage == "shun_jin" and run_shun:
                first_index = min(start_point_index, len(frames) - 1)
            elif start_stage == "rou_fa" and run_roufa:
                first_index = min(start_point_index, len(frames) - 1)
            else:
                first_index = 0

            first_frame = frames[first_index]
            self.update_preview_status("移动到起始位置", first_frame.get("index", 0))
            first_pose = self._pose_from_frame_offset(first_frame, -self.hover_height_mm)
            if resume_from_local_hover:
                if not self._move_cart_checked(
                    first_pose,
                    "确认暂停悬空位",
                    getattr(ft, "TRANSIT_MOVE_VEL_SLOW", ft.MOVE_VEL_SLOW),
                    required=False,
                ):
                    print("确认暂停悬空位失败，停止继续，避免安全高度抬升转场")
                    return False
            else:
                if not self._move_to_start_frame(
                    frames,
                    first_index,
                    "移动到起始位置",
                    roufa_config.motion_speed_percent
                    if run_roufa and start_stage == "rou_fa"
                    else ft.TRANSIT_MOVE_VEL_FAST,
                ):
                    return False

            if point_actions and start_stage == "point_actions" and start_point_index < len(frames):
                print("\n执行点位动作...")
                for i in range(start_point_index, len(frames)):
                    frame = frames[i]
                    point_no = int(frame.get("index", i)) + 1
                    self._set_agent_control_context("point_actions", "move_to_hover", i)
                    self._control_checkpoint(
                        control,
                        stage="point_actions",
                        current_action="move_to_hover",
                        current_point_index=i,
                        next_stage="point_actions",
                        next_point_index=i,
                        message=f"准备处理点{point_no}",
                    )
                    self.update_preview_status("到达悬空位", i)
                    print(f"\n处理点 {point_no}/{len(frames)}...")
                    hover_pose = self._pose_from_frame_offset(frame, -self.hover_height_mm)
                    if resume_from_local_hover and i == start_point_index:
                        hover_ok = self._move_cart_checked(
                            hover_pose,
                            "确认当前点悬空位",
                            getattr(ft, "TRANSIT_MOVE_VEL_SLOW", ft.MOVE_VEL_SLOW),
                            required=False,
                        )
                    else:
                        hover_ok = self._move_to_hover_with_fallback(hover_pose, "移动到悬空位")
                    if not hover_ok:
                        point_failures.append((point_no, "悬空位"))
                        print(f"    警告：点{point_no}悬空位不可达，跳过该点")
                        if not ft.FT_CONTINUE_ON_POINT_ERROR:
                            return False
                        continue

                    shun_candidate_frames.append(frame)
                    skip_remaining_point_actions = False
                    resume_action = start_action if i == start_point_index else None
                    resume_repeat_index = start_repeat_index if i == start_point_index else 0
                    resume_step_index = start_step_index if i == start_point_index else 0
                    skip_dian_jin = resume_action in {
                        "fen_jin",
                        "point_complete",
                        "move_to_next",
                        "move_to_hover_next",
                        "move_to_shun_start",
                        "shun_jin",
                        "completed",
                    }
                    skip_fen_jin = resume_action in {
                        "point_complete",
                        "move_to_next",
                        "move_to_hover_next",
                        "move_to_shun_start",
                        "shun_jin",
                        "completed",
                    }

                    if "dian_jin" in point_actions and not skip_dian_jin:
                        print(f"  {dian_action_text}...")
                        dian_start_repeat = resume_repeat_index if resume_action == "dian_jin" else 0
                        self._set_agent_control_context("point_actions", "dian_jin", i, dian_start_repeat, 0)
                        self._control_checkpoint(
                            control,
                            stage="point_actions",
                            current_action="dian_jin",
                            current_point_index=i,
                            next_stage="point_actions",
                            next_point_index=i,
                            message=f"准备执行点{point_no}{dian_action_text}",
                            extra={
                                "current_repeat_index": dian_start_repeat,
                                "current_step_index": 0,
                                "next_repeat_index": dian_start_repeat,
                                "next_step_index": 0,
                            },
                        )
                        if not self.execute_dian_jin(
                            frame,
                            start_repeat_index=dian_start_repeat,
                        ):
                            point_failures.append((point_no, dian_action_text))
                            print(f"    警告：点{point_no}{dian_action_text}失败")
                            if not ft.FT_CONTINUE_ON_POINT_ERROR:
                                return False
                            skip_remaining_point_actions = True

                    if "fen_jin" in point_actions and not skip_remaining_point_actions and not skip_fen_jin:
                        print("  分筋...")
                        fen_start_repeat = resume_repeat_index if resume_action == "fen_jin" else 0
                        fen_start_step = resume_step_index if resume_action == "fen_jin" else 0
                        self._set_agent_control_context(
                            "point_actions",
                            "fen_jin",
                            i,
                            fen_start_repeat,
                            fen_start_step,
                        )
                        self._control_checkpoint(
                            control,
                            stage="point_actions",
                            current_action="fen_jin",
                            current_point_index=i,
                            next_stage="point_actions",
                            next_point_index=i,
                            message=f"准备执行点{point_no}分筋",
                            extra={
                                "current_repeat_index": fen_start_repeat,
                                "current_step_index": fen_start_step,
                                "next_repeat_index": fen_start_repeat,
                                "next_step_index": fen_start_step,
                            },
                        )
                        if not self.execute_fen_jin(
                            frame,
                            start_repeat_index=fen_start_repeat,
                            start_step_index=fen_start_step,
                        ):
                            point_failures.append((point_no, "分筋"))
                            print(f"    警告：点{point_no}分筋失败")
                            if not ft.FT_CONTINUE_ON_POINT_ERROR:
                                return False

                    next_stage = "point_actions"
                    next_point_index = i + 1
                    if next_point_index >= len(frames):
                        next_stage = "shun_jin" if run_shun else "completed"
                        next_point_index = 0
                    self._set_agent_control_context("point_actions", "point_complete", i)
                    self._control_checkpoint(
                        control,
                        stage="point_actions",
                        current_action="point_complete",
                        current_point_index=i,
                        next_stage=next_stage,
                        next_point_index=next_point_index,
                        message=f"点{point_no}点位动作完成",
                    )
            else:
                shun_candidate_frames = list(frames)

            if point_failures:
                summary = ", ".join(f"点{point}:{stage}" for point, stage in point_failures)
                print(f"\n[容错] 点位动作阶段跳过: {summary}")

            if point_actions and start_stage == "point_actions" and start_point_index > 0 and run_shun:
                shun_candidate_frames = list(frames)

            if run_roufa:
                if not (resume_from_local_hover and start_stage == "rou_fa"):
                    self.set_force_target_n(
                        self._force_target_for_session_action("rou_fa"),
                        context="揉法目标力",
                    )
                print("\n执行揉法动作...")
                roufa_start_index = start_point_index if start_stage == "rou_fa" else 0
                roufa_start_index = min(max(0, roufa_start_index), len(frames) - 1)
                self._set_agent_control_context(
                    "rou_fa",
                    "move_to_hover",
                    roufa_start_index,
                    start_repeat_index if start_stage == "rou_fa" else 0,
                    start_step_index if start_stage == "rou_fa" else 0,
                )
                roufa_completed = self.execute_rou_fa(
                    frames,
                    start_index=roufa_start_index,
                    start_repeat_index=start_repeat_index if start_stage == "rou_fa" else 0,
                    start_step_index=start_step_index if start_stage == "rou_fa" else 0,
                    config=roufa_config,
                )
                if not roufa_completed:
                    roufa_ok = False
                    print("    警告：揉法已回当前点悬空位并停止，不继续后续动作")
                    return False
                roufa_skipped = list(getattr(self, "_roufa_skipped_points", []))
                point_failures.extend((point, "揉法接触不足") for point in roufa_skipped)
                roufa_ok = not roufa_skipped
                all_roufa_points_missed = (
                    actions == ["rou_fa"]
                    and roufa_start_index == 0
                    and len(roufa_skipped) == len(frames)
                )

            if run_shun:
                shun_frames = shun_candidate_frames or list(frames)
                if not shun_candidate_frames:
                    print("[容错] 没有已确认可达悬空点，顺筋将尝试原始轨迹")

                if not (resume_from_local_hover and start_stage == "shun_jin"):
                    self.set_force_target_n(
                        self._force_target_for_session_action("shun_jin"),
                        context="顺筋目标力",
                    )
                shun_first_frame = shun_frames[0]
                shun_start_index = start_point_index if start_stage == "shun_jin" else 0
                shun_start_index = min(max(0, shun_start_index), len(shun_frames) - 1)
                shun_first_frame = shun_frames[shun_start_index]
                already_at_shun_start = False
                if (
                    not point_actions
                    and not run_roufa
                    and shun_start_index == first_index
                    and shun_first_frame is first_frame
                ):
                    already_at_shun_start, pos_dist, ori_dist = self._current_pose_close_to(
                        first_pose
                    )
                    if already_at_shun_start:
                        print(
                            "\n已在顺筋起点悬空位，跳过重复转场 "
                            f"(pos={pos_dist:.2f}mm, ori={ori_dist:.2f}deg)"
                        )
                self.update_preview_status("回到顺筋起点", shun_first_frame.get("index", 0))
                self._set_agent_control_context("shun_jin", "move_to_shun_start", shun_start_index)
                self._control_checkpoint(
                    control,
                    stage="shun_jin",
                    current_action="move_to_shun_start",
                    current_point_index=shun_start_index,
                    next_stage="shun_jin",
                    next_point_index=shun_start_index,
                    message=(
                        "已在顺筋起点悬空位"
                        if already_at_shun_start
                        else "准备回到顺筋起点"
                    ),
                )
                if not already_at_shun_start:
                    print("\n回到顺筋起点...")
                    with ft._RobotMotionSpeedScaleOverride(ft.SHUN_JIN_MOTION_SPEED_SCALE):
                        if not self._move_to_start_frame(
                            shun_frames,
                            shun_start_index,
                            "回到顺筋起点",
                            ft.MOVE_VEL_FAST,
                        ):
                            print("    警告：回到顺筋起点失败，仍将尝试顺筋")
                            if not ft.FT_CONTINUE_ON_POINT_ERROR:
                                return False

                print("\n执行顺筋动作...")
                shun_ok = self.execute_shun_jin(
                    shun_frames,
                    start_index=shun_start_index,
                    control=control,
                )
                if not shun_ok:
                    print("    警告：顺筋阶段未完全成功，继续返回安全位置")
                    if not ft.FT_CONTINUE_ON_POINT_ERROR:
                        return False

            print("\n返回安全位置...")
            self.update_preview_status("返回安全位置")
            if not self._move_to_work_pose(
                safe_pose,
                "返回安全位置",
                roufa_config.motion_speed_percent if run_roufa else ft.TRANSIT_MOVE_VEL_FAST,
            ):
                self.last_action_report.update(status="error", error="按摩结束后返回安全位置失败")
                return False

            partial = bool(point_failures) or (run_shun and not shun_ok) or (run_roufa and not roufa_ok)
            success = not partial
            self.last_action_report = {
                "actions": actions,
                "point_count": len(frames),
                "point_failures": [
                    {"point": int(point), "stage": str(stage)}
                    for point, stage in point_failures
                ],
                "shun_ok": bool(shun_ok) if run_shun else None,
                "roufa_ok": bool(roufa_ok) if run_roufa else None,
                "success": bool(success),
                "status": "partial" if partial else "completed",
            }
            if all_roufa_points_missed:
                message = "所有揉法点位均未达到目标接触力，机械臂已返回安全位置"
                self.last_action_report.update(status="error", error=message)
                print(f"\n{message}")
                return False
            if partial:
                print("\n按摩动作接口执行完成（部分完成，存在跳过/失败点）")
            else:
                print("\n按摩动作接口执行完成")
            return bool(success)
        except MassageExecutionInterrupted as exc:
            self.last_action_report = {
                "actions": actions,
                "point_count": len(frames),
                "point_failures": [
                    {"point": int(point), "stage": str(stage)}
                    for point, stage in point_failures
                ],
                "shun_ok": bool(shun_ok) if run_shun else None,
                "roufa_ok": bool(roufa_ok) if run_roufa else None,
                "success": False,
                "status": exc.status,
                "checkpoint": exc.checkpoint,
            }
            print(f"\n按摩动作已{('暂停' if exc.status == 'paused' else '停止')}")
            return False
        except Exception as exc:
            self.last_action_report = {
                "actions": actions,
                "point_count": len(frames),
                "point_failures": [
                    {"point": int(point), "stage": str(stage)}
                    for point, stage in point_failures
                ],
                "shun_ok": bool(shun_ok) if run_shun else None,
                "roufa_ok": bool(roufa_ok) if run_roufa else None,
                "success": False,
                "status": "error",
                "error": str(exc),
            }
            print(f"\n错误：{exc}")
            return False
        finally:
            self._agent_control = previous_agent_control
            self._agent_control_stage = previous_agent_stage
            self._agent_control_action = previous_agent_action
            self._agent_control_point_index = previous_agent_point_index
            self._agent_control_repeat_index = previous_agent_repeat_index
            self._agent_control_step_index = previous_agent_step_index
            self._agent_pause_pending = previous_agent_pause_pending
            self._agent_stop_pending = previous_agent_stop_pending
            self._agent_last_checkpoint = previous_agent_last_checkpoint
            self._agent_point_actions = previous_agent_point_actions
            self._agent_run_shun = previous_agent_run_shun
            self._agent_point_count = previous_agent_point_count
            self.close_force_controller()


class FTMassageAgentInterface:
    """Importable facade for agent and script usage."""

    def __init__(self, massage_target="back", demo=None):
        self.demo = demo if demo is not None else AgentFTMassageDemo(massage_target=massage_target)
        self.robot_initialized = self.demo.robot is not None

    def _result(self, ok, operation, **extra):
        data = {
            "ok": bool(ok),
            "operation": operation,
            "target": self.demo.massage_target,
            "target_label": ft._massage_target_label(self.demo.massage_target),
        }
        data.update(extra)
        return data

    def _error_result(self, operation, exc, raise_on_error):
        if raise_on_error:
            raise exc
        return self._result(
            False,
            operation,
            error=str(exc),
            exception_type=exc.__class__.__name__,
        )

    def close_vision(self):
        detector = getattr(self.demo, "detector", None)
        pipeline = getattr(detector, "pipeline", None)
        if pipeline is not None:
            try:
                pipeline.stop()
            except Exception:
                pass

    def close_robot(self):
        self.demo.close_force_controller()
        robot = getattr(self.demo, "robot", None)
        if robot is not None:
            try:
                if hasattr(robot, "close"):
                    robot.close()
                elif hasattr(robot, "CloseRPC"):
                    robot.CloseRPC()
            except Exception:
                pass
        self.demo.robot = None
        self.robot_initialized = False

    def detect_meridian(
        self,
        save=True,
        display=False,
        timeout_s=None,
        stable_frames=None,
        raise_on_error=False,
    ):
        try:
            if ft._is_thigh_target(self.demo.massage_target):
                ok = self.demo.capture_thigh_trajectory_for_agent(
                    timeout_s=timeout_s,
                    stable_frames=stable_frames,
                    display=display,
                )
            else:
                ok = self.demo.capture_back_trajectory(
                    timeout_s=timeout_s,
                    stable_frames=stable_frames,
                    display=display,
                )
            if not ok:
                return self._result(False, "detect_meridian", error="检测未成功或超时")

            trajectory_path = None
            if save:
                trajectory_path = self.demo.save_current_trajectory()
            return self._result(
                True,
                "detect_meridian",
                trajectory=self.demo.trajectory_summary(trajectory_path),
            )
        except Exception as exc:
            return self._error_result("detect_meridian", exc, raise_on_error)

    def load_trajectory(self, path, raise_on_error=False):
        try:
            path = Path(path)
            if (
                CAMERA_TO_ROBOT_FILE.is_file()
                and path.stat().st_mtime_ns < CAMERA_TO_ROBOT_FILE.stat().st_mtime_ns
            ):
                raise RuntimeError(
                    "轨迹生成时间早于当前相机标定，禁止执行旧机器人坐标；"
                    f"请重新检测后再按摩: {path}"
                )
            with path.open("r", encoding="utf-8") as f:
                data = json.load(f)

            frames = data.get("frames") or []
            if not frames:
                raise RuntimeError(f"轨迹文件没有 frames: {path}")
            self.demo.massage_frames = frames
            self.demo.massage_pixels = data.get("pixels") or [
                frame.get("pixel") for frame in frames if frame.get("pixel") is not None
            ]
            self.demo.massage_points_mm = data.get("points_mm") or [
                frame.get("point_mm") for frame in frames if frame.get("point_mm") is not None
            ]
            if not self.demo._filter_back_trajectory_quality():
                raise RuntimeError("背部轨迹异常点过多，请重新检测后再按摩")
            if "hover_height_mm" in data:
                self.demo.hover_height_mm = float(data["hover_height_mm"])
            if "force_target_n" in data:
                self.demo.force_target_n = float(data["force_target_n"])
            self.demo.last_trajectory_path = path
            return self._result(
                True,
                "load_trajectory",
                trajectory=self.demo.trajectory_summary(path),
            )
        except Exception as exc:
            return self._error_result("load_trajectory", exc, raise_on_error)

    def init_robot(self, raise_on_error=False):
        try:
            if self.demo.robot is None:
                self.demo.init_robot()
            self.robot_initialized = True
            return self._result(True, "init_robot")
        except Exception as exc:
            return self._error_result("init_robot", exc, raise_on_error)

    def execute_actions(
        self,
        actions=None,
        raise_on_error=False,
        control=None,
        start_stage=None,
        start_point_index=0,
        start_action=None,
        start_repeat_index=0,
        start_step_index=0,
    ):
        try:
            normalized_actions = normalize_massage_actions(actions)
            if "rou_fa" in normalized_actions:
                from massage_methods.roufa import config_from_environment, require_enabled

                require_enabled()
                # Reject invalid geometry before creating a robot connection.
                config_from_environment()
            if not self.demo.massage_frames:
                raise RuntimeError("没有已加载/已检测的轨迹，不能执行按摩动作")
            if self.demo.robot is None:
                self.demo.init_robot()
            self.robot_initialized = True
            ok = self.demo.execute_massage_actions(
                normalized_actions,
                control=control,
                start_stage=start_stage,
                start_point_index=start_point_index,
                start_action=start_action,
                start_repeat_index=start_repeat_index,
                start_step_index=start_step_index,
            )
            return self._result(
                ok,
                "execute_actions",
                actions=normalized_actions,
                report=self.demo.last_action_report,
                trajectory=self.demo.trajectory_summary(),
            )
        except Exception as exc:
            return self._error_result("execute_actions", exc, raise_on_error)

    def run_workflow(
        self,
        actions=None,
        save_trajectory=True,
        display=False,
        timeout_s=None,
        stable_frames=None,
        close_vision=True,
        raise_on_error=False,
    ):
        try:
            detect_result = self.detect_meridian(
                save=save_trajectory,
                display=display,
                timeout_s=timeout_s,
                stable_frames=stable_frames,
                raise_on_error=True,
            )
            if close_vision:
                self.close_vision()
            if not detect_result.get("ok"):
                return self._result(False, "run_workflow", detect=detect_result)

            execute_result = self.execute_actions(actions=actions, raise_on_error=True)
            return self._result(
                bool(detect_result.get("ok")) and bool(execute_result.get("ok")),
                "run_workflow",
                detect=detect_result,
                execute=execute_result,
            )
        except Exception as exc:
            return self._error_result("run_workflow", exc, raise_on_error)


def create_agent_interface(massage_target="back"):
    return FTMassageAgentInterface(massage_target=massage_target)


def run_agent_workflow(
    massage_target="back",
    actions=None,
    save_trajectory=True,
    display=False,
    timeout_s=None,
    stable_frames=None,
    raise_on_error=False,
):
    api = FTMassageAgentInterface(massage_target=massage_target)
    return api.run_workflow(
        actions=actions,
        save_trajectory=save_trajectory,
        display=display,
        timeout_s=timeout_s,
        stable_frames=stable_frames,
        raise_on_error=raise_on_error,
    )


def build_parser():
    parser = argparse.ArgumentParser(description="Agent API for ft.py meridian detection and massage actions")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common_detect_args(p):
        p.add_argument("--target", default="back", help="back, leg, leg_inner")
        p.add_argument("--display", action="store_true", help="show detection window")
        p.add_argument("--timeout-s", type=float, default=None)
        p.add_argument("--stable-frames", type=int, default=None)

    detect = sub.add_parser("detect", help="detect meridian and optionally save trajectory")
    add_common_detect_args(detect)
    detect.add_argument("--no-save", action="store_true")

    run = sub.add_parser("run", help="detect meridian, save trajectory, then execute actions")
    add_common_detect_args(run)
    run.add_argument("--actions", default="all", help="comma-separated actions, e.g. dian_jin,fen_jin,shun_jin")
    run.add_argument("--no-save", action="store_true")

    execute = sub.add_parser("execute", help="load saved trajectory and execute actions")
    execute.add_argument("--target", default="auto", help="auto, back, leg, leg_inner")
    execute.add_argument("--trajectory", required=True)
    execute.add_argument("--actions", default="all")

    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "detect":
        api = FTMassageAgentInterface(args.target)
        result = api.detect_meridian(
            save=not args.no_save,
            display=args.display,
            timeout_s=args.timeout_s,
            stable_frames=args.stable_frames,
        )
    elif args.command == "run":
        result = run_agent_workflow(
            massage_target=args.target,
            actions=args.actions,
            save_trajectory=not args.no_save,
            display=args.display,
            timeout_s=args.timeout_s,
            stable_frames=args.stable_frames,
        )
    elif args.command == "execute":
        target = infer_massage_target_from_trajectory(args.trajectory) if args.target == "auto" else args.target
        api = FTMassageAgentInterface(target)
        load_result = api.load_trajectory(args.trajectory)
        if load_result.get("ok"):
            execute_result = api.execute_actions(args.actions)
            result = {
                "ok": bool(execute_result.get("ok")),
                "operation": "execute_loaded_trajectory",
                "load": load_result,
                "execute": execute_result,
            }
        else:
            result = {
                "ok": False,
                "operation": "execute_loaded_trajectory",
                "load": load_result,
            }
    else:
        parser.error(f"unknown command: {args.command}")

    print(json.dumps(result, ensure_ascii=False, indent=2, default=json_default))
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
