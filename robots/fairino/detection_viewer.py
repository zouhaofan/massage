#!/usr/bin/env python3
"""Continuous, vision-only OpenCV viewer for massage target detection."""

import argparse
import math
import os
import sys
import time
from datetime import datetime
from functools import partial
from pathlib import Path

import cv2
import numpy as np
import torch

import ft
from back_label_check import BackLabelDetector, CumulativeErrorAverage, match_label_strips, measure_label_error_cm
from back_label_panel import BackLabelPanel, LABEL_BGR, LINE_BGR, LINE_NAMES, POINT_BGR
from depth_exposure import DepthExposure, meter_back
from lasttime import LinearMeridianDetector, MeridianLineStabilizer, PointSmoother


TARGET_ALIASES = {
    "back": "back",
    "spine": "back",
    "thigh": "leg",
    "outer": "leg",
    "thigh-outer": "leg",
    "outer-thigh": "leg",
    "leg": "leg",
    "leg-outer": "leg",
    "thigh-inner": "leg_inner",
    "inner": "leg_inner",
    "inner-thigh": "leg_inner",
    "leg-inner": "leg_inner",
    "inner-leg": "leg_inner",
}

TARGET_DISPLAY_NAMES = {
    "back": "back",
    "leg": "thigh",
    "leg_inner": "thigh-inner",
}

BLADDER_ERROR_DIR = Path(__file__).resolve().parents[2] / "bladder_check_output"
BACK_SAMPLE_COLOR_CHANGE_FRAMES = 3
BACK_SAMPLE_COLOR_MAX_STEP_PX = 12.0
BACK_SAMPLE_MEASURED = (0, 255, 0)
BACK_SAMPLE_NEARBY = (0, 215, 255)
BACK_SAMPLE_MISSING = (0, 0, 255)


def normalize_view_target(value):
    text = str(value or "").strip().lower().replace("_", "-")
    target = TARGET_ALIASES.get(text)
    if target is None:
        choices = "back, thigh, thigh-inner"
        raise argparse.ArgumentTypeError(f"unknown target {value!r}; choose one of: {choices}")
    return target


def build_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Continuously show the live OpenCV detection overlay. "
            "This viewer never saves a trajectory or connects to the robot."
        )
    )
    parser.add_argument(
        "target",
        type=normalize_view_target,
        help="back | thigh | thigh-inner (leg/inner-thigh aliases are also accepted)",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="exit after N frames; intended for diagnostics",
    )
    parser.add_argument(
        "--show-bladder-error",
        action="store_true",
        help="automatically measure four back lines against their reference strips, in cm",
    )
    return parser


def _open_window(window_name):
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.moveWindow(
        window_name,
        int(os.environ.get("FT_DETECTION_WINDOW_X", "60")),
        int(os.environ.get("FT_DETECTION_WINDOW_Y", "80")),
    )


def _show_frame(window_name, frame):
    cv2.imshow(window_name, frame)
    key = cv2.waitKey(1) & 0xFF
    if key in (ord("q"), 27):
        return False
    try:
        return cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) >= 1.0
    except cv2.error:
        return True


def _frame_limit_reached(frame_count, max_frames):
    return max_frames is not None and frame_count >= max(1, int(max_frames))


def _create_vision_only_demo(target):
    previous_inner_seed = ft.THIGH_INNER_POSTURE_SEED_ENABLE
    previous_back_seed = ft.BACK_POSTURE_SEED_ENABLE
    try:
        ft.THIGH_INNER_POSTURE_SEED_ENABLE = False
        ft.BACK_POSTURE_SEED_ENABLE = False
        return ft.LastTimeRos2Demo(massage_target=target)
    finally:
        ft.THIGH_INNER_POSTURE_SEED_ENABLE = previous_inner_seed
        ft.BACK_POSTURE_SEED_ENABLE = previous_back_seed


def _init_back_vision_only(demo):
    print("初始化背部纯视觉检测...")
    demo.detector = LinearMeridianDetector(45.0)
    demo.smoother = PointSmoother(alpha=0.25, max_step_px=12.0)
    demo.stabilizer = MeridianLineStabilizer()
    print("背部纯视觉检测初始化完成")


def _init_thigh_vision_only(demo):
    print("初始化腿部纯视觉检测...")
    device = "cuda:0" if ft.THIGH_DEVICE == "auto" and torch.cuda.is_available() else (
        "cpu" if ft.THIGH_DEVICE == "auto" else ft.THIGH_DEVICE
    )
    rotations = ft._thigh_rotations_for_massage_target(demo.massage_target)
    print(f"RTMPose device={device}, rotations={','.join(rotations)}")
    demo.thigh_rotations = rotations
    demo.thigh_pose_detector = ft.RTMPoseHipKneeDetector(
        pose2d=ft.DEFAULT_RTMPOSE_CONFIG,
        pose2d_weights=None,
        device=device,
        side="nearest",
        kpt_thr=ft.THIGH_KPT_THR,
        rotations=rotations,
    )
    print("腿部纯视觉检测初始化完成")


def _current_back_lines(analysis):
    if analysis.get("back_lines_canonical") and analysis["visual_status"] in ("warming", "stable"):
        return (*analysis["meridian_lines"], *analysis["outer_meridian_lines"])
    return ()


def _back_sample_colors(analysis, depth_frame):
    colors = []
    for (u, v), depth in zip(analysis["back_sample_pixels"], analysis["back_sample_depths"]):
        if depth is not None:
            colors.append(BACK_SAMPLE_MEASURED)
            continue
        patch = ft._depth_patch_stats_from_realsense(depth_frame, u, v, radius_px=2)
        has_nearby = (
            patch is not None
            and patch["valid_count"] >= 8
            and patch["max_m"] - patch["min_m"] <= 0.02
        )
        colors.append(BACK_SAMPLE_NEARBY if has_nearby else BACK_SAMPLE_MISSING)
    return colors


def _debounce_back_samples(pixels, colors, previous):
    if len(previous) != len(pixels):
        previous = [(None, None, None, 0)] * len(pixels)

    samples = []
    for pixel, color, (last_pixel, displayed, pending, pending_frames) in zip(pixels, colors, previous):
        if last_pixel is None or math.dist(last_pixel, pixel) > BACK_SAMPLE_COLOR_MAX_STEP_PX:
            displayed = color
            pending_frames = 0
        elif color == displayed:
            pending_frames = 0
        else:
            pending_frames = pending_frames + 1 if color == pending else 1
            if pending_frames >= BACK_SAMPLE_COLOR_CHANGE_FRAMES:
                displayed = color
                pending_frames = 0
        samples.append((pixel, displayed, color, pending_frames))
    return samples


def _write_bladder_error_row(log, elapsed_seconds, means):
    values = ("N/A" if mean is None else f"{mean:.2f}" for mean in means)
    log.write("\t".join((str(elapsed_seconds), *values)) + "\n")
    log.flush()


def _draw_label_frame(image, lines, detector, depth_frame, strips, panel, averages, frame_time):
    matched = match_label_strips(lines, strips)
    errors = tuple(
        measure_label_error_cm(detector, depth_frame, label, line)
        for line, label in zip(lines, matched)
    )
    cumulative_means = averages.update(frame_time, errors)
    view = image.copy()
    for (start, end), color in zip(lines, LINE_BGR):
        cv2.line(view, ft._pixel_pt(start), ft._pixel_pt(end), color, 2, cv2.LINE_AA)
    for label in matched:
        if label is not None:
            pixels = np.rint(label).astype(np.int32)
            cv2.polylines(view, [pixels], False, LABEL_BGR, 2, cv2.LINE_AA)
    if lines:
        upper_line = min(lines, key=lambda line: (line[0][1] + line[1][1]) / 2)
        for point in ft._sample_pixel_line(*upper_line, ft.SAMPLE_POINTS):
            cv2.circle(view, ft._pixel_pt(point), 4, POINT_BGR, -1, cv2.LINE_AA)

    matched_count = sum(label is not None for label in matched)
    return panel.draw(view, errors, cumulative_means, matched_count, bool(lines))


def run_back_viewer(demo, max_frames=None, error_log=None):
    _init_back_vision_only(demo)
    exposure = DepthExposure.from_profile(demo.detector.profile) if error_log is None else None
    try:
        _run_back_preview(demo, max_frames, error_log, exposure)
    finally:
        if exposure is not None:
            exposure.restore()


def _run_back_preview(demo, max_frames, error_log, exposure):
    show_bladder_error = error_log is not None
    window_name = "Bladder Meridian - Label Check" if show_bladder_error else "Massage Detection - Back"
    _open_window(window_name)
    label_detector = BackLabelDetector() if show_bladder_error else None
    panel = BackLabelPanel() if show_bladder_error else None
    averages = (
        CumulativeErrorAverage(len(LINE_BGR), on_publish=partial(_write_bladder_error_row, error_log))
        if show_bladder_error else None
    )
    stable_count = 0
    frame_count = 0
    displayed_samples = []

    while True:
        frames = demo.detector.pipeline.wait_for_frames()
        if demo.detector.align is not None:
            frames = demo.detector.align.process(frames)
        frame_time = time.monotonic()
        depth_frame = frames.get_depth_frame()
        color_frame = frames.get_color_frame()
        if not color_frame or (not depth_frame and not show_bladder_error):
            stable_count = 0
            if show_bladder_error:
                averages.update(frame_time, ())
            continue
        if not depth_frame:
            depth_frame = None

        image = np.asanyarray(color_frame.get_data())
        demo.frame_idx += 1
        analysis = demo._analyze_visual_frame(image)
        if show_bladder_error:
            lines = _current_back_lines(analysis)
            strips = label_detector.update(image, lines)
            view = _draw_label_frame(
                image, lines, demo.detector, depth_frame, strips, panel, averages, frame_time,
            )
            if frame_count == 0:
                cv2.resizeWindow(window_name, view.shape[1], view.shape[0])
        else:
            visual_status = analysis["visual_status"]
            analysis = demo._attach_back_depth_samples(analysis, depth_frame, require_depth=True)
            meter_back(exposure, visual_status, analysis, frame_time)
            ready = bool(analysis.get("visual_motion_ready", False))
            stable_count = stable_count + 1 if ready else 0
            status = "READY" if ready else str(analysis.get("visual_status", "search")).upper()
            displayed_samples = _debounce_back_samples(
                analysis["back_sample_pixels"], _back_sample_colors(analysis, depth_frame), displayed_samples,
            )
            view = demo._draw_detection_overlay(
                image, analysis,
                displayed_sample_colors=[color for _, color, _, _ in displayed_samples],
            )
            demo._draw_command_banner(
                view,
                [
                    f"VIEW ONLY | back | status={status} | stable={stable_count}",
                    "Green: measured | Yellow: nearby depth | Red: missing",
                    "q / Esc quit | no save | robot disabled",
                ],
            )
        frame_count += 1
        if not _show_frame(window_name, view) or _frame_limit_reached(frame_count, max_frames):
            break


def run_thigh_viewer(demo, max_frames=None):
    target = demo.massage_target
    target_name = TARGET_DISPLAY_NAMES[target]
    window_name = f"Massage Detection - {target_name}"
    side = ft._thigh_side_for_massage_target(target)
    offset_mm = ft._thigh_offset_for_massage_target(target)
    line_shift_mm = ft._thigh_line_shift_for_massage_target(target)
    stable_count = 0
    frame_count = 0

    _init_thigh_vision_only(demo)
    reader = ft.ThighRealSenseReader(
        ft.THIGH_WIDTH,
        ft.THIGH_HEIGHT,
        ft.THIGH_FPS,
        align_depth=ft.THIGH_ALIGN_DEPTH,
        adaptive_exposure=True,
    )
    _open_window(window_name)
    reader_started = False

    try:
        reader.start()
        reader_started = True
        while True:
            color, depth, _ = reader.get_frame()
            view = color.copy()
            selection = ft.detect_thigh_pose(
                demo.thigh_pose_detector,
                color,
                depth,
                reader.depth_scale,
                side,
                ft.THIGH_KPT_THR,
                demo.thigh_rotations,
            )
            valid_ratio = 0.0
            skipped_points = 0

            if selection.valid and selection.keypoints is not None and selection.scores is not None:
                outward_3d, outward_2d, direction_source = ft.estimate_thigh_outward_direction(
                    selection,
                    depth,
                    reader,
                    ft.THIGH_FLIP_DIRECTION,
                    direction_mode=ft.THIGH_DIRECTION,
                )
                line_pixels, depths, surface_points = ft.build_thigh_offset_line(
                    selection,
                    depth,
                    reader,
                    outward_3d,
                    outward_2d,
                    offset_mm,
                    max(2, ft.THIGH_SAMPLE_POINTS),
                    line_shift_mm=line_shift_mm,
                )
                line_pixels, depths, _surface_points, skipped_points = demo._crop_thigh_target_samples(
                    line_pixels,
                    depths,
                    surface_points,
                )
                reader.meter_thigh(selection, line_pixels, depths)
                valid_ratio = sum(depth_m is not None for depth_m in depths) / max(len(depths), 1)
                stable_count = stable_count + 1 if valid_ratio >= ft.THIGH_MIN_DEPTH_RATIO else 0

                ft.draw_thigh_polyline(view, line_pixels, (255, 0, 255), 4)
                for point, depth_m in zip(line_pixels, depths):
                    if not (0 <= point[0] < view.shape[1] and 0 <= point[1] < view.shape[0]):
                        continue
                    dot_color = (0, 255, 0) if depth_m is not None else (0, 0, 255)
                    cv2.circle(
                        view,
                        tuple(np.round(point).astype(int)),
                        3,
                        dot_color,
                        -1,
                        cv2.LINE_AA,
                    )

                ft.draw_thigh_text_box(
                    view,
                    [
                        f"VIEW ONLY | {target_name} | side={selection.side} pose_rot={selection.rotation}",
                        f"offset={offset_mm:.1f}mm shift={line_shift_mm:.1f}mm dir={ft.THIGH_DIRECTION}",
                        f"depth valid={valid_ratio * 100:.0f}% stable={stable_count} skip={skipped_points} source={direction_source}",
                    ],
                )
            else:
                reader.meter_thigh(selection)
                stable_count = 0
                ft.draw_thigh_text_box(
                    view,
                    [
                        f"VIEW ONLY | {target_name} | searching",
                        selection.reason,
                    ],
                )

            demo._draw_command_banner(
                view,
                ["q / Esc quit | no save | robot disabled"],
            )
            frame_count += 1
            if not _show_frame(window_name, view) or _frame_limit_reached(frame_count, max_frames):
                break
    finally:
        if reader_started:
            try:
                reader.stop()
            except Exception as exc:
                print(f"[Viewer] RealSense close warning: {exc}", file=sys.stderr)
        else:
            reader.pipeline = None


def run(args):
    demo = _create_vision_only_demo(args.target)
    try:
        print(f"[Viewer] target={TARGET_DISPLAY_NAMES[args.target]}")
        print("[Viewer] 纯视觉模式：不会保存轨迹，不会连接或移动机械臂。")
        print("[Viewer] 按 q 或 Esc 退出。")
        if args.target == "back":
            if args.show_bladder_error:
                BLADDER_ERROR_DIR.mkdir(parents=True, exist_ok=True)
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                log_path = BLADDER_ERROR_DIR / f"bladder_error_{timestamp}.txt"
                with log_path.open("x", encoding="utf-8", newline="\n") as log:
                    print("测量时间(s)", *(f"{chinese}(cm)" for chinese, _ in LINE_NAMES),
                          sep="\t", file=log, flush=True)
                    print(f"[Viewer] 累计均值每 5 秒保存到: {log_path}")
                    run_back_viewer(demo, max_frames=args.max_frames, error_log=log)
            else:
                run_back_viewer(demo, max_frames=args.max_frames)
        else:
            run_thigh_viewer(demo, max_frames=args.max_frames)
        return 0
    finally:
        pipeline = getattr(getattr(demo, "detector", None), "pipeline", None)
        if pipeline is not None:
            try:
                pipeline.stop()
            except Exception:
                pass
        cv2.destroyAllWindows()


def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.show_bladder_error and args.target != "back":
        parser.error("--show-bladder-error requires the back target")
    try:
        return run(args)
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        print(f"检测画面启动失败: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
