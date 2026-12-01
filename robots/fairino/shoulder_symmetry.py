"""侧卧和坐姿的双肩高低预览；只读取相机，不连接机械臂。"""

import argparse
from collections import deque
import json
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import pyrealsense2 as rs
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "shared" / "vision"))
from yolo import extract_best_pose_keypoints, infer_best_pose_with_rotations  # noqa: E402


def draw_english_overlay(image, result_text, points=None, detection_ms=None):
    cv2.rectangle(image, (0, 0), (image.shape[1], 104 if detection_ms is not None else 76), (0, 0, 0), -1)
    cv2.putText(image, result_text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (255, 255, 255), 2)
    cv2.putText(image, "r: retest | q/Esc: quit", (10, 56),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 255, 180), 1)
    if detection_ms is not None:
        cv2.putText(image, f"Detection: {detection_ms:.1f} ms", (10, 85),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 255, 180), 2)
    if points is not None:
        left, right = points
        cv2.putText(image, "L", (left[0] + 8, left[1] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
        cv2.putText(image, "R", (right[0] + 8, right[1] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    return image


def symmetry_measure(kpts, min_confidence=0.6, *, seated=False):
    """比较双肩沿画面纵轴（坐姿）或床头脚方向（侧卧）的偏移。"""
    indices = (5, 6, 11, 12)  # COCO: 左肩、右肩、左髋、右髋
    if kpts is None or len(kpts) < 13:
        return None, "未检测到完整躯干"
    if any(float(kpts[i][2]) < min_confidence for i in indices):
        return None, "肩/髋关键点置信度不足"

    points_2d = np.asarray([kpts[i][:2] for i in indices], dtype=np.float64)
    if not np.isfinite(points_2d).all():
        return None, "关键点坐标无效"
    ls, right_shoulder, lh, rh = points_2d
    shoulder_mid = (ls + right_shoulder) / 2.0
    hip_mid = (lh + rh) / 2.0
    torso_vector = hip_mid - shoulder_mid
    shoulder_vector = right_shoulder - ls
    shoulder_width = float(np.linalg.norm(shoulder_vector))
    torso_length = float(np.linalg.norm(torso_vector))
    if shoulder_width < 1e-6 or torso_length < shoulder_width * 0.65:
        return None, "躯干方向不可靠"
    if seated:
        if torso_vector[1] < max(shoulder_width * 0.65, abs(torso_vector[0]) * 2.0):
            return None, "请坐直并正对水平放置的相机"
        # 像素 y 向下增加。右肩 y 较大时意味着左肩更高。
        offset = float(shoulder_vector[1])
        axis_end = np.array([shoulder_mid[0], hip_mid[1]])
    else:
        if abs(torso_vector[0]) < max(shoulder_width * 0.65, abs(torso_vector[1]) * 2.0):
            return None, "身体头脚方向未与画面水平方向对齐"
        offset = float(shoulder_vector[0] * np.sign(torso_vector[0]))
        axis_end = np.array([hip_mid[0], shoulder_mid[1]])
    ratio = offset / shoulder_width
    if abs(ratio) > 0.4:
        return None, "双肩定位异常，请调整姿势或视角"
    return {
        "ratio": ratio,
        "offset_px": offset,
        "points_2d": points_2d,
        "body_axis_2d": (shoulder_mid, axis_end),
    }, None


def stable_result(history, threshold, min_frames):
    """只有同一分类占多数且偏移波动较小时才锁定。"""
    if not history:
        return None
    newest_time = history[-1][0]
    recent = [sample for sample in history if sample[0] >= newest_time - 1.5]
    if len(recent) < min_frames or recent[-1][0] - recent[0][0] < 1.0:
        return None
    ratios = np.asarray([sample[1] for sample in recent], dtype=np.float64)
    median = float(np.median(ratios))
    mad = float(np.median(np.abs(ratios - median)))
    if mad > 0.02:
        return None
    labels = np.where(ratios > threshold, 1, np.where(ratios < -threshold, -1, 0))
    label = 1 if median > threshold else -1 if median < -threshold else 0
    if float(np.mean(labels == label)) < 0.85:
        return None
    return median


def main():
    parser = argparse.ArgumentParser(description="双肩高低实时检测（仅相机）")
    parser.add_argument("--seated", action="store_true", help="按坐姿画面的竖直方向比较双肩")
    parser.add_argument("--threshold", type=float, default=0.08,
                        help="偏移量/肩宽的判断门槛，默认 0.08（测试参数，非临床标准）")
    parser.add_argument("--min-confidence", type=float, default=0.6)
    parser.add_argument("--frames", type=int, default=20, help="锁定前至少采集的有效帧数")
    parser.add_argument("--delay", type=int, default=0, help="启动检测前等待的秒数")
    parser.add_argument("--once", action="store_true", help="锁定一次结果后显示固定画面，按 q/Esc 关闭")
    parser.add_argument("--show-time", action="store_true", help="显示每帧姿态推理与肩部判断耗时")
    parser.add_argument("--debug-save", type=Path, help="可选：保存本次锁定画面和肩髋点数据的文件名前缀")
    args = parser.parse_args()
    if not 0 < args.threshold < 0.4 or not 0 < args.min_confidence <= 1 or args.frames < 7 or args.delay < 0:
        parser.error("参数超出范围")

    posture_name = "坐姿" if args.seated else "侧卧"
    window_name = "Seated shoulder height" if args.seated else "Side-lying shoulder symmetry"
    offset_name = "双肩垂直高度差" if args.seated else "沿头脚方向偏移"
    record_timing = args.seated or args.show_time
    timing_log_path = None
    if record_timing:
        filename = "shoulder_seated.txt" if args.seated else "shoulder.txt"
        timing_dir = Path(os.environ.get("MASSAGE_TIMING_LOG_DIR", str(ROOT / "recognition_timing")))
        timing_log_path = timing_dir / filename
    if args.delay:
        posture_instruction = "坐好并正对相机" if args.seated else "躺好"
        print(f"{args.delay} 秒后开始检测，请在这段时间{posture_instruction}并保持姿势。", flush=True)
        time.sleep(args.delay)
    model_path = ROOT / "shared" / "vision" / "yolo11l-pose.pt"
    if not model_path.is_file():
        parser.error(f"找不到姿态模型：{model_path}")
    model = YOLO(str(model_path))
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    started = False
    history = deque()
    locked_image = None
    locked_message = None
    last_state = None
    last_print = 0.0
    last_timing_print = 0.0
    try:
        pipeline.start(config)
        started = True
        started_at = time.monotonic()
        print(f"{posture_name}双肩对称性检测已启动；稳定后自动锁定结果，按 r 重测，按 q 或 Esc 退出。", flush=True)
        if args.seated:
            print("请将相机放平，从正面拍摄。坐直并让双肩、双髋进入画面。", flush=True)
            print(f"每次锁定会将结果和检测耗时追加到 {timing_log_path}", flush=True)
        while True:
            if args.once and locked_image is None and time.monotonic() - started_at > 45.0:
                print("本次未能在 45 秒内获得稳定结果。", flush=True)
                return 1
            if locked_image is not None:
                image = locked_image
            else:
                frames = pipeline.wait_for_frames()
                color_frame = frames.get_color_frame()
                if not color_frame:
                    continue
                image = np.asanyarray(color_frame.get_data()).copy()
                raw_image = image.copy() if args.debug_save else None
                detection_started = time.perf_counter() if record_timing else 0.0
                if args.seated:
                    keypoints, _ = extract_best_pose_keypoints(model(image, verbose=False, conf=0.5)[0])
                    pose = {"kpts": keypoints, "rotation": "none"}
                else:
                    pose = infer_best_pose_with_rotations(model, image, conf=0.5)
                measure, reason = symmetry_measure(pose["kpts"], args.min_confidence, seated=args.seated)
                now = time.monotonic()
                while history and now - history[0][0] > 4.0:
                    history.popleft()
                if measure is None:
                    message = f"等待有效姿态：{reason}"
                    state = "等待有效姿态"
                    overlay = (
                        "Sit upright | face camera | show shoulders and hips" if args.seated
                        else "Waiting for clear shoulder / hip keypoints"
                    )
                    shoulder_marks = None
                else:
                    history.append((now, measure["ratio"], pose["kpts"][[5, 6, 11, 12], :].tolist()))
                    pts = measure["points_2d"]
                    left = tuple(np.rint(pts[0]).astype(int))
                    right = tuple(np.rint(pts[1]).astype(int))
                    cv2.line(image, left, right, (0, 255, 255), 2)
                    cv2.circle(image, left, 6, (255, 0, 0), -1)
                    cv2.circle(image, right, 6, (0, 0, 255), -1)
                    shoulder_mid, hip_mid = measure["body_axis_2d"]
                    cv2.line(image, tuple(np.rint(shoulder_mid).astype(int)),
                             tuple(np.rint(hip_mid).astype(int)), (255, 255, 0), 2)
                    shoulder_marks = (left, right)
                    result = stable_result(history, args.threshold, args.frames)
                    if result is None:
                        valid_count = min(
                            sum(sample[0] >= now - 1.5 for sample in history),
                            args.frames,
                        )
                        message = f"采样中：{valid_count}/{args.frames} 有效帧；请保持姿势"
                        state = "采样中"
                        overlay = f"Sampling {valid_count}/{args.frames} | hold still"
                    else:
                        ratio = result
                        if ratio > args.threshold:
                            label = "左肩偏高"
                            english = "Left shoulder higher"
                        elif ratio < -args.threshold:
                            label = "右肩偏高"
                            english = "Right shoulder higher"
                        else:
                            label = "基本对称"
                            english = "Shoulders symmetric"
                        value = f"肩宽的 {abs(ratio) * 100:.1f}%"
                        value_en = f"{abs(ratio) * 100:.1f}% shoulder width"
                        locked_message = f"结果已锁定：{label}；{offset_name}：{value}；仅代表当前{posture_name}姿态"
                        message = locked_message
                        state = "结果已锁定"
                        overlay = f"LOCKED: {english} | {value_en}"

                detection_ms = (time.perf_counter() - detection_started) * 1000.0 if record_timing else None
                image = draw_english_overlay(image, overlay, shoulder_marks, detection_ms if args.show_time else None)
                seated_lock = args.seated and locked_message is not None
                if args.show_time and (now - last_timing_print >= 1.0 or seated_lock):
                    print(f"{state} | 检测耗时: {detection_ms:.1f} ms", flush=True)
                    last_timing_print = now
                if state != last_state or now - last_print >= 5.0:
                    print(message, flush=True)
                    last_state, last_print = state, now
                if locked_message is not None:
                    if timing_log_path is not None:
                        timing_log_path.parent.mkdir(parents=True, exist_ok=True)
                        with timing_log_path.open("a", encoding="utf-8") as log_file:
                            log_file.write(
                                f"{time.strftime('%Y-%m-%d %H:%M:%S')} "
                                f"识别结果={label} 偏移={value} 检测耗时={detection_ms:.1f} ms\n"
                            )
                    locked_image = image.copy()
                    if args.debug_save:
                        prefix = args.debug_save
                        prefix.parent.mkdir(parents=True, exist_ok=True)
                        cv2.imwrite(str(prefix) + "_raw.png", raw_image)
                        cv2.imwrite(str(prefix) + "_marked.png", locked_image)
                        (Path(str(prefix) + "_points.json")).write_text(
                            json.dumps({
                                "result": locked_message,
                                "rotation": pose["rotation"],
                                "threshold_ratio": args.threshold,
                                "keypoint_order": ["left_shoulder", "right_shoulder", "left_hip", "right_hip"],
                                "samples": [
                                    {"ratio": sample[1], "keypoints": sample[2]}
                                    for sample in history
                                ],
                            }, ensure_ascii=False, indent=2),
                            encoding="utf-8",
                        )
                        print(f"诊断数据已保存：{prefix}_raw.png、{prefix}_marked.png、{prefix}_points.json", flush=True)
            cv2.imshow(window_name, image)
            key = cv2.waitKey(30 if locked_image is not None else 1) & 0xFF
            if key in (ord("q"), 27):
                break
            # waitKey processes the window manager's close event.  Stop before
            # the next imshow, which would otherwise recreate the closed window.
            if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord("r"):
                history.clear()
                locked_image = None
                locked_message = None
                last_state = None
                print("已重新开始采样。", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        if started:
            pipeline.stop()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
