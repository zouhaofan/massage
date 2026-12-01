#!/usr/bin/env python3
"""Run an exact-size random DMD-BAK evaluation for the desktop UI."""
import argparse
from collections import Counter
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from eval_dmd_bak_sample import (
    ROOT, distance_to_segment, paired_items, points, render,
)


def emit(event, **fields):
    print(json.dumps({"event": event, **fields}, ensure_ascii=False), flush=True)


def image_size_as_opencv(path):
    with Image.open(path) as image:
        width, height = image.size
        if image.getexif().get(274, 1) in (5, 6, 7, 8):
            width, height = height, width
        return width, height


def validate(image_path, data):
    targets = points(data)
    if not targets:
        return "missing_target_points"
    boxes = [shape for shape in data.get("shapes", [])
             if shape.get("label") == "back" and shape.get("shape_type") == "rectangle"]
    widths = [abs(shape["points"][1][0] - shape["points"][0][0]) for shape in boxes]
    if not widths or not np.isfinite(max(widths)) or max(widths) <= 0:
        return "missing_valid_back_box"
    try:
        width, height = image_size_as_opencv(image_path)
    except Exception:
        return "unreadable_image"
    if any(not np.all(np.isfinite(point)) or not (0 <= point[0] < width and 0 <= point[1] < height)
           for _, point in targets):
        return "target_point_out_of_bounds"
    if not any(all(np.isfinite(value) and 0 <= value < limit
                   for point in box["points"] for value, limit in zip(point, (width, height)))
               for box in boxes):
        return "back_box_out_of_bounds"
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--preview-count", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--back-width-cm", type=float, default=36.0)
    args = parser.parse_args()
    if args.count < 0 or not 0 <= args.preview_count <= args.count or args.back_width_cm <= 0:
        parser.error("count must be nonnegative, preview count must be between zero and count, and back width must be positive")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    population = paired_items(ROOT / "DMD-BAK")
    excluded = Counter()
    eligible = []
    for item in population:
        reason = validate(item[0], item[2])
        if reason:
            excluded[reason] += 1
        else:
            eligible.append(item)
    emit("ready", eligible=len(eligible), paired=len(population))
    if args.count > len(eligible):
        raise ValueError(f"测试图片数最多为 {len(eligible)} 张有效图片")

    rng = random.Random(args.seed)
    sample = rng.sample(eligible, args.count)
    preview_indices = set(rng.sample(range(args.count), args.preview_count))
    if args.preview_count:
        (args.output / "previews").mkdir()

    model = None
    demo = None
    if sample:
        import torch
        from ultralytics import YOLO
        from demo import MeridianLineStabilizer, PointSmoother
        import ft

        model = YOLO(str(ROOT / "shared/vision/yolo11l-pose.pt"))
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device)
        emit("device", name=device)
        demo = ft.LastTimeRos2Demo.__new__(ft.LastTimeRos2Demo)
        demo.massage_target = "back"
        demo.detector = type("Detector", (), {"model": model, "user_finger_width_mm": 45.0})()

    rows = []
    previews = []
    for index, (image_path, annotation_path, data) in enumerate(sample):
        image = cv2.imread(str(image_path))
        if image is None:
            raise RuntimeError(f"筛选后图片无法读取：{image_path}")
        height, width_px = image.shape[:2]
        if any(not (0 <= point[0] < width_px and 0 <= point[1] < height) for _, point in points(data)):
            raise RuntimeError(f"图片方向与标注不匹配：{image_path}")
        demo.smoother = PointSmoother()
        demo.stabilizer = MeridianLineStabilizer(ready_frames=1)
        analysis = demo._analyze_visual_frame(image)
        lines = analysis.get("meridian_lines")
        outer_lines = analysis.get("outer_meridian_lines")
        gt = points(data)
        boxes = [shape for shape in data["shapes"]
                 if shape.get("label") == "back" and shape.get("shape_type") == "rectangle"]
        back_width_px = max(abs(shape["points"][1][0] - shape["points"][0][0]) for shape in boxes)
        distances = [min(distance_to_segment(point, line) for line in lines) for _, point in gt] if lines else []
        rows.append({"image": str(image_path), "annotation": str(annotation_path),
                     "detected": bool(lines), "gt_points": len(gt),
                     "back_width_px": back_width_px, "distances_px": distances})
        if index in preview_indices:
            panel = cv2.hconcat([
                render(image, data, lines, outer_lines, "原图"),
                render(image, data, lines, outer_lines, "标注"),
                render(image, data, lines, outer_lines, "预测"),
            ])
            preview_path = args.output / "previews" / f"preview_{len(previews) + 1:04d}.jpg"
            if not cv2.imwrite(str(preview_path), panel):
                raise RuntimeError(f"无法保存展示图片：{preview_path}")
            previews.append({"sample_index": index, "image": str(image_path),
                             "preview": str(preview_path)})
        emit("progress", done=index + 1, total=args.count)

    previews.sort(key=lambda item: item["sample_index"])
    for index, item in enumerate(previews, 1):
        item["display_index"] = index
    total_points = sum(row["gt_points"] for row in rows)
    measured_points = sum(len(row["distances_px"]) for row in rows)
    accuracy = {}
    hits = {}
    for threshold in (0.05, 0.10, 0.15):
        key = f"{round(100 * threshold)}pct_width"
        hits[key] = sum(sum(distance <= threshold * row["back_width_px"]
                            for distance in row["distances_px"]) for row in rows)
        accuracy[key] = hits[key] / total_points if total_points else None
    errors = np.asarray([distance / row["back_width_px"] * args.back_width_cm
                         for row in rows for distance in row["distances_px"]], dtype=float)
    error_cm = ({"mean": float(np.mean(errors)), "median": float(np.median(errors)),
                 "p90": float(np.percentile(errors, 90)), "p95": float(np.percentile(errors, 95)),
                 "max": float(np.max(errors))} if len(errors) else None)
    within_3cm = int(np.sum(errors <= 3.0))
    summary = {
        "seed": args.seed, "sample": args.count, "preview_count": args.preview_count,
        "annotations_total": sum(1 for _ in (ROOT / "DMD-BAK").rglob("*.json")),
        "paired": len(population), "eligible": len(eligible), "excluded_counts": dict(excluded),
        "detected": sum(row["detected"] for row in rows), "point_count": total_points,
        "measured_points": measured_points, "point_hits": hits, "point_accuracy": accuracy,
        "back_width_cm_assumed": args.back_width_cm,
        "static_error_cm_detected_only": error_cm,
        "within_3cm_all_points": within_3cm / total_points if total_points else None,
        "within_3cm_hits": within_3cm, "seconds": time.monotonic() - started,
        "dynamic_error_cm": None,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.output / "results.json").write_text(json.dumps({"rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.output / "previews.json").write_text(json.dumps(previews, ensure_ascii=False, indent=2), encoding="utf-8")
    emit("done", output=str(args.output))


if __name__ == "__main__":
    main()
