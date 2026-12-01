#!/usr/bin/env python3
"""Reproducible still-image check of the active back-meridian visual pipeline."""
import argparse
from collections import Counter
import json
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "robots/fairino"), str(ROOT / "shared/vision")]
import ft  # noqa: E402
from demo import MeridianLineStabilizer, PointSmoother  # noqa: E402
from ultralytics import YOLO  # noqa: E402

INNER = {"dazhu", "fengmen", "feishu", "jueyinshu", "xinshu", "geshu", "ganshu", "danshu", "pishu", "weishu", "sanjiaoshu", "shenshu", "dachangshu"}


def paired_items(root):
    out = []
    for annotation in sorted(root.rglob("*.json")):
        try:
            data = json.loads(annotation.read_text(encoding="utf-8"))
        except (ValueError, UnicodeDecodeError):
            continue
        raw = data.get("imagePath", "")
        candidates = [annotation.parent / Path(raw).name, annotation.with_suffix(".jpg"), annotation.parent.parent / Path(raw).name]
        if annotation.parent.name == "labelme_jsons":
            candidates.append(annotation.parent.parent / "images" / Path(raw).name)
        image = next((p for p in candidates if p.is_file()), None)
        if image is not None:
            out.append((image, annotation, data))
    return out


def points(data):
    return [(s["label"], np.asarray(s["points"][0], dtype=float)) for s in data.get("shapes", [])
            if s.get("shape_type") == "point" and s.get("label") in INNER and len(s.get("points", [])) == 1]


def distance_to_segment(point, line):
    a, b = (np.asarray(x, dtype=float) for x in line)
    t = np.clip(np.dot(point-a, b-a) / max(np.dot(b-a, b-a), 1e-9), 0, 1)
    return float(np.linalg.norm(point - (a + t*(b-a))))


def render(image, data, lines, outer_lines, title):
    canvas = image.copy()
    if title == "标注":
        for name, p in points(data):
            cv2.circle(canvas, tuple(np.rint(p).astype(int)), 8, (0, 0, 255), -1)
    elif title == "预测" and lines:
        for line in lines:
            a, b = (tuple(np.rint(p).astype(int)) for p in line)
            cv2.line(canvas, a, b, (0, 255, 0), 7)
            for t in np.linspace(0, 1, 10):
                p = np.rint(np.asarray(line[0]) * (1-t) + np.asarray(line[1]) * t).astype(int)
                cv2.circle(canvas, tuple(p), 9, (255, 0, 0), -1)
        if outer_lines:
            for line in outer_lines:
                a, b = (tuple(np.rint(p).astype(int)) for p in line)
                cv2.line(canvas, a, b, (0, 180, 255), 6)
            # The robot samples ten points on the first outer meridian.
            line = outer_lines[0]
            for t in np.linspace(0, 1, 10):
                p = np.rint(np.asarray(line[0]) * (1-t) + np.asarray(line[1]) * t).astype(int)
                cv2.circle(canvas, tuple(p), 11, (255, 0, 0), -1)
    h, w = canvas.shape[:2]
    scale = min(360 / w, 480 / h)
    small = cv2.resize(canvas, (round(w*scale), round(h*scale)))
    tile = np.full((510, 380, 3), 255, np.uint8)
    tile[25:25+small.shape[0], :small.shape[1]] = small
    cv2.putText(tile, {"原图":"Original", "标注":"Ground truth", "预测":"Prediction"}[title], (10, 20), cv2.FONT_HERSHEY_SIMPLEX, .65, (0,0,0), 2)
    return tile


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=20261114)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--all", action="store_true", help="Evaluate every paired image and annotation")
    parser.add_argument("--back-width-cm", type=float, default=36.0)
    parser.add_argument("--preview-count", type=int, default=10)
    parser.add_argument("--root", type=Path, default=ROOT / "DMD-BAK")
    parser.add_argument("--output", type=Path, default=ROOT / "analysis/dmd_bak_sample")
    args = parser.parse_args()
    if args.back_width_cm <= 0 or args.preview_count < 0:
        parser.error("back width must be positive and preview count nonnegative")
    args.output.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    population = paired_items(args.root)
    sample = population if args.all else rng.sample(population, args.count)
    display_indices = set(rng.sample(range(len(sample)), min(args.preview_count, len(sample))))
    model = YOLO(str(ROOT / "shared/vision/yolo11l-pose.pt"))
    model.to("cuda" if __import__("torch").cuda.is_available() else "cpu")
    demo = ft.LastTimeRos2Demo.__new__(ft.LastTimeRos2Demo)
    demo.massage_target = "back"
    demo.detector = type("Detector", (), {"model": model, "user_finger_width_mm": 45.0})()
    rows, panels = [], []
    started = time.monotonic()
    for i, (image_path, annotation_path, data) in enumerate(sample):
        image = cv2.imread(str(image_path))
        gt = points(data)
        rects = [s for s in data.get("shapes", []) if s.get("label") == "back" and s.get("shape_type") == "rectangle"]
        width = max((abs(s["points"][1][0] - s["points"][0][0]) for s in rects), default=0)
        excluded_reason = None
        if image is None or not all(dim > 0 for dim in image.shape[:2]):
            excluded_reason = "unreadable_image"
        elif not gt:
            excluded_reason = "missing_target_points"
        elif not np.isfinite(width) or width <= 0:
            excluded_reason = "missing_valid_back_box"
        else:
            height, image_width = image.shape[:2]
            if any(not np.all(np.isfinite(p)) or not (0 <= p[0] < image_width and 0 <= p[1] < height) for _, p in gt):
                excluded_reason = "target_point_out_of_bounds"
            elif not any(all(np.isfinite(v) and 0 <= v < limit for point in s["points"] for v, limit in zip(point, (image_width, height))) for s in rects):
                excluded_reason = "back_box_out_of_bounds"
        lines, outer_lines = None, None
        if excluded_reason is None:
            demo.smoother = PointSmoother()
            demo.stabilizer = MeridianLineStabilizer(ready_frames=1)
            analysis = demo._analyze_visual_frame(image)
            lines = analysis.get("meridian_lines")
            outer_lines = analysis.get("outer_meridian_lines")
        distances = [min(distance_to_segment(p, line) for line in lines) for _, p in gt] if lines else []
        rows.append({"image": str(image_path), "annotation": str(annotation_path), "excluded_reason": excluded_reason, "detected": bool(lines), "gt_points": len(gt), "back_width_px": width, "distances_px": distances, "accurate_5pct": bool(lines and gt and width and all(d <= .05*width for d in distances)), "accurate_10pct": bool(lines and gt and width and all(d <= .10*width for d in distances))})
        if i in display_indices and excluded_reason is None:
            panels.append((i, cv2.hconcat([render(image,data,lines,outer_lines,"原图"), render(image,data,lines,outer_lines,"标注"), render(image,data,lines,outer_lines,"预测")])))
        if (i+1) % (100 if args.all else 10) == 0:
            print(f"{i+1}/{len(sample)} elapsed={time.monotonic()-started:.1f}s", flush=True)
    (args.output / "results.json").write_text(json.dumps({"seed": args.seed, "population": len(population), "rows": rows}, ensure_ascii=False, indent=2))
    if panels:
        cv2.imwrite(str(args.output / "comparison_10.jpg"), cv2.vconcat([p for _, p in panels]))
    valid = [r for r in rows if r["excluded_reason"] is None]
    total_points = sum(r["gt_points"] for r in valid)
    point_accuracy = {str(round(100*t)) + "pct_width": sum(sum(d <= t*r["back_width_px"] for d in r["distances_px"]) for r in valid)/total_points if total_points else None for t in (.05, .10, .15)}
    measured = [d / r["back_width_px"] * args.back_width_cm for r in valid for d in r["distances_px"]]
    cm = np.asarray(measured, dtype=float)
    error_cm = ({"mean":float(np.mean(cm)), "median":float(np.median(cm)), "p90":float(np.percentile(cm, 90)), "p95":float(np.percentile(cm, 95)), "max":float(np.max(cm))} if len(cm) else None)
    summary = {"sample":len(rows), "population":len(population), "annotations_total":sum(1 for _ in args.root.rglob("*.json")), "valid":len(valid), "excluded_counts":dict(Counter(r["excluded_reason"] for r in rows if r["excluded_reason"])), "detected":sum(r["detected"] for r in valid), "point_count":total_points, "measured_points":len(measured), "point_accuracy":point_accuracy, "back_width_cm_assumed":args.back_width_cm, "static_error_cm_detected_only":error_cm, "within_3cm_all_points":sum(x <= 3.0 for x in measured)/total_points if total_points else None, "accuracy_5pct_all_points":sum(r["accurate_5pct"] for r in valid)/len(valid) if valid else None, "accuracy_10pct_all_points":sum(r["accurate_10pct"] for r in valid)/len(valid) if valid else None, "seconds":time.monotonic()-started, "comparison_indices":sorted(display_indices), "dynamic_error_cm":None}
    (args.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
