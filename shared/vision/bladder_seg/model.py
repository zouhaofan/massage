"""YOLO26 segmentation training, inference and held-out evaluation."""

import sys
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

import cv2
import numpy as np

from .dataset import (
    BGR, CLASSES, DISPLAY_ORDER, approved_mask, read_frame, read_image, read_json,
    repair_inputs, review_inputs, rgbd_image, write_image, write_json,
)
from .geometry import centerline, compare, project


def load_model(weights, require_custom=True, task="segment"):
    from ultralytics import YOLO

    if not weights.is_file():
        raise ValueError(f"Missing weights: {weights}")
    model = YOLO(str(weights))
    if model.task != task:
        raise ValueError(f"Expected {task} weights: {weights}")
    if require_custom and tuple(model.names.values()) != CLASSES:
        raise ValueError("These weights do not contain the four bladder strip classes.")
    return model


def input_channels(model):
    return model.model.yaml.get("channels", 3)


def train(dataset, weights, work, epochs, imgsz, batch, device, use_rgbd):
    data_yaml = (dataset / "rgbd" if use_rgbd else dataset) / "data.yaml"
    if not (dataset / "manifest.json").is_file() or not data_yaml.is_file():
        raise ValueError("Build the dataset first. Use build --rgbd to export four-channel input.")
    model = load_model(weights, require_custom=False)
    if not use_rgbd and input_channels(model) != 3:
        raise ValueError("RGB mode requires a three-channel checkpoint.")
    model.train(
        data=str(data_yaml.resolve()), epochs=epochs, imgsz=imgsz, batch=batch,
        device=device, project=str(work / "runs"),
        name="yolo26n-seg-rgbd" if use_rgbd else "yolo26n-seg-rgb", seed=42, mask_ratio=2,
        fliplr=0.0, flipud=0.0, mosaic=0.0, mixup=0.0, cutmix=0.0, copy_paste=0.0,
        degrees=0.0, translate=0.05, scale=0.10, workers=4, plots=not use_rgbd,
    )
    print(Path(model.trainer.save_dir) / "weights" / "best.pt")


def predict(model, color, depth, camera, device, imgsz, confidence):
    image = rgbd_image(color, depth, camera) if input_channels(model) == 4 else color
    result = model.predict(
        image, device=device, imgsz=imgsz, conf=confidence, retina_masks=True, verbose=False,
    )[0]
    paths = {}
    if result.masks is None:
        return paths
    scores = result.boxes.conf.cpu().numpy()
    classes = result.boxes.cls.cpu().numpy().astype(int)
    masks = result.masks.data.cpu().numpy()
    for idx in np.argsort(-scores):
        name = CLASSES[classes[idx]]
        if name in paths:
            continue
        path = centerline(masks[idx] > 0.5, side_lying=camera.get("layout") == "side-lying")
        if len(path):
            paths[name] = (path, float(scores[idx]))
    return paths


def export_prediction(sample, model, output, device, imgsz, confidence, *, taped_only=False):
    if not taped_only and (sample / "clean").is_dir():
        color, depth, camera = read_frame(sample / "clean")
        source = "clean"
    else:
        review = read_json(sample / "review.json")
        mask = approved_mask(sample, review)
        (color, depth, camera), _ = review_inputs(sample, mask, use_clean=False)
        color, depth = repair_inputs(color, depth, mask, side_lying=camera.get("layout") == "side-lying")
        source = "repaired"
    paths = predict(model, color, depth, camera, device, imgsz, confidence)
    preview = color.copy()
    lines = {}
    for idx, name in enumerate(CLASSES):
        if name not in paths:
            lines[name] = None
            continue
        path, score = paths[name]
        xyz = project(path, depth, camera)
        valid = np.isfinite(xyz).all(axis=1)
        cv2.polylines(preview, [np.rint(path).astype(np.int32)], False, BGR[idx], 2, cv2.LINE_AA)
        label_x, label_y = np.rint(path[0]).astype(int)
        cv2.putText(preview, f"{name} {score:.2f}", (label_x, max(14, label_y - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, BGR[idx], 1, cv2.LINE_AA)
        lines[name] = {
            "confidence": score,
            "pixels": path.tolist(),
            "camera_xyz_m": [point.tolist() if ok else None for point, ok in zip(xyz, valid)],
            "depth_coverage": float(valid.mean()),
        }
    output.mkdir(parents=True, exist_ok=False)
    write_image(output / "preview.png", preview)
    write_json(output / "paths.json", {
        "sample": sample.name, "source": source, "coordinates": "native_color_camera_meters", "lines": lines,
    })
    print(output)


class PoseBaseline:
    """Run the legacy viewer's RGB analysis on individual frames."""

    def __init__(self, weights, device):
        root = Path(__file__).resolve().parents[3]
        sys.path[:0] = [str(root / "robots" / "fairino"), str(root / "shared" / "vision")]
        import detection_viewer

        self.viewer = detection_viewer
        model = load_model(weights, require_custom=False, task="pose")
        model.to("cpu" if device == "cpu" else f"cuda:{device}" if device.isdigit() else device)
        self.detector = SimpleNamespace(model=model, user_finger_width_mm=45.0)

    def predict(self, color, side_lying=False):
        viewer = self.viewer
        demo = viewer._create_vision_only_demo("back")
        demo.detector = self.detector
        demo.smoother = viewer.PointSmoother(alpha=0.25, max_step_px=12.0)
        demo.stabilizer = viewer.MeridianLineStabilizer()
        prior_horizontal_lock = viewer.ft.BACK_LOCK_HORIZONTAL
        try:
            viewer.ft.BACK_LOCK_HORIZONTAL = side_lying
            lines = viewer._current_back_lines(demo._analyze_visual_frame(color))
        finally:
            viewer.ft.BACK_LOCK_HORIZONTAL = prior_horizontal_lock
        if not lines:
            return {}
        longitudinal = 0 if side_lying else 1
        lateral = 1 - longitudinal
        limits = color.shape[:2][::-1]
        paths = {}
        ordered = sorted(lines, key=lambda line: np.mean(line, axis=0)[lateral])
        for class_id, line in zip(DISPLAY_ORDER, ordered):
            start, end = sorted(line, key=lambda point: point[longitudinal])
            first = max(0, int(np.ceil(start[longitudinal])))
            last = min(limits[longitudinal] - 1, int(np.floor(end[longitudinal])))
            if last <= first:
                continue
            positions = np.arange(first, last + 1)
            offsets = np.interp(positions, (start[longitudinal], end[longitudinal]),
                                (start[lateral], end[lateral]))
            inside = (0 <= offsets) & (offsets <= limits[lateral] - 1)
            columns = (positions, offsets) if side_lying else (offsets, positions)
            paths[CLASSES[class_id]] = np.column_stack(columns)[inside]
        return paths


def evaluate(dataset, model, pose_weights, output, device, imgsz, confidence):
    if output.exists():
        raise ValueError(f"Report already exists: {output}")
    pose = PoseBaseline(pose_weights, device) if pose_weights else None
    samples = [entry for entry in read_json(dataset / "manifest.json") if entry["split"] == "test"]
    if not samples or any(sample["source"] not in ("clean", "repaired") for sample in samples):
        raise ValueError("Evaluation requires a held-out test split with known input sources.")
    rows = []
    method_name = "yolo26_seg_rgbd" if input_channels(model) == 4 else "yolo26_seg_rgb"
    missing = np.empty((0, 2))
    for sample in samples:
        name = sample["id"]
        color = read_image(dataset / "images" / "test" / f"{name}.png", cv2.IMREAD_COLOR)
        depth = read_image(dataset / "depth" / "test" / f"{name}.png")
        camera = read_json(dataset / "camera" / "test" / f"{name}.json")
        side_lying = camera.get("layout") == "side-lying"
        mask = read_image(dataset / "masks" / "test" / f"{name}.png")
        paths = predict(model, color, depth, camera, device, imgsz, confidence)
        methods = {method_name: {key: value[0] for key, value in paths.items()}}
        if pose is not None:
            methods["yolo11_pose"] = pose.predict(color, side_lying=side_lying)
        for class_id, line in enumerate(CLASSES, start=1):
            reference = centerline(mask == class_id, side_lying=side_lying)
            for method, paths in methods.items():
                measurement = compare(reference, paths.get(line, missing), depth, camera)
                rows.append({**sample, "method": method, "line": line, **measurement})
    summary = []
    groups = {}
    for row in rows:
        key = (row["method"], row["source"], row["scene"], row["line"])
        groups.setdefault(key, []).append(row)
    class_order = {name: index for index, name in enumerate(CLASSES)}
    for method, source, scene, line in sorted(groups, key=lambda key: (*key[:3], class_order[key[3]])):
        subset = groups[method, source, scene, line]
        found = [row for row in subset if row["predicted_rows"]]
        xy = [row["mean_px"] for row in subset if row["mean_px"] is not None]
        xyz = [row["mean_mm"] for row in subset if row["mean_mm"] is not None]
        summary.append({
            "method": method, "source": source, "scene": scene, "line": line, "frames": len(subset),
            "subjects": len({row["subject"] for row in subset}),
            "detected_frames": len(found), "mean_coverage": mean(row["coverage"] for row in subset),
            "mean_depth_coverage": mean(row["depth_coverage"] for row in subset),
            "scored_px_frames": len(xy), "scored_mm_frames": len(xyz),
            "mean_px": mean(xy) if xy else None, "mean_mm": mean(xyz) if xyz else None,
        })
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, {"min_coverage_for_error": 0.8, "summary": summary, "frames": rows})
    print(output)
