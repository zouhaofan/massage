"""Capture files, strip masks and subject-level YOLO dataset export."""

import hashlib
import json
import re
import shutil
import tempfile
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import cv2
import numpy as np


CLASSES = ("left_inner", "left_outer", "right_inner", "right_outer")
DISPLAY_ORDER = (1, 0, 2, 3)  # Across the strips in the annotated camera view.
BGR = ((240, 178, 36), (214, 75, 38), (40, 153, 249), (62, 62, 244))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_image(path, flags=cv2.IMREAD_UNCHANGED):
    if not path.is_file():
        raise ValueError(f"Missing image: {path}")
    image = cv2.imread(str(path), flags)
    if image is None:
        raise ValueError(f"Cannot read image: {path}")
    return image


def write_image(path, image):
    if not cv2.imwrite(str(path), image):
        raise ValueError(f"Cannot write image: {path}")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rgbd_image(color, depth, camera):
    """Pack RGB and metric depth into four uint8 planes for Ultralytics."""
    metres = depth.astype(np.float32) * camera["depth_scale_m"]
    # Reserve 0 for missing depth. Clamp the remaining values to 0.2–2.0 m.
    encoded = 1 + np.rint(np.clip((metres - 0.2) / 1.8, 0, 1) * 254)
    encoded[depth == 0] = 0
    return np.dstack((color[:, :, ::-1], encoded.astype(np.uint8)))


def identifier(value):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", value):
        raise ValueError(f"Use only ASCII letters, numbers, underscores or hyphens: {value!r}")
    return value


def read_frame(folder):
    color = read_image(folder / "color.png", cv2.IMREAD_COLOR)
    depth = read_image(folder / "depth.png")
    meta = read_json(folder / "camera.json")
    intrinsics = meta["intrinsics"]
    if depth.shape != color.shape[:2] or depth.dtype != np.uint16:
        raise ValueError(f"Expected aligned uint16 depth: {folder}")
    native_shape = (intrinsics["height"], intrinsics["width"])
    rotation = meta.get("rotation_ccw", 0)
    if rotation not in (0, 90, 180, 270):
        raise ValueError(f"Unknown image rotation: {folder}")
    if meta.get("layout", "upright") not in ("upright", "side-lying"):
        raise ValueError(f"Unknown strip layout: {folder}")
    expected_shape = native_shape[::-1] if rotation in (90, 270) else native_shape
    if depth.shape != expected_shape or not (
        np.isfinite(meta["depth_scale_m"]) and meta["depth_scale_m"] > 0
    ):
        raise ValueError(f"Depth does not match camera metadata: {folder}")
    return color, depth, meta


def overlay(color, classes):
    painted = color.copy()
    for index, bgr in enumerate(BGR, start=1):
        painted[classes == index] = bgr
    return cv2.addWeighted(color, 0.5, painted, 0.5, 0)


def strip_components(pixels):
    """Find connected bands in a view where each strip runs along the rows."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 5))
    closed = cv2.morphologyEx(pixels.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    count, components, stats, centroids = cv2.connectedComponentsWithStats(closed)
    candidates = [
        i for i in range(1, count)
        if stats[i, cv2.CC_STAT_HEIGHT] >= max(24, round(pixels.shape[0] * 0.2))
        and stats[i, cv2.CC_STAT_AREA] >= stats[i, cv2.CC_STAT_HEIGHT] * 2
        and stats[i, cv2.CC_STAT_HEIGHT] >= 2 * stats[i, cv2.CC_STAT_WIDTH]
    ]
    return components, stats, centroids, candidates


def strip_mask(color, palette, roi=None, side_lying=False):
    """Label strips by position in a shared color mask, or load a legacy palette."""
    height, width = color.shape[:2]
    x, y, w, h = roi or (0, 0, width, height)
    if not (0 <= x < x + w <= width and 0 <= y < y + h <= height):
        raise ValueError("ROI is outside the image.")
    crop = color[y:y+h, x:x+w]
    if side_lying:
        crop = np.swapaxes(crop, 0, 1)
    if "lab" in palette:
        lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float32)
        distance = np.linalg.norm(lab - np.asarray(palette["lab"], dtype=np.float32), axis=2)
        components, _, centroids, candidates = strip_components(distance <= palette["radius"])
        if len(candidates) != len(CLASSES):
            raise ValueError(f"Found {len(candidates)} strips, expected 4. "
                             "Adjust the back ROI or recalibrate on the tape.")
        lateral_order = sorted(candidates, key=lambda idx: centroids[idx, 0])
        labels = np.zeros(components.shape, dtype=np.uint8)
        for class_id, component in zip(DISPLAY_ORDER, lateral_order):
            labels[components == component] = class_id + 1
    else:
        labels = distinct_strip_mask(crop, palette)
    mask = np.zeros((height, width), dtype=np.uint8)
    mask[y:y+h, x:x+w] = labels.T if side_lying else labels
    return mask


def distinct_strip_mask(color, palette):
    hue, sat, value = cv2.split(cv2.cvtColor(color, cv2.COLOR_BGR2HSV))
    hue = hue.astype(np.int16)
    labels = np.zeros(hue.shape, dtype=np.uint8)
    centers = []
    for class_id, name in enumerate(CLASSES, start=1):
        sample = palette[name]
        diff = np.abs(hue - sample["hue"])
        pixels = (np.minimum(diff, 180 - diff) <= sample["radius"]) & (
            sat >= sample["min_sat"]
        ) & (value >= sample["min_value"])
        components, stats, centroids, candidates = strip_components(pixels)
        candidates.sort(key=lambda i: stats[i, cv2.CC_STAT_AREA], reverse=True)
        if not candidates or (
            len(candidates) > 1
            and stats[candidates[1], cv2.CC_STAT_AREA] >= 0.5 * stats[candidates[0], cv2.CC_STAT_AREA]
        ):
            raise ValueError(f"{name}: no unique strip found; adjust ROI, palette or lighting.")
        component = components == candidates[0]
        if np.any(labels[component]):
            raise ValueError(f"{name}: overlaps another class; calibrate more distinct colors.")
        labels[component] = class_id
        centers.append(centroids[candidates[0], 0])
    if not np.all(np.diff(np.asarray(centers)[list(DISPLAY_ORDER)]) > 0):
        raise ValueError("Strip order must be left_outer, left_inner, right_inner, right_outer.")
    return labels


def repair_inputs(color, depth, mask, padding=4, side_lying=False):
    """Inpaint RGB and interpolate only across the narrow taped bands in Z16."""
    if side_lying:
        depth, mask = depth.T, mask.T
    covered = cv2.dilate((mask > 0).astype(np.uint8), np.ones((2 * padding + 1,) * 2, np.uint8))
    repaired_rgb = cv2.inpaint(color, covered.T if side_lying else covered, 5, cv2.INPAINT_TELEA)
    repaired_depth = depth.copy()
    for y in np.flatnonzero(covered.any(axis=1)):
        columns = np.flatnonzero(covered[y])
        for run in np.split(columns, np.flatnonzero(np.diff(columns) > 1) + 1):
            left, right = int(run[0]), int(run[-1])
            before = depth[y, max(0, left-6):left]
            after = depth[y, right+1:right+7]
            before = before[(before > 0) & (covered[y, max(0, left-6):left] == 0)]
            after = after[(after > 0) & (covered[y, right+1:right+7] == 0)]
            repaired_depth[y, run] = 0
            if len(before) >= 3 and len(after) >= 3:
                anchors = (np.median(before), np.median(after))
                repaired_depth[y, run] = np.rint(np.interp(run, (left-1, right+1), anchors))
    return repaired_rgb, repaired_depth.T if side_lying else repaired_depth


def polygons(mask):
    height, width = mask.shape
    rows = []
    for index, name in enumerate(CLASSES):
        contours, _ = cv2.findContours(
            (mask == index + 1).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if len(contours) != 1 or cv2.contourArea(contours[0]) < 10:
            raise ValueError(f"{name}: expected one contiguous polygon.")
        points = contours[0].reshape(-1, 2) / np.array([width, height])
        rows.append(f"{index} " + " ".join(f"{coordinate:.6f}" for coordinate in points.flat))
    return "\n".join(rows) + "\n"


def review_inputs(sample, mask, *, use_clean=True):
    """Return original data and, if present, a compatible clean frame."""
    taped = read_frame(sample / "taped")
    if mask.shape != taped[1].shape:
        raise ValueError("Mask shape does not match taped frame.")
    clean = read_frame(sample / "clean") if use_clean and (sample / "clean").is_dir() else None
    if clean is not None:
        for field in ("serial", "intrinsics", "depth_scale_m", "rotation_ccw"):
            if clean[2].get(field) != taped[2].get(field):
                raise ValueError(f"Clean and taped camera parameters differ: {field}")
        if clean[2].get("layout", "upright") != taped[2].get("layout", "upright"):
            raise ValueError("Clean and taped frames must use the same strip layout.")
    return taped, clean


def approved_mask(sample, review):
    path = sample / "mask.png"
    if review["mask_sha256"] != digest(path):
        raise ValueError(f"{sample.name}: the mask changed after review. Review it again.")
    return read_image(path)


def export_sample(sample, *, staging, val_subjects, test_subjects, include_rgbd, taped_only):
    data = read_json(sample / "sample.json")
    subject = data["subject"]
    split = "test" if subject in test_subjects else "val" if subject in val_subjects else "train"
    review = read_json(sample / "review.json")
    source = "repaired" if taped_only else review["source"]
    if not taped_only and split != "train" and source == "repaired" and review.get("method") == "automatic":
        print(f"Skipped {sample.name}: {split} requires a verified clean frame.")
        return None
    mask = approved_mask(sample, review)
    taped, clean = review_inputs(sample, mask, use_clean=not taped_only)
    if source == "clean" and clean is not None:
        color, depth, meta = clean
    elif source == "repaired" and (taped_only or split == "train"):
        meta = taped[2]
        color, depth = repair_inputs(*taped[:2], mask, side_lying=meta.get("layout") == "side-lying")
        data["clean_frame"] = None
    else:
        raise ValueError(f"{sample.name}: {split} requires a reviewed, paired clean frame.")
    name = identifier(sample.name)
    if taped_only:
        shutil.copyfile(sample / "taped" / "color.png", staging / "taped_images" / split / f"{name}.png")
    write_image(staging / "images" / split / f"{name}.png", color)
    write_image(staging / "depth" / split / f"{name}.png", depth)
    shutil.copyfile(sample / "mask.png", staging / "masks" / split / f"{name}.png")
    write_json(staging / "camera" / split / f"{name}.json", meta)
    labels = staging / "labels" / split / f"{name}.txt"
    labels.write_text(polygons(mask), encoding="utf-8")
    if include_rgbd:
        packed = rgbd_image(color, depth, meta)
        path = staging / "rgbd" / "images" / split / f"{name}.tiff"
        if not cv2.imwritemulti(str(path), list(cv2.split(packed))):
            raise ValueError(f"Cannot write four-plane TIFF: {path}")
        shutil.copyfile(labels, staging / "rgbd" / "labels" / split / labels.name)
    return {**data, "id": name, "split": split, "source": source}


def build(raw, target, val_subjects, test_subjects, include_rgbd=False, *, taped_only=False, workers=1):
    if not val_subjects or not test_subjects or val_subjects & test_subjects:
        raise ValueError("Assign different, non-empty validation and test subject sets.")
    target = target.resolve()
    if target.exists():
        raise ValueError(f"Output already exists: {target}. Choose a new dataset directory.")
    folders = [p for p in sorted(raw.iterdir()) if p.is_dir() and (p / "review.json").is_file()]
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        staging = Path(temp) / "dataset"
        for split in ("train", "val", "test"):
            for name in ("images", "labels", "masks", "depth", "camera"):
                (staging / name / split).mkdir(parents=True)
            if taped_only:
                (staging / "taped_images" / split).mkdir(parents=True)
            if include_rgbd:
                for name in ("images", "labels"):
                    (staging / "rgbd" / name / split).mkdir(parents=True)
        export = partial(export_sample, staging=staging, val_subjects=val_subjects,
                         test_subjects=test_subjects, include_rgbd=include_rgbd, taped_only=taped_only)
        if workers == 1:
            results = list(map(export, folders))
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                results = list(pool.map(export, folders, chunksize=8))
        entries = [entry for entry in results if entry is not None]
        for split, expected in (("train", None), ("val", val_subjects), ("test", test_subjects)):
            actual = {entry["subject"] for entry in entries if entry["split"] == split}
            if not actual or (expected is not None and actual != expected):
                raise ValueError(f"{split}: missing approved samples for "
                                 f"{sorted(expected - actual) if expected else 'training subjects'}.")
        write_json(staging / "manifest.json", entries)
        # JSON is a valid YAML document. Keep relative split paths portable.
        yaml = {
            "train": "images/train", "val": "images/val", "test": "images/test",
            "names": list(CLASSES),
        }
        write_json(staging / "data.yaml", yaml)
        if include_rgbd:
            write_json(staging / "rgbd" / "data.yaml", {**yaml, "channels": 4})
        staging.rename(target)
    return entries
