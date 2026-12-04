"""Reconstruct paths from the four segmented bands."""

import cv2
import numpy as np


def centerline(mask, max_gap=8, side_lying=False):
    if side_lying:
        mask = mask.T
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    if count == 1:
        return np.empty((0, 2), dtype=np.float32)
    largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    component = (labels == largest).astype(np.uint8)
    thinning = getattr(getattr(cv2, "ximgproc", None), "thinning", None)
    skeleton = thinning(component * 255) if thinning is not None else component
    ys = np.flatnonzero(skeleton.any(axis=1))
    if len(ys) == 0:
        return np.empty((0, 2), dtype=np.float32)
    ys = max(np.split(ys, np.flatnonzero(np.diff(ys) > max_gap + 1) + 1), key=len)
    if len(ys) < 24:
        return np.empty((0, 2), dtype=np.float32)
    xs = [np.median(np.flatnonzero(skeleton[y])) for y in ys]
    rows = np.arange(ys[0], ys[-1] + 1)
    curve = np.interp(rows, ys, xs).astype(np.float32)
    padded = np.pad(curve, (2, 2), mode="edge")
    curve = np.median(np.lib.stride_tricks.sliding_window_view(padded, 5), axis=1)
    columns = (rows, curve) if side_lying else (curve, rows)
    return np.column_stack(columns).astype(np.float32)


def project(points, depth, camera):
    import pyrealsense2 as rs

    info = camera["intrinsics"]
    intrinsics = rs.intrinsics()
    for key in ("width", "height", "ppx", "ppy", "fx", "fy", "coeffs"):
        setattr(intrinsics, key, info[key])
    intrinsics.model = getattr(rs.distortion, info["model"])
    if intrinsics.model == rs.distortion.modified_brown_conrady:
        raise ValueError("This color distortion model requires undistortion before deprojection.")
    rotation = camera.get("rotation_ccw", 0)
    xyz = np.full((len(points), 3), np.nan)
    for index, (x, y) in enumerate(points):
        u, v = int(round(float(x))), int(round(float(y)))
        if not (0 <= v < depth.shape[0] and 0 <= u < depth.shape[1]):
            continue
        z = float(depth[v, u]) * camera["depth_scale_m"]
        if z > 0.1:
            if rotation == 90:
                x, y = intrinsics.width - 1 - y, x
            elif rotation == 180:
                x, y = intrinsics.width - 1 - x, intrinsics.height - 1 - y
            elif rotation == 270:
                x, y = y, intrinsics.height - 1 - x
            xyz[index] = rs.rs2_deproject_pixel_to_point(intrinsics, [float(x), float(y)], z)
    return xyz


def compare(reference, predicted, depth, camera, min_coverage=0.8):
    """Match centerlines along the strips' main image axis."""
    if len(reference) == 0:
        raise ValueError("Reference strip centerline is too short.")
    longitudinal = 0 if camera.get("layout") == "side-lying" else 1
    lateral = 1 - longitudinal
    _, ref_idx, pred_idx = np.intersect1d(
        reference[:, longitudinal], predicted[:, longitudinal], return_indices=True,
    )
    ref = reference[ref_idx]
    pred = predicted[pred_idx]
    result = {
        "reference_rows": len(reference),
        "predicted_rows": len(predicted),
        "coverage": len(ref) / len(reference),
        "mean_px": None,
        "max_px": None,
        "depth_coverage": 0.0,
        "mean_mm": None,
        "max_mm": None,
    }
    if len(ref) == 0:
        return result
    xyz_ref = project(ref, depth, camera)
    xyz_pred = project(pred, depth, camera)
    valid = np.isfinite(xyz_ref).all(axis=1) & np.isfinite(xyz_pred).all(axis=1)
    result["depth_coverage"] = float(valid.sum() / len(reference))
    if result["coverage"] >= min_coverage:
        error_px = np.abs(pred[:, lateral] - ref[:, lateral])
        result.update(mean_px=float(error_px.mean()), max_px=float(error_px.max()))
    if result["depth_coverage"] >= min_coverage:
        error_mm = 1000 * np.linalg.norm(xyz_pred[valid] - xyz_ref[valid], axis=1)
        result.update(mean_mm=float(error_mm.mean()), max_mm=float(error_mm.max()))
    return result
