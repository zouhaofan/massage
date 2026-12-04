"""Reconstruct the side-lying mannequin from one aligned RealSense view."""
from argparse import ArgumentParser
import json
from pathlib import Path
import struct
import warnings

import cv2
import numpy as np
from scipy import ndimage

SCENE = Path(__file__).resolve().parents[2] / "02_场景/MuJoCo_FR5侧背"
# RGB pixels tracing the mannequin in this camera setup, from waist to head.
OUTLINE = np.array([
    (70, 446), (77, 411), (88, 371), (100, 337), (123, 312),
    (164, 313), (226, 328), (302, 354), (379, 374), (457, 375),
    (520, 368), (576, 354), (632, 347), (672, 347), (689, 355),
    (699, 389), (708, 427), (721, 444), (756, 442), (787, 432),
    (797, 419), (825, 411), (843, 422), (869, 424), (902, 437),
    (924, 465), (935, 497), (934, 530), (924, 554), (900, 575),
    (868, 587), (841, 587), (843, 598), (813, 592), (780, 573),
    (752, 559), (724, 561), (708, 577), (697, 609), (685, 635),
    (668, 647), (623, 649), (578, 643), (509, 623), (451, 608),
    (388, 601), (340, 607), (285, 622), (230, 635), (170, 645),
    (114, 646), (83, 636), (68, 614), (64, 583), (69, 549),
    (81, 522), (99, 500), (99, 475), (84, 460),
], dtype=np.int32)
ANCHOR_UV = (525, 477)
GRID_STEP_M = 0.004


def capture(path):
    import pyrealsense2 as rs

    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 30)
    config.enable_stream(rs.stream.depth, 848, 480, rs.format.z16, 30)
    profile = pipeline.start(config)
    aligner = rs.align(rs.stream.color)
    try:
        for _ in range(20):
            pipeline.wait_for_frames()
        depths = []
        while len(depths) < 24:
            frames = aligner.process(pipeline.wait_for_frames())
            depth = frames.get_depth_frame()
            color = frames.get_color_frame()
            if depth and color:
                depths.append(np.asanyarray(depth.get_data()).copy())
        intr = depth.profile.as_video_stream_profile().intrinsics
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="All-NaN slice encountered")
            median = np.nanmedian(np.where(np.array(depths) > 0, depths, np.nan), axis=0)
        median = np.nan_to_num(median).astype(np.uint16)
        np.savez_compressed(path, depth=median, color=np.asanyarray(color.get_data()),
                            intrinsics=[intr.fx, intr.fy, intr.ppx, intr.ppy],
                            scale=profile.get_device().first_depth_sensor().get_depth_scale(),
                            frames=len(depths), device=profile.get_device().get_info(rs.camera_info.name))
    finally:
        pipeline.stop()


def write_visual_mesh(path, u, v, heights, silhouette, thickness):
    # The visible front uses the same samples as the contact heightfield.
    cells = silhouette[:-1, :-1] & silhouette[1:, :-1] & silhouette[:-1, 1:] & silhouette[1:, 1:]
    width = len(u)
    r, c = np.where(cells)
    a = r * width + c
    triangles = np.vstack((np.column_stack((a, a + 1, a + width + 1)),
                           np.column_stack((a, a + width + 1, a + width))))
    used, remapped = np.unique(triangles, return_inverse=True)
    faces = remapped.reshape(-1, 3)
    r, c = np.divmod(used, width)
    xyz = np.column_stack((u[c], v[r], heights[r, c]))
    rear = xyz.copy()
    rear[:, 2] -= thickness[r, c]
    rear[:, 0] *= 0.985
    rear[:, 1] = 0.94 * rear[:, 1] + 0.06 * np.mean(v)
    directed = np.vstack((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    _, inverse, counts = np.unique(np.sort(directed, axis=1), axis=0,
                                   return_inverse=True, return_counts=True)
    a, b = directed[counts[inverse] == 1].T
    n = len(used)
    sides = np.vstack((np.column_stack((b, a, a + n)), np.column_stack((b, a + n, b + n))))
    all_faces = np.vstack((faces, faces[:, ::-1] + n, sides))
    with path.open("w", encoding="ascii") as stream:
        np.savetxt(stream, np.vstack((xyz, rear)), fmt="v %.6f %.6f %.6f")
        uv = np.column_stack((c / (len(u) - 1), r / (len(v) - 1)))
        np.savetxt(stream, np.vstack((uv, uv)), fmt="vt %.7f %.7f")
        for a, b, c in all_faces + 1:
            stream.write(f"f {a}/{a} {b}/{b} {c}/{c}\n")


def reconstruct(source, output):
    with np.load(source) as scan:
        raw = scan["depth"]
        color = scan["color"]
        fx, fy, cx, cy = scan["intrinsics"]
        scale = float(scan["scale"])
        frames = int(scan["frames"])
        device = str(scan["device"])
    z = raw * scale
    mask = cv2.fillPoly(np.zeros(raw.shape, np.uint8), [OUTLINE], 1).astype(bool)
    valid = mask & (z > 0.83) & (z < 1.15)
    if np.count_nonzero(valid) < 0.75 * np.count_nonzero(mask):
        raise ValueError("Too little valid depth for the side-back outline. Check camera alignment.")
    anchor_x, anchor_y = ANCHOR_UV
    z_anchor = np.median(z[anchor_y-5:anchor_y+6, anchor_x-5:anchor_x+6])
    x_anchor = (anchor_x - cx) * z_anchor / fx
    y_anchor = (anchor_y - cy) * z_anchor / fy
    nearest_pixel = ndimage.distance_transform_edt(~valid, return_distances=False, return_indices=True)
    rows, cols = np.indices(raw.shape)
    z_filled = z[tuple(nearest_pixel)]
    u_image = (cols - cx) * z_filled / fx - x_anchor
    v_image = y_anchor - (rows - cy) * z_filled / fy
    # Project the traced contour with depths sampled just inside it. Stereo
    # registration at the outline can pick up the table or background.
    interior = valid & ndimage.binary_erosion(mask, iterations=12)
    edge_pixel = ndimage.distance_transform_edt(~interior, return_distances=False, return_indices=True)
    outline_x, outline_y = OUTLINE.T
    contour_z = z[tuple(edge_pixel[:, outline_y, outline_x])]
    contour_u = (outline_x - cx) * contour_z / fx - x_anchor
    contour_v = y_anchor - (outline_y - cy) * contour_z / fy
    u0, v0 = (np.floor([contour_u.min() / GRID_STEP_M, contour_v.min() / GRID_STEP_M]) - 3).astype(int)
    u1, v1 = (np.ceil([contour_u.max() / GRID_STEP_M, contour_v.max() / GRID_STEP_M]) + 3).astype(int)
    u = GRID_STEP_M * np.arange(u0, u1 + 1)
    v = GRID_STEP_M * np.arange(v0, v1 + 1)
    shape = (len(v), len(u))
    col = np.rint((u_image - u[0]) / GRID_STEP_M).astype(int)
    row = np.rint((v_image - v[0]) / GRID_STEP_M).astype(int)
    contour = np.rint(np.column_stack(((contour_u - u[0]) / GRID_STEP_M,
                                       (contour_v - v[0]) / GRID_STEP_M))).astype(np.int32)
    outline = cv2.fillPoly(np.zeros(shape, np.uint8), [contour], 1)
    silhouette = ndimage.gaussian_filter(outline.astype(float), 1.65) > 0.46
    valid_grid = valid & (row >= 0) & (row < len(v)) & (col >= 0) & (col < len(u))
    projected_depth = valid_grid.copy()
    projected_depth[valid_grid] &= silhouette[row[valid_grid], col[valid_grid]]

    # Bin measured depth in metric coordinates and smooth stereo quantization.
    total = np.zeros(shape)
    counts = np.zeros(shape, dtype=int)
    np.add.at(total, (row[projected_depth], col[projected_depth]), z[projected_depth])
    np.add.at(counts, (row[projected_depth], col[projected_depth]), 1)
    known = counts > 0
    nearest = ndimage.distance_transform_edt(~known, return_distances=False, return_indices=True)
    depth = ndimage.gaussian_filter((total / np.maximum(counts, 1))[tuple(nearest)], 2.8)
    edge_dist = ndimage.distance_transform_edt(silhouette) * GRID_STEP_M
    collar = np.clip(edge_dist / 0.024, 0, 1)
    # The back wall and rounded silhouette edges complete the occluded side.
    thickness = 0.012 + 0.108 * np.sqrt(np.clip(edge_dist / 0.075, 0, 1))
    base_depth = float(np.max(depth[silhouette]) + 0.060)
    front = base_depth - depth - 0.021 * (1 - collar) ** 2

    u_grid, v_grid = np.meshgrid(u, v)
    map_x = ((u_grid + x_anchor) * fx / depth + cx).astype(np.float32)
    map_y = ((y_anchor - v_grid) * fy / depth + cy).astype(np.float32)
    # Texture samples stay inside the traced silhouette near the edge.
    texture = cv2.remap(color[tuple(nearest_pixel)], map_x, map_y, cv2.INTER_LINEAR)
    texture = cv2.resize(texture[::-1].copy(), None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    cv2.imwrite(str(output / "mannequin.png"), texture)
    write_visual_mesh(output / "mannequin.obj", u, v, front, silhouette, thickness)
    hfield = np.where(silhouette, front, 0)
    height_scale = float(hfield.max())
    with (output / "back.hfield").open("wb") as stream:
        stream.write(struct.pack("<ii", *shape))
        stream.write((hfield / height_scale).astype("<f4").tobytes())
    np.savez_compressed(output / "surface.npz", u=u, v=v, h=hfield, support=known & silhouette)

    annotated = color.copy()
    cv2.polylines(annotated, [OUTLINE], True, (70, 215, 255), 2)
    cv2.drawMarker(annotated, ANCHOR_UV, (15, 215, 80), cv2.MARKER_CROSS, 24, 2)
    cv2.imwrite(str(output / "采集定位.jpg"), annotated[267:680, 33:955])
    meta = {
        "device": device, "frames": frames, "depth_scale_m": scale,
        "color_intrinsics_fx_fy_cx_cy": [fx, fy, cx, cy],
        "outline_color_px": OUTLINE.tolist(), "anchor_color_px": ANCHOR_UV,
        "valid_depth_fraction_in_outline": float(valid[mask].mean()),
        "grid_step_m": GRID_STEP_M, "grid_shape_v_u": shape,
        "height_scale_m": height_scale, "anchor_depth_m": float(z_anchor),
        "outline_extents_m_u_v": [float(np.ptp(u[np.any(silhouette, axis=0)])),
                                  float(np.ptp(v[np.any(silhouette, axis=1)]))],
        "depth_range_m": np.percentile(z[valid], [1, 99]).tolist(),
    }
    (output / "scan.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in meta.items() if k != "outline_color_px"}, ensure_ascii=False))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=SCENE)
    parser.add_argument("--capture", action="store_true", help="Replace the RGB-D source using the current camera view.")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    source = args.output / "capture.npz"
    if args.capture:
        capture(source)
    reconstruct(source, args.output)


if __name__ == "__main__":
    main()
