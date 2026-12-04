"""Local RealSense capture and interactive strip review."""

import tempfile
from pathlib import Path

import cv2
import numpy as np

from .dataset import (
    BGR, CLASSES, digest, overlay, polygons, read_image, read_json,
    repair_inputs, review_inputs, write_image, write_json,
)


def start_camera(serial):
    import pyrealsense2 as rs

    pipeline, config = rs.pipeline(), rs.config()
    if serial:
        config.enable_device(serial)
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    profile = pipeline.start(config)
    return pipeline, profile, rs.align(rs.stream.color)


def camera_metadata(profile, color_frame, rotation, layout):
    import pyrealsense2 as rs

    device = profile.get_device()
    intrinsics = color_frame.profile.as_video_stream_profile().get_intrinsics()
    params = {
        field: getattr(intrinsics, field)
        for field in ("width", "height", "ppx", "ppy", "fx", "fy", "coeffs")
    }
    return {
        "depth_scale_m": device.first_depth_sensor().get_depth_scale(),
        "serial": device.get_info(rs.camera_info.serial_number),
        "rotation_ccw": rotation,
        "layout": layout,
        "intrinsics": {**params, "model": intrinsics.model.name},
    }


def frame_timestamps(color_frame, depth_frame):
    return {
        "color": color_frame.get_timestamp(), "depth": depth_frame.get_timestamp(),
        "color_domain": str(color_frame.get_frame_timestamp_domain()),
        "depth_domain": str(depth_frame.get_frame_timestamp_domain()),
    }


def write_frame(folder, color, depth, camera):
    folder.mkdir()
    write_image(folder / "color.png", color)
    write_image(folder / "depth.png", depth)
    write_json(folder / "camera.json", camera)


def capture(sample, subject, scene, kind, serial=None, rotation=0, layout="side-lying"):
    data = {"subject": subject, "scene": scene}
    if (sample / "sample.json").exists() and read_json(sample / "sample.json") != data:
        raise ValueError("This sample is already assigned to a different subject or scene.")
    target = sample / kind
    if target.exists():
        raise ValueError(f"{target} already exists. Choose a new sample ID.")
    pipeline, profile, align = start_camera(serial)
    window = f"{sample.name} | {kind} | s save, q quit"
    try:
        cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
        for _ in range(20):
            pipeline.wait_for_frames()
        while True:
            frames = align.process(pipeline.wait_for_frames())
            depth_frame, color_frame = frames.get_depth_frame(), frames.get_color_frame()
            if depth_frame and color_frame:
                color = np.rot90(np.asanyarray(color_frame.get_data()), rotation // 90).copy()
                cv2.imshow(window, color)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("s"):
                    camera = camera_metadata(profile, color_frame, rotation, layout)
                    camera["timestamps_ms"] = frame_timestamps(color_frame, depth_frame)
                    sample.mkdir(parents=True, exist_ok=True)
                    with tempfile.TemporaryDirectory(dir=sample) as temp:
                        staging = Path(temp) / "frame"
                        depth = np.rot90(np.asanyarray(depth_frame.get_data()), rotation // 90)
                        write_frame(staging, color, depth, camera)
                        write_json(sample / "sample.json", data)
                        staging.rename(target)
                    print(target)
                    return
            else:
                key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                return
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()


def caption(image, text):
    view = image.copy()
    cv2.rectangle(view, (0, 0), (view.shape[1], 29), (20, 20, 20), -1)
    cv2.putText(view, text, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
    return view


def calibrate(sample, output, radius):
    image = read_image(sample / "taped" / "color.png", cv2.IMREAD_COLOR)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    point = None
    window = "Calibrate shared tape color"

    def click(event, x, y, _flags, _param):
        nonlocal point
        if event == cv2.EVENT_LBUTTONDOWN:
            point = (x, y)

    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(window, click)
    try:
        while True:
            view = caption(image, "Click the center of any strip | s save | q quit")
            if point is not None:
                cv2.circle(view, point, 5, (10, 10, 10), 2)
                cv2.circle(view, point, 5, (255, 255, 255), 1)
            cv2.imshow(window, view)
            key = cv2.waitKey(30) & 0xFF
            if key == ord("s") and point is not None:
                break
            if key in (ord("q"), 27) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                return
    finally:
        cv2.destroyAllWindows()
    x, y = point
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, {"lab": lab[y, x].tolist(), "radius": radius})
    print(output)


def review_views(taped, clean, mask):
    side_lying = taped[2].get("layout") == "side-lying"
    repaired = None if clean else repair_inputs(*taped[:2], mask, side_lying=side_lying)
    input_rgb = clean[0] if clean else repaired[0]
    left = overlay(taped[0], mask)
    for class_id, name in enumerate(CLASSES, start=1):
        ys, xs = np.where(mask == class_id)
        if side_lying:
            anchor = (max(0, int(xs.min()) - 90), int(np.median(ys)))
        else:
            anchor = (int(np.median(xs)), max(42, int(ys.min()) - 3))
        cv2.putText(left, name, anchor, cv2.FONT_HERSHEY_SIMPLEX, 0.38, (12, 12, 12), 3)
        cv2.putText(left, name, anchor, cv2.FONT_HERSHEY_SIMPLEX, 0.38, BGR[class_id-1], 1)
    return left, input_rgb


def approve(sample, mask, source, method="manual", profile=None):
    with tempfile.TemporaryDirectory(dir=sample) as temp:
        staging = Path(temp)
        write_image(staging / "mask.png", mask)
        (staging / "label.txt").write_text(polygons(mask), encoding="utf-8")
        write_json(staging / "review.json", {
            "source": source, "method": method, "profile": profile,
            "mask_sha256": digest(staging / "mask.png"),
        })
        (staging / "mask.png").replace(sample / "mask.png")
        (staging / "label.txt").replace(sample / "label.txt")
        (staging / "review.json").replace(sample / "review.json")
    if method == "manual":
        print(f"Approved {sample.name} ({source})")


def review(sample, mask):
    polygons(mask)
    taped, clean = review_inputs(sample, mask)
    source = "clean" if clean else "repaired"
    left, input_rgb = review_views(taped, clean, mask)
    left = caption(left, "Taped + labels")
    window = "Review strips and model input"
    show_mask = True
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, 1280, 480)
    try:
        while True:
            right = caption(
                overlay(input_rgb, mask) if show_mask else input_rgb,
                f"{source} | m toggle labels | s approve | q quit",
            )
            cv2.imshow(window, np.hstack((left, right)))
            key = cv2.waitKey(50) & 0xFF
            if key == ord("m"):
                show_mask = not show_mask
            if key == ord("s"):
                approve(sample, mask, source)
                return
            if key in (ord("q"), 27) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                return
    finally:
        cv2.destroyAllWindows()
