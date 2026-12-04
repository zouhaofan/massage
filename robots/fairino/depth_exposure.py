"""Session-scoped RealSense depth metering for tracked image regions."""

import math
import sys

import numpy as np
import pyrealsense2 as rs


class DepthExposure:
    def __init__(self, sensor, color_profile, depth_profile):
        self.sensor = sensor
        self.original = sensor.get_region_of_interest()
        self.color_intrinsics = color_profile.get_intrinsics()
        self.depth_intrinsics = depth_profile.get_intrinsics()
        self.color_to_depth = color_profile.get_extrinsics_to(depth_profile)
        self.current = None
        self.reference_depth = 1.0
        self.next_update = 0.0
        self.last_seen = 0.0
        self.settle_until = 0.0
        self.enabled = True

    @classmethod
    def from_profile(cls, profile):
        try:
            sensor = profile.get_device().first_depth_sensor()
            if not sensor.is_roi_sensor() or not sensor.get_option(rs.option.enable_auto_exposure):
                return None
            color = profile.get_stream(rs.stream.color).as_video_stream_profile()
            depth = profile.get_stream(rs.stream.depth).as_video_stream_profile()
            return cls(sensor.as_roi_sensor(), color, depth)
        except RuntimeError as exc:
            print(f"[RealSense] 无法启用自适应测光: {exc}", file=sys.stderr)
            return None

    def settling(self, now):
        return now < self.settle_until

    def update(self, pixels, depths, now):
        if not self.enabled:
            return
        width, height = self.color_intrinsics.width, self.color_intrinsics.height
        points = [(float(x), float(y)) for x, y in pixels if 0 <= x < width and 0 <= y < height]
        if len(points) < 2:
            self.target_lost(now)
            return
        self.last_seen = now
        if now < self.next_update:
            return
        self.next_update = now + 0.5

        valid = [d for d in depths if d is not None and math.isfinite(d) and d > 0.1]
        if valid:
            self.reference_depth = float(np.median(valid))

        projected = []
        for pixel in points:
            point = rs.rs2_deproject_pixel_to_point(self.color_intrinsics, list(pixel), self.reference_depth)
            depth_point = rs.rs2_transform_point_to_point(self.color_to_depth, point)
            if depth_point[2] > 0:
                projected.append(rs.rs2_project_point_to_pixel(self.depth_intrinsics, depth_point))
        if len(projected) < 2:
            return

        xs, ys = zip(*projected)
        x0 = max(0, math.floor(min(xs)) - 12)
        y0 = max(0, math.floor(min(ys)) - 20)
        x1 = min(self.depth_intrinsics.width - 1, math.ceil(max(xs)) + 12)
        y1 = min(self.depth_intrinsics.height - 1, math.ceil(max(ys)) + 20)
        bounds = (x0, y0, x1, y1)
        if x1 - x0 < 20 or y1 - y0 < 20:
            return
        if self.current is not None and max(abs(a - b) for a, b in zip(bounds, self.current)) < 10:
            return

        region = rs.region_of_interest()
        region.min_x, region.min_y, region.max_x, region.max_y = bounds
        try:
            self.sensor.set_region_of_interest(region)
        except RuntimeError as exc:
            self.enabled = False
            print(f"[RealSense] 无法更新测光区域: {exc}", file=sys.stderr)
            return
        self.current = bounds
        self.settle_until = now + 0.35

    def target_lost(self, now):
        if self.enabled and now - self.last_seen >= 1.0:
            self.restore()

    def restore(self):
        if self.current is None:
            return
        try:
            self.sensor.set_region_of_interest(self.original)
        except RuntimeError as exc:
            self.enabled = False
            print(f"[RealSense] 无法恢复原测光区域: {exc}", file=sys.stderr)
            return
        self.current = None
        self.reference_depth = 1.0
        self.settle_until = 0.0


def meter_back(exposure, visual_status, analysis, now):
    if exposure is None:
        return False
    if visual_status in ("warming", "stable"):
        exposure.update(analysis["back_sample_pixels"], analysis["back_sample_depths"], now)
    elif visual_status == "search":
        exposure.target_lost(now)
    return exposure.settling(now)
