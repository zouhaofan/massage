"""Detect doctor-placed strips and measure their distances to the back lines."""

from functools import lru_cache

import cv2
import numpy as np
import pyrealsense2 as rs


class CumulativeErrorAverage:
    """Publish each line's cumulative mean of valid frame means every five seconds."""

    def __init__(self, line_count, on_publish=None):
        self.deadline = None
        self.elapsed_seconds = 0
        self.on_publish = on_publish
        self.published = (None,) * line_count
        self.sums = [0.0] * line_count
        self.counts = [0] * line_count

    def update(self, now, errors):
        if self.deadline is None and any(error is not None for error in errors):
            self.deadline = now + 5.0

        # A frame acquired after a deadline belongs to the next interval.
        while self.deadline is not None and now > self.deadline:
            self._publish()

        for idx, error in enumerate(errors):
            if error is not None:
                self.sums[idx] += error[0]
                self.counts[idx] += 1

        if self.deadline is not None and now >= self.deadline:
            self._publish()
        return self.published

    def _publish(self):
        self.published = tuple(
            total / count if count else None
            for total, count in zip(self.sums, self.counts)
        )
        self.elapsed_seconds += 5
        self.deadline += 5.0
        if self.on_publish is not None:
            self.on_publish(self.elapsed_seconds, self.published)


class BackLabelDetector:
    """Find contrasting strips around the detected back, without user input."""

    def __init__(self):
        self.shape_kernel = np.ones((3, 3), dtype=np.uint8)
        self.ring_kernel = np.ones((9, 9), dtype=np.uint8)

    def update(self, image, lines):
        if not lines:
            return []
        lines = np.asarray(lines, dtype=np.float64)
        direction = lines[0, 1] - lines[0, 0]
        length = float(np.linalg.norm(direction))
        if length < 24:
            return []
        direction /= length
        padding = max(30, round(length * 0.3))
        height, width = image.shape[:2]
        left, top = np.maximum(np.floor(lines.min(axis=(0, 1))).astype(int) - padding, 0)
        right, bottom = np.minimum(np.ceil(lines.max(axis=(0, 1))).astype(int) + padding, (width, height))
        if right - left < 24 or bottom - top < 24:
            return []

        crop = image[top:bottom, left:right]
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
        origin = np.array([left, top])
        candidates = []
        for mask in self._color_masks(hsv):
            candidates.extend(self._find_strips(mask, lab, direction, length, origin))

        # Hue ranges overlap. Count a strip found in two ranges only once.
        unique = []
        for candidate in sorted(candidates, key=lambda candidate: candidate[0], reverse=True):
            _, center, thickness, _ = candidate
            if all(np.linalg.norm(center - prior[1]) > max(5.0, thickness) for prior in unique):
                unique.append(candidate)
        return [self._sample_centerline(candidate[3]) for candidate in unique]

    @staticmethod
    def _color_masks(hsv):
        hue, saturation, value = cv2.split(hsv)
        circular_hue = hue.astype(np.int16)
        colorful = (saturation >= 70) & (value >= 60)
        for center in range(0, 180, 15):
            distance = np.abs(circular_hue - center)
            yield (colorful & (np.minimum(distance, 180 - distance) <= 12)).astype(np.uint8)
        yield ((saturation <= 70) & (value >= 165)).astype(np.uint8)
        yield (value <= 75).astype(np.uint8)

    def _find_strips(self, mask, lab, direction, line_length, origin):
        if cv2.countNonZero(mask) < 45:
            return
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.shape_kernel)
        count, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
        height, width = mask.shape
        for idx in range(1, count):
            x, y, w, h, area = stats[idx]
            if area < 45 or area > mask.size * 0.18 or max(w, h) < 24:
                continue
            if x == 0 or y == 0 or x + w == width or y + h == height:
                continue

            rows, cols = np.where(labels[y:y + h, x:x + w] == idx)
            pixels = np.column_stack((cols + x, rows + y)).astype(np.float32)
            rect = cv2.minAreaRect(pixels)
            length, thickness = sorted(rect[1], reverse=True)
            if length < max(24.0, line_length * 0.10) or thickness < 2.0 or length < 3 * thickness:
                continue
            fill = min(1.0, area / ((length + 1) * (thickness + 1)))
            if fill < 0.60:
                continue

            _, axes = cv2.PCACompute(pixels, mean=None)
            alignment = abs(float(axes[0] @ direction))
            if alignment < 0.75:
                continue

            patch = np.s_[max(0, y - 4):y + h + 4, max(0, x - 4):x + w + 4]
            component = (labels[patch] == idx).astype(np.uint8)
            ring = cv2.dilate(component, self.ring_kernel).astype(bool) & ~component.astype(bool)
            colors = lab[patch]
            contrast = np.linalg.norm(np.mean(colors[component != 0], axis=0) - np.mean(colors[ring], axis=0))
            if contrast < 18:
                continue

            center = centers[idx] + origin
            score = contrast * fill * alignment * np.sqrt(length)
            yield score, center, thickness, pixels + origin

    @staticmethod
    def _sample_centerline(pixels):
        pixels = pixels.astype(np.float32)
        center, axes = cv2.PCACompute(pixels, mean=None)
        distances = (pixels - center) @ axes[0]
        bins = np.linspace(distances.min(), distances.max(), 11)
        groups = np.clip(np.searchsorted(bins, distances, side="right") - 1, 0, 9)
        samples = []
        for idx in range(10):
            band = pixels[groups == idx]
            if len(band):
                samples.append(np.median(band, axis=0))
        return np.asarray(samples)


def match_label_strips(lines, strips):
    """Pair strips and detections in lateral order, using each strip once."""
    if not lines or not strips:
        return (None,) * len(lines)

    segments = np.asarray(lines, dtype=np.float64)
    direction = segments[0, 1] - segments[0, 0]
    length = float(np.linalg.norm(direction))
    if length == 0.0:
        return (None,) * len(lines)
    tangent = direction / length
    lateral = np.array([-tangent[1], tangent[0]])
    line_offsets = segments.mean(axis=1) @ lateral
    strip_offsets = np.asarray([np.median(strip @ lateral) for strip in strips])
    line_order = np.argsort(line_offsets)
    strip_order = np.argsort(strip_offsets)
    spacing = np.diff(line_offsets[line_order])
    max_gap = max(20.0, float(np.median(spacing)) * 2) if len(spacing) else 30.0
    if len(strips) == len(lines):
        matched = [None] * len(lines)
        for line_idx, strip_idx in zip(line_order, strip_order):
            matched[line_idx] = strips[strip_idx]
        return tuple(matched)

    @lru_cache(maxsize=None)
    def assign(line_pos, strip_pos):
        if line_pos >= len(lines) or strip_pos >= len(strips):
            return 0, 0.0, ()
        line_idx, strip_idx = line_order[line_pos], strip_order[strip_pos]
        options = [assign(line_pos + 1, strip_pos), assign(line_pos, strip_pos + 1)]
        distance = abs(line_offsets[line_idx] - strip_offsets[strip_idx])
        segment_extent = np.sort(segments[line_idx] @ tangent)
        strip_extent = strips[strip_idx] @ tangent
        overlaps = strip_extent.max() >= segment_extent[0] and strip_extent.min() <= segment_extent[1]
        if distance <= max_gap and overlaps:
            count, cost, pairs = assign(line_pos + 1, strip_pos + 1)
            options.append((count + 1, cost + distance, ((line_idx, strip_idx), *pairs)))
        return max(options, key=lambda option: (option[0], -option[1]))

    _, _, pairs = assign(0, 0)
    matched = [None] * len(lines)
    for line_idx, strip_idx in pairs:
        matched[line_idx] = strips[strip_idx]
    return tuple(matched)


def measure_label_error_cm(detector, depth_frame, label_points, detected_line):
    """Return mean and maximum 3D distance to the detected segment."""
    if depth_frame is None or label_points is None or not len(label_points):
        return None

    start, end = np.asarray(detected_line, dtype=np.float64)
    direction = end - start
    length_squared = float(direction @ direction)
    if length_squared <= 0.0:
        return None
    fractions = np.clip((label_points - start) @ direction / length_squared, 0.0, 1.0)
    nearest_pixels = start + fractions[:, None] * direction

    def point_3d(pixel):
        u, v = map(float, pixel)
        depth_m = detector.get_stable_depth(depth_frame, u, v)
        if not np.isfinite(depth_m) or depth_m <= 0.1:
            return None
        return rs.rs2_deproject_pixel_to_point(detector.intrinsics, [u, v], depth_m)

    distances_cm = []
    for label_pixel, detected_pixel in zip(label_points, nearest_pixels):
        label_3d = point_3d(label_pixel)
        detected_3d = point_3d(detected_pixel)
        if label_3d is not None and detected_3d is not None:
            distance = float(np.linalg.norm(np.subtract(label_3d, detected_3d)) * 100.0)
            if np.isfinite(distance):
                distances_cm.append(distance)

    if len(distances_cm) * 2 < len(label_points):
        return None
    return float(np.mean(distances_cm)), max(distances_cm)
