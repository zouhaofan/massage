"""Find four parallel tape strips without a manually sampled color."""

from itertools import combinations

import cv2
import numpy as np

from .dataset import DISPLAY_ORDER


def oriented(image, side_lying):
    return np.swapaxes(image, 0, 1) if side_lying else image


def tape_components(response, lab, cutoff):
    binary = (response >= cutoff).astype(np.uint8)
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((13, 3), np.uint8))
    _, labels, stats, centers = cv2.connectedComponentsWithStats(closed)
    bands = []
    min_length = max(28, round(response.shape[0] * 0.22))
    for index, (x, y, width, length, area) in enumerate(stats[1:], start=1):
        thickness = area / length
        if not (length >= min_length and length >= 2.8 * width and 0.9 <= thickness <= 16):
            continue
        box = np.s_[y:y+length, x:x+width]
        shape = labels[box] == index
        support = shape & (binary[box] != 0)
        if support.sum() < 0.55 * area:
            continue
        color = np.median(lab[box][support], axis=0)
        strength = float(np.median(response[box][support]))
        bands.append((y, length, centers[index, 0], thickness, color, strength, index))
    bands.sort(key=lambda band: band[1] * min(band[5], 45.0), reverse=True)
    return labels, sorted(bands[:14], key=lambda band: band[2])


def plausible_groups(bands):
    for group in combinations(bands, 4):
        starts, lengths, positions, widths, colors, strengths, ids = zip(*group)
        common = min(y + length for y, length in zip(starts, lengths)) - max(starts)
        median_length = np.median(lengths)
        gaps = np.diff(positions)
        if common < 0.62 * median_length or min(gaps) < max(5, 1.6 * np.median(widths)):
            continue
        if max(gaps) > 4 * min(gaps):
            continue
        colors = np.asarray(colors)
        variation = np.linalg.norm(colors - np.median(colors, axis=0), axis=1).max()
        if variation > 32:
            continue
        score = common * (1 + min(np.median(strengths), 60) / 100) * (1 - variation / 125)
        yield score, np.asarray(positions), ids


def detect(color, side_lying, roi=None):
    """Return one indexed mask only when four strips have a unique geometry."""
    height, width = color.shape[:2]
    x, y, w, h = roi or (0, 0, width, height)
    if not (0 <= x < x + w <= width and 0 <= y < y + h <= height):
        raise ValueError("ROI is outside the image.")
    lab = cv2.cvtColor(oriented(color[y:y+h, x:x+w], side_lying), cv2.COLOR_BGR2LAB)
    kernel = np.ones((1, 21), np.uint8)
    proposals = []
    for channel in cv2.split(lab):
        for operation in (cv2.MORPH_BLACKHAT, cv2.MORPH_TOPHAT):
            response = cv2.morphologyEx(channel, operation, kernel)
            for cutoff in (12, 20, 32):
                labels, bands = tape_components(response, lab, cutoff)
                for score, positions, ids in plausible_groups(bands):
                    proposals.append((score, positions, ids, labels))
    if not proposals:
        raise ValueError("Could not find four parallel strips with consistent color and overlap.")
    proposals.sort(key=lambda item: item[0], reverse=True)
    best_score, positions, ids, labels = proposals[0]
    for score, alternate, _, _ in proposals[1:]:
        if score < 0.92 * best_score:
            break
        if np.max(np.abs(alternate - positions)) > 6:
            raise ValueError("Several groups of four strips fit the image.")
    result = np.zeros((height, width), dtype=np.uint8)
    crop = oriented(result[y:y+h, x:x+w], side_lying)
    for class_id, band in zip(DISPLAY_ORDER, ids):
        crop[labels == band] = class_id + 1
    return result


def has_clean_reference(taped, clean, mask, side_lying):
    """Reject copied tape and substantial changes around the annotated back."""
    tape_lab, clean_lab = [
        cv2.cvtColor(oriented(image, side_lying), cv2.COLOR_BGR2LAB)
        for image in (taped, clean)
    ]
    mask = oriented(mask, side_lying)
    kernel = np.ones((1, 19), np.uint8)
    for tape_channel, clean_channel in zip(cv2.split(tape_lab), cv2.split(clean_lab)):
        for operation in (cv2.MORPH_BLACKHAT, cv2.MORPH_TOPHAT):
            tape_response = cv2.morphologyEx(tape_channel, operation, kernel)
            clean_response = cv2.morphologyEx(clean_channel, operation, kernel)
            nearby_clean = cv2.dilate(clean_response, np.ones((3, 5), np.uint8))
            for class_id in range(1, 5):
                pixels = mask == class_id
                strength = np.median(tape_response[pixels])
                if strength >= 12 and np.median(nearby_clean[pixels]) >= 0.6 * strength:
                    return False
    strips = (mask > 0).astype(np.uint8)
    region = (cv2.dilate(strips, np.ones((13, 31), np.uint8)) > 0) & (
        cv2.dilate(strips, np.ones((11, 13), np.uint8)) == 0
    )
    if not np.any(region):
        return False
    before, after = [cv2.GaussianBlur(image, (9, 9), 0).astype(np.float32) for image in (tape_lab, clean_lab)]
    difference = after[region] - before[region]
    spatial_change = np.linalg.norm(difference - np.median(difference, axis=0), axis=1)
    return np.percentile(spatial_change, 90) <= 23


def guided_detect(color, side_lying, reference):
    """Trace each strip near the clip reference using local, lower-contrast evidence."""
    view = color if side_lying else np.swapaxes(color, 0, 1)
    best = None
    for guide in (reference, *reference.get("alternates", [])):
        try:
            mask, score = trace_guided(view, guide)
        except ValueError as error:
            failure = error
            continue
        if best is None or score > best[1]:
            best = mask, score
    if best is None:
        raise failure
    mask = best[0]
    return mask if side_lying else mask.T.copy()


def trace_guided(view, reference):
    channel = reference.get("channel", "gray")
    if channel == "gray":
        signal_image = cv2.cvtColor(view, cv2.COLOR_BGR2GRAY)
    elif channel == "lab_b":
        signal_image = cv2.cvtColor(view, cv2.COLOR_BGR2LAB)[:, :, 2]
    else:
        raise ValueError(f"Unknown clip reference channel: {channel}")
    min_contrast = reference.get("min_contrast", 8)
    if not 0 < min_contrast <= 255:
        raise ValueError("Clip reference contrast must be between 0 and 255.")
    signal_image = signal_image.astype(np.float32)
    if reference.get("polarity", "dark") == "light":
        signal_image = 255 - signal_image
    height, width = signal_image.shape
    if tuple(reference["image_size"]) != (width, height):
        raise ValueError("The clip reference does not match the saved frame size.")
    guides = reference["strips"]
    if len(guides) != 4:
        raise ValueError("The clip reference must define four ordered strips.")
    ridge = np.zeros_like(signal_image)
    ridge[4:-4] = np.maximum(0, np.minimum(signal_image[:-8], signal_image[8:]) - signal_image[4:-4])
    smooth = cv2.GaussianBlur(ridge, (11, 1), 0)
    strips = [np.asarray(points, dtype=np.int32) for points in guides]
    columns = np.arange(width)
    centers = np.asarray([
        np.interp(columns, anchors[:, 0], anchors[:, 1])
        for anchors in strips
    ])
    common = np.arange(max(points[0, 0] for points in strips) + 35,
                       min(points[-1, 0] for points in strips) - 25)
    if not len(common) or common.min() < 0 or common.max() >= width:
        raise ValueError("The clip reference needs a shared visible section.")
    shifts = np.arange(-40, 41)
    central = np.rint(centers[:, common]).astype(int)
    scan_rows = np.clip(central[:, :, None] + shifts, 0, height - 1)
    nearby = cv2.dilate(smooth, np.ones((7, 1), dtype=np.uint8))
    line_scores = np.minimum(nearby[scan_rows, common[None, :, None]], 48).mean(axis=1)
    shift_scores = line_scores.mean(axis=0) + 0.3 * line_scores.min(axis=0)
    centers += shifts[np.argmax(shift_scores - 0.13 * np.abs(shifts))]
    radius = 10
    offsets = np.arange(-radius, radius + 1)
    mask = np.zeros(signal_image.shape, dtype=np.uint8)
    strengths = []
    for index, (name, anchors) in enumerate(zip(DISPLAY_ORDER, strips)):
        if anchors[0, 0] < 0 or anchors[-1, 0] >= width:
            raise ValueError("The clip reference extends outside the image.")
        xs = np.arange(anchors[0, 0], anchors[-1, 0] + 1)
        center = np.rint(centers[index, xs]).astype(np.int32)
        rows = center[:, None] + offsets
        if rows.min() < 0 or rows.max() >= height:
            raise ValueError("The clip reference extends outside the image.")
        evidence = smooth[rows, xs[:, None]]
        score = np.minimum(evidence, 44) - 0.9 * np.abs(offsets)
        if index:
            score[rows < (centers[index - 1, xs, None] + center[:, None]) / 2 + 2] = -10000
        if index < len(strips) - 1:
            score[rows > (centers[index + 1, xs, None] + center[:, None]) / 2 - 2] = -10000
        path = smooth_path(score)
        ys = rows[np.arange(len(xs)), path]
        signal = ridge[ys, xs]
        supported = signal >= min_contrast
        if np.mean(supported) < 0.50:
            raise ValueError("One of the four guided strips has too little visible evidence.")
        # Draw up to the visible ends. Smooth bridging preserves short glare gaps.
        hits = np.flatnonzero(supported)
        interior = slice(hits[0], hits[-1] + 1)
        strengths.append(float(np.minimum(signal[supported], 35).sum()))
        strip = np.zeros_like(mask)
        pixels = np.column_stack((xs[interior], ys[interior]))
        cv2.polylines(strip, [pixels], False, name + 1, 2, cv2.LINE_8)
        if np.any((strip != 0) & (mask != 0)):
            raise ValueError("Two guided strips overlap.")
        mask[strip != 0] = name + 1
    return mask, sum(strengths) + min(strengths)


def smooth_path(score):
    """Find a high-contrast path with a slope of at most two pixels per column."""
    length, positions = score.shape
    moves = np.arange(-2, 3)
    neighbors = np.arange(positions)[None, :] + moves[:, None]
    valid = (neighbors >= 0) & (neighbors < positions)
    neighbors = np.clip(neighbors, 0, positions - 1)
    penalty = np.where(valid, 3 * np.abs(moves[:, None]), np.inf)
    previous = score[0]
    back = np.empty((length, positions), dtype=np.int16)
    columns = np.arange(positions)
    for i in range(1, length):
        choices = previous[neighbors] - penalty
        move = np.argmax(choices, axis=0)
        back[i] = neighbors[move, columns]
        previous = score[i] + choices[move, columns]
    path = np.empty(length, dtype=np.int32)
    path[-1] = np.argmax(previous)
    for i in range(length - 1, 0, -1):
        path[i - 1] = back[i, path[i]]
    return path


def reference_candidate(color, mask, side_lying):
    """Estimate a clip reference from four reliably detected narrow bands."""
    view = color if side_lying else np.swapaxes(color, 0, 1)
    ordered_mask = mask if side_lying else mask.T
    gray = cv2.cvtColor(view, cv2.COLOR_BGR2GRAY).astype(np.float32)
    height, width = gray.shape
    strips, strengths = [], []
    for class_id in DISPLAY_ORDER:
        band = ordered_mask == class_id + 1
        counts = band.sum(axis=0)
        xs = np.flatnonzero(counts)
        if len(xs) < 70 or np.percentile(counts[xs], 85) > 10:
            return None
        ys = np.asarray([np.median(np.flatnonzero(band[:, x])) for x in xs])
        points = np.linspace(xs[0], xs[-1], 12).round().astype(int)
        centers = np.rint(np.interp(points, xs, ys)).astype(int)
        if np.max(np.abs(np.diff(centers))) > 16:
            return None
        rows = np.rint(ys).astype(int).clip(5, height - 6)
        strengths.append(float(np.median((gray[rows - 5, xs] + gray[rows + 5, xs]) / 2 - gray[rows, xs])))
        strips.append(np.column_stack((points, centers)).tolist())
    polarity = "dark" if min(strengths) >= 10 else "light" if max(strengths) <= -10 else None
    if polarity is None:
        return None
    first = max(strip[0][0] for strip in strips)
    last = min(strip[-1][0] for strip in strips)
    if last - first < 72:
        return None
    center_x = (first + last) // 2
    positions = [np.interp(center_x, np.asarray(strip)[:, 0], np.asarray(strip)[:, 1]) for strip in strips]
    if min(np.diff(positions)) < 9:
        return None
    reference = {"image_size": [width, height], "polarity": polarity, "strips": strips}
    score = (last - first) * min(abs(strength) for strength in strengths)
    return score, center_x, reference


def reference_agreement(first, second):
    _, first_x, first_ref = first
    _, second_x, second_ref = second
    if first_ref["polarity"] != second_ref["polarity"] or abs(first_x - second_x) > 60:
        return False
    center = (first_x + second_x) / 2
    offsets = []
    for a, b in zip(first_ref["strips"], second_ref["strips"]):
        a, b = np.asarray(a), np.asarray(b)
        offsets.append(np.interp(center, a[:, 0], a[:, 1]) - np.interp(center, b[:, 0], b[:, 1]))
    return np.ptp(offsets) <= 16 and abs(np.median(offsets)) <= 36
