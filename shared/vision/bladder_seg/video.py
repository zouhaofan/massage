"""Record aligned RGB-D clips, sample them, and review labels in batches."""

import bisect
import hashlib
import json
import shutil
import tempfile
import time
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

import cv2
import numpy as np

from . import auto_label, capture, dataset


def record(clip, subject, scene, kind, seconds, serial, rotation, layout):
    target = clip / kind
    if target.exists():
        raise ValueError(f"{target} already exists. Choose a new clip ID.")
    metadata = {"subject": subject, "scene": scene}
    other = clip / ("taped" if kind == "clean" else "clean") / "clip.json"
    if other.exists():
        prior = dataset.read_json(other)
        if any(prior[key] != value for key, value in metadata.items()):
            raise ValueError("Both recordings must have the same subject and scene.")
        if (prior["camera"]["rotation_ccw"], prior["camera"]["layout"]) != (rotation, layout):
            raise ValueError("Both recordings must have the same layout and rotation.")
    clip.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=clip) as temp:
        staging = Path(temp) / "recording"
        staging.mkdir()
        camera, timestamps = record_stream(staging, clip.name, kind, seconds, serial, rotation, layout)
        if not timestamps:
            print("No frames saved.")
            return
        dataset.write_json(staging / "clip.json", {
            **metadata, "camera": camera, "frames": timestamps,
        })
        staging.rename(target)
    print(f"{target}: {len(timestamps)} synchronized RGB-D frames.")


def record_stream(folder, clip_name, kind, seconds, serial, rotation, layout):
    pipeline, profile, align = capture.start_camera(serial)
    window = f"{clip_name} | {kind}"
    writer = None
    camera = None
    timestamps = []
    started = None
    last_frame_numbers = None
    try:
        cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
        for _ in range(20):
            pipeline.wait_for_frames()
        with ZipFile(folder / "depth.zip", "w", compression=ZIP_STORED) as archive:
            while True:
                frames = align.process(pipeline.wait_for_frames())
                depth_frame, color_frame = frames.get_depth_frame(), frames.get_color_frame()
                if not depth_frame or not color_frame:
                    continue
                color = np.rot90(np.asanyarray(color_frame.get_data()), rotation // 90).copy()
                elapsed = time.monotonic() - started if started is not None else 0
                text = (
                    f"Recording {elapsed:.1f}/{seconds:g}s | q finish"
                    if started is not None else "s start recording | q quit"
                )
                cv2.imshow(window, capture.caption(color, text))
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if started is None:
                    if key != ord("s"):
                        continue
                    size = color.shape[1], color.shape[0]
                    writer = cv2.VideoWriter(str(folder / "color.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 30, size)
                    if not writer.isOpened():
                        raise RuntimeError("Unable to record the RGB video with the MJPEG encoder.")
                    camera = capture.camera_metadata(profile, color_frame, rotation, layout)
                    started = time.monotonic()
                elif elapsed >= seconds:
                    break

                frame_numbers = (color_frame.get_frame_number(), depth_frame.get_frame_number())
                if last_frame_numbers is not None and any(
                    current <= previous for current, previous in zip(frame_numbers, last_frame_numbers)
                ):
                    continue
                depth = np.rot90(np.asanyarray(depth_frame.get_data()), rotation // 90)
                success, encoded = cv2.imencode(".png", depth, [cv2.IMWRITE_PNG_COMPRESSION, 1])
                if not success:
                    raise RuntimeError("Unable to encode an aligned depth frame.")
                archive.writestr(f"{len(timestamps):06d}.png", encoded.tobytes())
                writer.write(color)
                timestamps.append(capture.frame_timestamps(color_frame, depth_frame))
                last_frame_numbers = frame_numbers
    finally:
        if writer is not None:
            writer.release()
        pipeline.stop()
        cv2.destroyAllWindows()
    return camera, timestamps


def offsets(frames):
    start = frames[0]["color"]
    times = [frame["color"] - start for frame in frames]
    if not np.all(np.diff(times) > 0):
        raise ValueError("Recording contains non-monotonic color timestamps.")
    return times


def frame_selection(taped, clean, fps):
    times = offsets(taped)
    clean_times = offsets(clean) if clean else None
    selection = []
    previous_taped = previous_clean = -1
    for target in np.arange(0, times[-1] + 1e-6, 1000 / fps):
        taped_idx = nearest_frame(times, target)
        if taped_idx <= previous_taped:
            continue
        clean_idx = None
        if clean_times is not None:
            clean_idx = nearest_frame(clean_times, times[taped_idx])
            if clean_idx <= previous_clean or abs(clean_times[clean_idx] - times[taped_idx]) > 120:
                continue
            previous_clean = clean_idx
        selection.append((taped_idx, clean_idx))
        previous_taped = taped_idx
    return selection


def nearest_frame(times, target):
    after = bisect.bisect_left(times, target)
    if after == 0:
        return 0
    if after == len(times) or target - times[after - 1] <= times[after] - target:
        return after - 1
    return after


def write_extracted(recording, info, targets, kind):
    reader = cv2.VideoCapture(str(recording / "color.avi"))
    if not reader.isOpened():
        raise ValueError(f"Cannot open recording: {recording}")
    current = -1
    try:
        with ZipFile(recording / "depth.zip") as archive:
            for index, sample in targets:
                while current < index:
                    if not reader.grab():
                        raise ValueError(f"Missing video frame {index}: {recording}")
                    current += 1
                ok, color = reader.retrieve()
                if not ok:
                    raise ValueError(f"Cannot decode video frame {index}: {recording}")
                encoded = np.frombuffer(archive.read(f"{index:06d}.png"), dtype=np.uint8)
                depth = cv2.imdecode(encoded, cv2.IMREAD_UNCHANGED)
                if depth is None or depth.dtype != np.uint16 or depth.shape != color.shape[:2]:
                    raise ValueError(f"Invalid depth frame {index}: {recording}")
                camera = {**info["camera"], "timestamps_ms": info["frames"][index]}
                capture.write_frame(sample / kind, color, depth, camera)
    finally:
        reader.release()


def extract(clip, raw, fps, roi=None, *, taped_only=False):
    taped_file = clip / "taped" / "clip.json"
    taped = dataset.read_json(taped_file)
    clean_file = clip / "clean" / "clip.json"
    clean = dataset.read_json(clean_file) if not taped_only and clean_file.is_file() else None
    if clean is not None and any(clean[key] != taped[key] for key in ("subject", "scene", "camera")):
        raise ValueError("Clean and taped recordings must use the same subject, scene and camera settings.")
    selection = frame_selection(taped["frames"], clean["frames"] if clean else None, fps)
    if not selection:
        raise ValueError("The clip has no extractable frames.")
    raw.mkdir(parents=True, exist_ok=True)
    names = [f"{clip.name}_F{index:04d}" for index in range(1, len(selection) + 1)]
    saved = raw.parent / "label_config" / f"{clip.name}.json"
    configured = dataset.read_json(saved) if roi is None and saved.is_file() else None
    if configured is not None and configured.get("source_sha256") != dataset.digest(taped_file):
        configured = None
    if configured is not None:
        print(f"Using the saved strip reference for {clip.name}.", flush=True)
    existing = extracted_folders(raw, clip.name)
    if existing:
        verify_extraction(existing, names, selection, taped, clean, taped_only=taped_only)
        reference = configured or infer_clip_reference(existing, roi)
        training_only = taped_only or bool(reference and reference.get("training_only"))
        profile = reference_profile(reference)
        if profile and any(needs_profile(sample, profile) for sample in existing):
            reannotate(raw, clip.name, roi if reference is None else None, reference, training_only,
                       preserve_manual=True)
        else:
            results = annotate(existing, roi, reference, training_only=training_only)
            report_annotations(raw, clip.name, results)
        return
    with tempfile.TemporaryDirectory(dir=raw) as temp:
        stage = Path(temp)
        for name, (taped_idx, clean_idx) in zip(names, selection):
            sample = stage / name
            sample.mkdir()
            dataset.write_json(sample / "sample.json", {
                "subject": taped["subject"], "scene": taped["scene"], "clip": clip.name,
                "taped_frame": taped_idx, "clean_frame": clean_idx,
            })
        taped_targets = [(pair[0], stage / name) for name, pair in zip(names, selection)]
        write_extracted(clip / "taped", taped, taped_targets, "taped")
        if clean is not None:
            clean_targets = [(pair[1], stage / name) for name, pair in zip(names, selection)]
            write_extracted(clip / "clean", clean, clean_targets, "clean")
        staged_samples = [stage / name for name in names]
        reference = configured or infer_clip_reference(staged_samples, roi)
        annotations = annotate(staged_samples, roi, reference,
                               training_only=taped_only or bool(reference and reference.get("training_only")))
        for name in names:
            (stage / name).rename(raw / name)
    print(f"Extracted {len(names)} samples at up to {fps:g} fps. First sample: {names[0]}")
    report_annotations(raw, clip.name, annotations)


def verify_extraction(existing, names, selection, taped, clean, *, taped_only=False):
    if {sample.name for sample in existing} != set(names):
        raise ValueError("This clip already has a different frame selection; use a different work directory.")
    for (taped_idx, clean_idx), name in zip(selection, names):
        sample = existing[0].parent / name
        meta = dataset.read_json(sample / "sample.json")
        for kind, info, index in (("taped", taped, taped_idx), ("clean", clean, clean_idx)):
            if taped_only and kind == "clean":
                continue
            if index != meta.get(f"{kind}_frame"):
                raise ValueError("This clip already has a different frame selection; use a different work directory.")
            if index is not None:
                camera = dataset.read_json(sample / kind / "camera.json")
                if camera != {**info["camera"], "timestamps_ms": info["frames"][index]}:
                    raise ValueError(f"{sample.name} came from a different recording.")


def extracted_folders(raw, clip):
    prefix = f"{clip}_F"
    return sorted(
        (path for path in raw.glob(f"{prefix}*") if path.is_dir() and path.name[len(prefix):].isdigit()),
        key=lambda path: int(path.name[len(prefix):]),
    )


def infer_clip_reference(samples, roi):
    candidates = []
    for index in np.linspace(0, len(samples) - 1, num=min(21, len(samples)), dtype=int):
        folder = samples[index] / "taped"
        color = dataset.read_image(folder / "color.png", cv2.IMREAD_COLOR)
        side_lying = dataset.read_json(folder / "camera.json").get("layout") == "side-lying"
        try:
            mask = auto_label.detect(color, side_lying, roi)
        except ValueError:
            continue
        candidate = auto_label.reference_candidate(color, mask, side_lying)
        if candidate is not None:
            candidates.append(candidate)
    if not candidates:
        return None
    agreeing = [sum(auto_label.reference_agreement(candidate, other) for other in candidates)
                for candidate in candidates]
    best = max(range(len(candidates)), key=lambda index: (agreeing[index], candidates[index][0]))
    if agreeing[best] < 2:
        return None
    return candidates[best][2]


def reference_profile(reference):
    if reference is None:
        return None
    return hashlib.sha256(json.dumps(reference, sort_keys=True).encode()).hexdigest()


def needs_profile(sample, profile):
    file = sample / "review.json"
    if not file.is_file():
        return False
    saved = dataset.read_json(file)
    return saved.get("method") == "automatic" and saved.get("profile") != profile


def extracted_samples(raw, clip):
    if not raw.is_dir():
        raise ValueError("Run seg extract first.")
    samples = [
        sample for sample in extracted_folders(raw, clip)
        if (sample / "sample.json").is_file()
        and dataset.read_json(sample / "sample.json").get("clip") == clip
    ]
    if not samples:
        raise ValueError("No extracted frames for this clip. Run seg extract first.")
    return samples


def annotate(samples, roi, reference=None, output=None, training_only=False, preserve_manual=False):
    results = []
    profile = reference_profile(reference)
    for sample in samples:
        entry = {"sample": sample.name}
        if (output is None or preserve_manual) and (sample / "review.json").is_file():
            saved = dataset.read_json(sample / "review.json")
            if output is None or saved.get("method") != "automatic":
                results.append({**entry, "status": "labeled", "source": saved["source"], "preserved": True})
                continue
        try:
            color, _, camera = dataset.read_frame(sample / "taped")
            side_lying = camera.get("layout") == "side-lying"
            mask = (
                auto_label.guided_detect(color, side_lying, reference)
                if reference is not None else auto_label.detect(color, side_lying, roi)
            )
            taped, clean = dataset.review_inputs(sample, mask, use_clean=not training_only)
            source = "repaired"
            if training_only:
                entry["clean_issue"] = "Use same-frame repair for this clip."
            elif clean is not None:
                if auto_label.has_clean_reference(taped[0], clean[0], mask, side_lying):
                    source = "clean"
                else:
                    entry["clean_issue"] = "Tape still visible or back shifted; use same-frame repair."
            destination = sample if output is None else output / sample.name
            destination.mkdir(exist_ok=True)
            capture.approve(destination, mask, source, method="automatic", profile=profile)
            results.append({**entry, "status": "labeled", "source": source})
        except ValueError as error:
            results.append({**entry, "status": "skipped", "reason": str(error)})
    return results


def reannotate(raw, clip, roi, reference, training_only, preserve_manual=False):
    samples = extracted_samples(raw, clip)
    if roi is not None and reference is not None:
        raise ValueError("Choose either --roi or --reference.")
    reports = raw.parent / "annotations"
    backups = reports / "backups"
    backups.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=reports, prefix=f".{clip}-") as temporary:
        staging = Path(temporary)
        results = annotate(samples, roi, reference, staging, training_only, preserve_manual)
        if not any(item["status"] == "labeled" for item in results):
            raise ValueError("The new pass recognized no frames. Existing labels are intact.")
        files = ("mask.png", "label.txt", "review.json")
        backup = Path(tempfile.mkdtemp(dir=backups, prefix=f"{clip}-"))
        prior_report = reports / f"{clip}.json"
        if prior_report.is_file():
            shutil.copy2(prior_report, backup / prior_report.name)
        for sample in samples:
            for name in files:
                current = sample / name
                if current.is_file():
                    folder = backup / sample.name
                    folder.mkdir(exist_ok=True)
                    shutil.copy2(current, folder / name)
        print(f"Previous annotations backed up: {backup}")
        for sample, result in zip(samples, results):
            if result.get("preserved"):
                continue
            generated = staging / sample.name
            for name in files:
                new = generated / name
                old = sample / name
                if new.is_file():
                    new.replace(old)
                else:
                    old.unlink(missing_ok=True)
        report_annotations(raw, clip, results)


def report_annotations(raw, clip, results):
    report = raw.parent / "annotations" / f"{clip}.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    dataset.write_json(report, results)
    labeled = [item for item in results if item["status"] == "labeled"]
    clean_count = sum(item["source"] == "clean" for item in labeled)
    print(f"Auto labels: {len(labeled)}/{len(results)}. "
          f"Captured clean: {clean_count}; same-frame repair: {len(labeled) - clean_count}. Report: {report}")


def batch_review(raw, clip, palette, roi):
    samples = extracted_samples(raw, clip)
    candidates = []
    for sample in samples:
        if (sample / "review.json").is_file():
            continue
        try:
            color, _, camera = dataset.read_frame(sample / "taped")
            mask = dataset.strip_mask(color, palette, roi, side_lying=camera.get("layout") == "side-lying")
            dataset.polygons(mask)
        except (ValueError, KeyError) as error:
            print(f"Skipped {sample.name}: {error}")
            continue
        candidates.append((sample, mask))
    if not candidates:
        print("No pending masks to review.")
        return

    title = f"Batch review | {clip}"
    width, height, banner, page_size = 600, 222, 30, 6
    excluded = set()
    page = []
    cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)

    def toggle(event, x, y, _flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN and y >= banner:
            cell = ((y - banner) // height) * 2 + x // width
            if cell < len(page):
                excluded.symmetric_difference_update({cell})

    cv2.setMouseCallback(title, toggle)
    try:
        for first in range(0, len(candidates), page_size):
            page = candidates[first:first + page_size]
            excluded.clear()
            tiles, sources = [], []
            for sample, mask in page:
                taped, clean = dataset.review_inputs(sample, mask)
                left, model_rgb = capture.review_views(taped, clean, mask)
                source = "clean" if clean else "repaired"
                view = np.hstack((left, dataset.overlay(model_rgb, mask)))
                scale = min((width - 6) / view.shape[1], (height - 31) / view.shape[0])
                view = cv2.resize(view, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                tiles.append(capture.caption(cv2.copyMakeBorder(
                    view, 25, 0, 0, width - 6 - view.shape[1],
                    cv2.BORDER_CONSTANT, value=(18, 18, 18),
                ), f"{sample.name} | taped / {source}"))
                sources.append(source)
            while True:
                board = np.zeros((banner + 3 * height, 2 * width, 3), dtype=np.uint8)
                board = capture.caption(board, f"{first + 1}-{first + len(page)} / {len(candidates)} | click skip | s approve | n next | q quit")
                for i, tile in enumerate(tiles):
                    x, y = i % 2 * width, banner + i // 2 * height
                    board[y:y + tile.shape[0], x:x + tile.shape[1]] = tile
                    if i in excluded:
                        cv2.rectangle(board, (x + 1, y + 1), (x + width - 8, y + height - 8), (0, 0, 255), 3)
                        cv2.putText(board, "SKIP", (x + width - 65, y + 20), cv2.FONT_HERSHEY_SIMPLEX,
                                    0.6, (0, 0, 255), 2)
                cv2.imshow(title, board)
                key = cv2.waitKey(50) & 0xFF
                if key == ord("s"):
                    for i, (sample, mask) in enumerate(page):
                        if i not in excluded:
                            capture.approve(sample, mask, sources[i])
                    break
                if key == ord("n"):
                    break
                if key in (ord("q"), 27) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                    return
    finally:
        cv2.destroyAllWindows()
