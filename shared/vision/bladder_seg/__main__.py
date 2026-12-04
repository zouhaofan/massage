"""Run from the repository root with env/.venv/bin/python -m shared.vision.bladder_seg."""

import argparse
import math
from pathlib import Path

from . import capture, dataset, model, video


def probability(value):
    number = float(value)
    if not 0 < number <= 1:
        raise argparse.ArgumentTypeError("Expected 0 < value <= 1.")
    return number


def positive(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("Expected a finite, positive number.")
    return number


def sampling_fps(value):
    number = positive(value)
    if number > 30:
        raise argparse.ArgumentTypeError("Sampling must not exceed the camera's 30 fps.")
    return number


def capture_options(parser, default_kind=None):
    parser.add_argument("--subject", required=True, type=dataset.identifier)
    parser.add_argument("--scene", required=True, choices=("bare", "clothed"))
    parser.add_argument("--kind", required=default_kind is None, default=default_kind,
                        choices=("taped", "clean"), help="Recording type (record defaults to taped)")
    parser.add_argument("--serial")
    parser.add_argument("--rotation", type=int, choices=(0, 90, 180, 270), default=0,
                        help="Counterclockwise image rotation")
    parser.add_argument("--layout", choices=("side-lying", "upright"), default="side-lying",
                        help="Strip orientation in the saved preview (default: side-lying)")


def main():
    parser = argparse.ArgumentParser(description="Bladder meridian RGB-D capture and segmentation")
    root = Path(__file__).resolve().parents[3]
    parser.add_argument("--work", type=Path, default=root / "bladder_seg_work")
    commands = parser.add_subparsers(dest="command", required=True)
    cmd = commands.add_parser("capture", help="Save a taped or clean RealSense RGB-D pair member")
    cmd.add_argument("sample", type=dataset.identifier)
    capture_options(cmd)
    cmd = commands.add_parser("record", help="Record a continuous synchronized RGB-D clip")
    cmd.add_argument("clip", type=dataset.identifier)
    capture_options(cmd, default_kind="taped")
    cmd.add_argument("--seconds", type=positive, default=20, help="Recording duration (default: 20)")
    cmd = commands.add_parser("extract", help="Sample frames and automatically label the four strips")
    cmd.add_argument("clip", type=dataset.identifier)
    cmd.add_argument("--fps", type=sampling_fps, default=2, help="Frames to extract per second (default: 2)")
    cmd.add_argument("--roi", nargs=4, type=int, metavar=("X", "Y", "W", "H"))
    cmd.add_argument("--taped-only", action="store_true", help="Extract from the taped recording alone")
    cmd = commands.add_parser("auto-label", help="Automatically label frames that were already extracted")
    cmd.add_argument("clip", type=dataset.identifier)
    cmd.add_argument("--roi", nargs=4, type=int, metavar=("X", "Y", "W", "H"))
    cmd.add_argument("--redo", action="store_true", help="Back up and replace all labels for this clip")
    cmd.add_argument("--reference", type=Path, help="Four guide paths for a fixed-camera clip")
    cmd.add_argument("--training-only", action="store_true", help="Use repaired inputs for this clip")
    cmd = commands.add_parser("review-clip", help="Review and approve extracted masks six per page")
    cmd.add_argument("clip", type=dataset.identifier)
    cmd.add_argument("--roi", nargs=4, type=int, metavar=("X", "Y", "W", "H"))
    cmd = commands.add_parser("calibrate", help="Click one strip to calibrate the shared color")
    cmd.add_argument("sample", type=dataset.identifier)
    cmd.add_argument("--radius", type=int, choices=range(5, 81), default=26, metavar="5..80",
                     help="Color tolerance in OpenCV Lab units (default: 26)")
    cmd = commands.add_parser("review", help="Extract masks and visually approve them")
    cmd.add_argument("sample", type=dataset.identifier)
    cmd.add_argument("--roi", nargs=4, type=int, metavar=("X", "Y", "W", "H"))
    cmd = commands.add_parser("build", help="Export YOLO labels and aligned depth by subject split")
    cmd.add_argument("--output", type=Path, required=True)
    cmd.add_argument("--val-subjects", nargs="+", required=True, type=dataset.identifier)
    cmd.add_argument("--test-subjects", nargs="+", required=True, type=dataset.identifier)
    cmd.add_argument("--rgbd", action="store_true", help="Also export experimental four-channel TIFF inputs")
    cmd.add_argument("--taped-only", action="store_true",
                     help="Export taped originals and same-frame repairs in all three splits")
    cmd.add_argument("--workers", type=int, choices=range(1, 17), metavar="1..16", default=1,
                     help="Concurrent export processes (default: 1)")
    cmd = commands.add_parser("train", help="Fine-tune a YOLO26n segmentation checkpoint")
    cmd.add_argument("--dataset", type=Path, required=True)
    cmd.add_argument("--weights", type=Path)
    cmd.add_argument("--epochs", type=int, default=80)
    cmd.add_argument("--batch", type=int, default=8)
    cmd.add_argument("--imgsz", type=int, default=960)
    cmd.add_argument("--device", default="0")
    cmd.add_argument("--rgbd", action="store_true", help="Use the exported four-channel RGB-D inputs")
    cmd = commands.add_parser("predict", help="Export curves on a clean or repaired frame")
    cmd.add_argument("sample", type=dataset.identifier)
    cmd.add_argument("--output", type=Path, required=True)
    cmd.add_argument("--taped-only", action="store_true", help="Use a same-frame repair for prediction")
    eval_cmd = commands.add_parser("evaluate", help="Score held-out frames by input source, scene and line")
    eval_cmd.add_argument("--dataset", type=Path, required=True)
    eval_cmd.add_argument("--output", type=Path, required=True)
    eval_cmd.add_argument("--pose-weights", type=Path, help="Optional legacy YOLO11-Pose comparison")
    for command in (cmd, eval_cmd):
        command.add_argument("--weights", type=Path, required=True)
        command.add_argument("--device", default="0")
        command.add_argument("--imgsz", type=int, default=960)
        command.add_argument("--conf", type=probability, default=0.25)
    commands.add_parser("check", help="Check RealSense discovery, CUDA and pretrained segmentation weights")
    args = parser.parse_args()
    work = args.work.resolve()
    raw = work / "raw"
    base = work / "models" / "yolo26n-seg.pt"
    palette = work / "palette.json"
    try:
        if args.command == "capture":
            capture.capture(raw / args.sample, args.subject, args.scene, args.kind, args.serial,
                            args.rotation, args.layout)
        elif args.command == "record":
            video.record(work / "clips" / args.clip, args.subject, args.scene, args.kind,
                         args.seconds, args.serial, args.rotation, args.layout)
        elif args.command == "extract":
            video.extract(work / "clips" / args.clip, raw, args.fps, args.roi, taped_only=args.taped_only)
        elif args.command == "auto-label":
            reference = dataset.read_json(args.reference) if args.reference else None
            if args.redo:
                video.reannotate(raw, args.clip, args.roi, reference, args.training_only)
            else:
                if reference is not None and args.roi is not None:
                    raise ValueError("Choose either --roi or --reference.")
                samples = video.extracted_samples(raw, args.clip)
                results = video.annotate(samples, args.roi, reference, training_only=args.training_only)
                video.report_annotations(raw, args.clip, results)
        elif args.command == "review-clip":
            video.batch_review(raw, args.clip, dataset.read_json(palette), args.roi)
        elif args.command == "calibrate":
            capture.calibrate(raw / args.sample, palette, args.radius)
        elif args.command == "review":
            sample = raw / args.sample
            color, _, camera = dataset.read_frame(sample / "taped")
            mask = dataset.strip_mask(
                color, dataset.read_json(palette), args.roi, side_lying=camera.get("layout") == "side-lying",
            )
            capture.review(sample, mask)
        elif args.command == "build":
            entries = dataset.build(raw, args.output, set(args.val_subjects), set(args.test_subjects), args.rgbd,
                                    taped_only=args.taped_only, workers=args.workers)
            print({split: sum(row["split"] == split for row in entries) for split in ("train", "val", "test")})
        elif args.command == "train":
            model.train(args.dataset, args.weights or base, work, args.epochs, args.imgsz, args.batch,
                        args.device, args.rgbd)
        elif args.command == "predict":
            net = model.load_model(args.weights)
            model.export_prediction(raw / args.sample, net, args.output, args.device, args.imgsz, args.conf,
                                    taped_only=args.taped_only)
        elif args.command == "evaluate":
            net = model.load_model(args.weights)
            model.evaluate(args.dataset, net, args.pose_weights, args.output, args.device, args.imgsz, args.conf)
        elif args.command == "check":
            import pyrealsense2 as rs
            import torch
            import ultralytics

            devices = [d.get_info(rs.camera_info.name) for d in rs.context().query_devices()]
            print(f"RealSense: {devices} | CUDA: {torch.cuda.is_available()} | Ultralytics: {ultralytics.__version__}")
            net = model.load_model(base, require_custom=False)
            print(f"{base} | task: {net.task} | pretrained classes: {len(net.names)}")
    except (ValueError, KeyError, OSError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
