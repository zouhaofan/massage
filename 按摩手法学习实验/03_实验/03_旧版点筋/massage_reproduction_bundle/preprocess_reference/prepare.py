"""Audit fresh raw inputs and define cohorts before any model search."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def audit_record(raw):
    original = raw.Fz.to_numpy(float)
    t = (raw.force_timestamp_us.to_numpy(float) - float(raw.force_timestamp_us.iloc[0])) / 1e6
    if not np.isfinite(original).all() or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError("Invalid raw data; do not silently delete observations")
    step = float(np.median(np.diff(t)))
    if np.diff(t).max() > .05 or step >= .02:
        raise ValueError("Sampling irregularity requires review")
    grid = np.linspace(t[0], t[-1], int(round(t[-1] / step)) + 1)
    p = -sosfiltfilt(butter(4, 2., fs=1 / (grid[1]-grid[0]), output="sos"), np.interp(grid, t, original))
    contact = np.flatnonzero(p > 2.)
    if len(contact) < 20:
        raise ValueError("No sustained contact window")
    first, last = int(contact[0]), int(contact[-1])
    margin = int(np.ceil(.15 / (grid[1]-grid[0])))
    low, high = max(0, first-margin), min(len(grid), last+margin+1)
    prefix = first >= margin and np.median(p[first-margin:first]) < 2
    suffix = last + margin < len(grid) and np.median(p[last+1:last+margin+1]) < 2
    t_local = (grid[low:high] - grid[low]) / (grid[high-1] - grid[low])
    query = np.linspace(0, 1, 201)
    curve = np.interp(query, t_local, p[low:high])
    info = {"raw_rows": len(raw), "duration_s": float(t[-1]), "fs_hz": float(1/step),
            "max_gap_s": float(np.diff(t).max()), "initial_raw_Fz_N": float(np.median(original[:15])),
            "final_raw_Fz_N": float(np.median(original[-15:])), "complete": bool(prefix and suffix),
            "left_censored": not bool(prefix), "right_censored": not bool(suffix),
            "contact_start_s": float(grid[first]), "contact_last_s": float(grid[last]),
            "window_start_s": float(grid[low]), "window_end_s": float(grid[high-1]),
            "reason": "complete" if prefix and suffix else "missing_recorded_contact_boundary"}
    full = pd.DataFrame({"time_s": grid, "compression_2Hz_N": p,
                         "selected": (np.arange(len(grid)) >= low) & (np.arange(len(grid)) < high)})
    return curve, info, full


def prepare(source, output):
    if output.exists():
        raise ValueError("Refuse to overwrite an existing dataset audit")
    manifest = pd.read_csv(source / "manifest.csv")
    if len(manifest) != 20 or not manifest.data_origin.eq("recorded").all() or manifest.raw_sha256.nunique() != 20:
        raise ValueError("Expected 20 unique genuine recordings")
    output.mkdir(parents=True)
    (output / "full").mkdir()
    curves, records, times = [], [], []
    for item in manifest.itertuples():
        path = source / item.raw_copy
        if sha256(path) != item.raw_sha256:
            raise ValueError("Raw source hash mismatch")
        curve, info, full = audit_record(pd.read_csv(path))
        stamp = datetime.strptime(item.group_id.rsplit("_", 1)[-1], "%m%d%H%M%S")
        times.append(stamp)
        records.append({"sample_id": item.sample_id, "group_id": item.group_id,
                        "raw_path": str(path.resolve()), "raw_sha256": item.raw_sha256, **info})
        curves.append(curve)
        full.to_csv(output / "full" / f"{item.sample_id}.csv", index=False)
    block = 0
    for i, row in enumerate(records):
        if i and (times[i] - times[i-1]).total_seconds() > 300:
            block += 1
        row["time_block"] = block
    audit = pd.DataFrame(records)
    audit.to_csv(output / "audit.csv", index=False)
    np.savez_compressed(output / "curves.npz", curves=np.array(curves), t=np.linspace(0, 1, 201),
                        sample_ids=audit.sample_id.to_numpy(str))
    write_json(output / "metadata.json", {"raw_manifest_sha256": sha256(source / "manifest.csv"),
        "protocol_sha256": sha256(Path(__file__).with_name("PROTOCOL.md")),
        "prepare_sha256": sha256(Path(__file__)), "no_old_boundaries": True,
        "sign": -1, "offset_subtracted": 0, "cutoff_hz": 2, "threshold_N": 2,
        "margin_s": .15, "primary_complete_records": int(audit.complete.sum()),
        "all_records": len(audit), "time_blocks": int(audit.time_block.nunique()),
        "new_blinded_test": False, "clinical_force_calibration_verified": False})
    print(audit[["sample_id", "time_block", "complete", "right_censored", "contact_start_s", "contact_last_s"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    prepare(args.source.resolve(), args.output.resolve())
