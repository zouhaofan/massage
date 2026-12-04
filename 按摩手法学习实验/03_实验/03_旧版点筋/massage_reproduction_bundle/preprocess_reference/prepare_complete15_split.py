"""Build the complete-record point-massage dataset with a fixed 3:1:1 split."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd


SEED = 20260909
SPLIT_COUNTS = {"train": 9, "validation": 3, "test": 3}
BLOCK_ALLOCATIONS = {
    0: {"train": 5, "validation": 1, "test": 2},
    1: {"train": 4, "validation": 2, "test": 1},
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assign_splits(audit: pd.DataFrame) -> dict[str, str]:
    rng = np.random.default_rng(SEED)
    assignments: dict[str, str] = {}
    for block, records in audit.groupby("time_block", sort=True):
        allocation = BLOCK_ALLOCATIONS[int(block)]
        shuffled = rng.permutation(records.sample_id.to_numpy(str))
        labels = [
            label
            for label in ("train", "validation", "test")
            for _ in range(allocation[label])
        ]
        if len(shuffled) != len(labels):
            raise ValueError(f"Block {block} does not match its fixed allocation")
        assignments.update(dict(zip(shuffled, labels)))
    return assignments


def build(source: Path, output: Path) -> None:
    if output.exists():
        raise ValueError(f"Refuse to overwrite existing output: {output}")

    audit_path = source / "audit.csv"
    curves_path = source / "curves.npz"
    audit = pd.read_csv(audit_path)
    arrays = np.load(curves_path, allow_pickle=False)
    source_ids = arrays["sample_ids"].astype(str)

    if len(audit) != 20 or audit.raw_sha256.nunique() != 20:
        raise ValueError("Expected the audited set of 20 unique recorded files")
    if not np.array_equal(source_ids, audit.sample_id.to_numpy(str)):
        raise ValueError("Audit and curve sample orders differ")

    selected = audit.loc[audit.complete.astype(bool)].copy()
    if len(selected) != 15 or selected.raw_sha256.nunique() != 15:
        raise ValueError("Expected exactly 15 unique complete records")

    assignments = assign_splits(selected)
    selected["split"] = selected.sample_id.map(assignments)
    selected["data_origin"] = "recorded"
    selected["raw_file"] = selected.raw_path.map(lambda value: f"raw/{Path(value).name}")
    selected["preprocessing"] = "compression=-raw_Fz; Butterworth order=4; zero-phase; cutoff=2Hz"

    actual_counts = selected.split.value_counts().to_dict()
    if actual_counts != SPLIT_COUNTS:
        raise ValueError(f"Unexpected split counts: {actual_counts}")

    output.mkdir(parents=True)
    (output / "raw").mkdir()

    for row in selected.itertuples():
        original = Path(row.raw_path)
        if sha256(original) != row.raw_sha256:
            raise ValueError(f"Raw hash mismatch: {row.sample_id}")
        copied = output / row.raw_file
        shutil.copy2(original, copied)
        if sha256(copied) != row.raw_sha256:
            raise ValueError(f"Copied hash mismatch: {row.sample_id}")

    manifest_columns = [
        "sample_id", "split", "time_block", "group_id", "data_origin", "complete",
        "raw_file", "raw_sha256", "duration_s", "contact_start_s", "contact_last_s",
        "window_start_s", "window_end_s", "preprocessing",
    ]
    manifest = selected[manifest_columns].sort_values("sample_id").reset_index(drop=True)
    manifest.to_csv(output / "manifest.csv", index=False)

    selected_indices = np.array([np.flatnonzero(source_ids == sid)[0] for sid in manifest.sample_id])
    curves = arrays["curves"][selected_indices]
    time = arrays["t"]
    if curves.shape != (15, 201) or time.shape != (201,) or not np.isfinite(curves).all():
        raise ValueError("Unexpected normalized curve data")

    split_labels = manifest.split.to_numpy(str)
    time_blocks = manifest.time_block.to_numpy(int)
    np.savez_compressed(
        output / "curves.npz",
        curves=curves,
        t=time,
        sample_ids=manifest.sample_id.to_numpy(str),
        split=split_labels,
        time_block=time_blocks,
    )

    long_rows = []
    for sample_id, split, block, curve in zip(
        manifest.sample_id, split_labels, time_blocks, curves
    ):
        long_rows.extend(
            {
                "sample_id": sample_id,
                "split": split,
                "time_block": int(block),
                "normalized_time": float(t_value),
                "compression_2Hz_N": float(force),
            }
            for t_value, force in zip(time, curve)
        )
    pd.DataFrame(long_rows).to_csv(output / "curves_2Hz_long.csv", index=False)

    excluded = audit.loc[~audit.complete.astype(bool), [
        "sample_id", "group_id", "right_censored", "reason", "final_raw_Fz_N"
    ]].copy()
    excluded.to_csv(output / "excluded_records.csv", index=False)

    metadata = {
        "dataset_name": "dianjin_complete15_split_3_1_1",
        "data_origin": "recorded",
        "source_records": 20,
        "included_complete_records": 15,
        "excluded_incomplete_records": 5,
        "split_ratio": "3:1:1",
        "split_counts": SPLIT_COUNTS,
        "split_seed": SEED,
        "split_method": "fixed seeded shuffle within the two acquisition time blocks",
        "block_allocations": BLOCK_ALLOCATIONS,
        "contact_definition": "2 Hz filtered compression greater than 2 N",
        "complete_definition": "at least 0.15 s below 2 N before and after contact",
        "normalized_points": 201,
        "source_audit_sha256": sha256(audit_path),
        "source_curves_sha256": sha256(curves_path),
        "manifest_sha256": sha256(output / "manifest.csv"),
        "curves_npz_sha256": sha256(output / "curves.npz"),
        "limitations": [
            "All records are from subject 07 and the same acquisition date.",
            "This is an internal development split, not an external subject-level test.",
        ],
    }
    (output / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(manifest[["sample_id", "split", "time_block", "group_id"]].to_string(index=False))
    print(f"Created {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(args.source.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
