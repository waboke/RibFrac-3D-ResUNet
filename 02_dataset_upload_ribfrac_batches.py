#!/usr/bin/env python3
"""Publish already-preprocessed RibFrac patient batches to Kaggle.

Extracted and refactored from the user's 500-patient Kaggle preprocessing
notebook. This script DOES NOT download CT scans, preprocess NIfTI data,
change patient splits, train TensorFlow models, or delete staging files.

Commands:
    check    Inspect a staged batch without modifying it.
    publish  Validate and upload ONE complete batch, requiring confirmation.
    verify   Independently verify a dataset reattached from Kaggle.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

EXPECTED_SPLITS = {"train": 350, "validation": 75, "test": 75}
EXPECTED_COHORT = sum(EXPECTED_SPLITS.values())
BATCH_LIMIT = 40
BATCH_PATTERN = re.compile(r"ribfrac-preprocessed-(train|validation|test)-\d{3}")
PATIENT_PATTERN = re.compile(r"[A-Za-z0-9_-]+")
SPLIT_NORMALIZE = {"val": "validation", "validation": "validation", "train": "train", "test": "test"}
REQUIRED_METADATA = {
    "batch_manifest.csv",
    "processing_status.csv",
    "patient_split_500.csv",
    "batch_plan_500.csv",
    "preprocessing_config_500.json",
}
ALLOWED_METADATA = REQUIRED_METADATA | {
    "combined_ribfrac_metadata.csv",
    "file_integrity.csv",
    "validation_report.json",
}
IGNORE_PATTERNS = ["*.tmp*", "*.partial", "cache/", "_tmp/"]


class BatchError(ValueError):
    """A safety or consistency check blocked publication."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise BatchError(message)


def read_csv(path: Path, columns: set[str]) -> list[dict[str, str]]:
    require(path.is_file(), f"Required CSV missing: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        require(reader.fieldnames is not None, f"Empty or invalid CSV: {path}")
        require(columns.issubset(reader.fieldnames), f"Missing columns in {path}: {columns - set(reader.fieldnames)}")
        rows = [row for row in reader]
    require(len(rows) > 0, f"CSV has no records: {path}")
    return rows


def sha256_file(path: Path, block_size: int = 4 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(block_size), b""):
            digest.update(block)
    return digest.hexdigest()


def manifest_key(rows: list[dict[str, str]]) -> list[tuple[str, str, str, str]]:
    return sorted((r["public_id"], r["split"], r["source"], r["batch_name"]) for r in rows)


def read_manifest(root: Path) -> list[dict[str, str]]:
    rows = read_csv(root / "metadata" / "batch_manifest.csv", {"public_id", "split", "source", "batch_name"})
    ids = [row["public_id"] for row in rows]
    require(len(ids) == len(set(ids)), "Duplicate patient ID in batch manifest")
    require(1 <= len(ids) <= BATCH_LIMIT, f"Batch must contain 1–{BATCH_LIMIT} patients; found {len(ids)}")
    require(all(PATIENT_PATTERN.fullmatch(pid) for pid in ids), "Unsafe or empty patient ID in batch manifest")
    require(all(row["source"].strip() for row in rows), "Empty source entry in batch manifest")
    name = root.name
    require(bool(BATCH_PATTERN.fullmatch(name)), f"Unexpected batch folder name: {name}")
    require(all(row["batch_name"] == name for row in rows), "Manifest batch_name differs from folder name")
    partition = BATCH_PATTERN.fullmatch(name).group(1)
    require(all(row["split"] == partition for row in rows), "Manifest splits do not match the batch name")
    return rows


def check_cohort_and_plan(root: Path, manifest: list[dict[str, str]]) -> None:
    meta = root / "metadata"
    cohort = read_csv(meta / "patient_split_500.csv", {"split"})
    require(len(cohort) == EXPECTED_COHORT, f"Authoritative patient split must have {EXPECTED_COHORT} records")
    id_col = "public_id" if "public_id" in cohort[0] else "patient_id" if "patient_id" in cohort[0] else None
    require(id_col is not None, "Patient split CSV needs patient_id or public_id column")
    split_by_id: dict[str, str] = {}
    counts = {key: 0 for key in EXPECTED_SPLITS}
    for row in cohort:
        pid = row[id_col].strip()
        split = SPLIT_NORMALIZE.get(row["split"].strip().lower())
        require(bool(pid and split and pid not in split_by_id), f"Invalid/duplicate patient or split: {pid}")
        split_by_id[pid] = split
        counts[split] += 1
    require(counts == EXPECTED_SPLITS, f"Authoritative 500-patient split changed: {counts}")
    for row in manifest:
        require(split_by_id.get(row["public_id"]) == row["split"], f"Split mismatch: {row['public_id']}")

    plan = read_csv(meta / "batch_plan_500.csv", {"public_id", "split", "source", "batch_name"})
    require(len(plan) == 451, f"Fixed remaining-patient plan must have 451 records; found {len(plan)}")
    require(len({row["public_id"] for row in plan}) == 451, "Duplicate patient in fixed batch plan")
    require(len({row["batch_name"] for row in plan}) == 12, "Fixed batch plan should contain 12 batch names")
    plan_subset = [row for row in plan if row["batch_name"] == root.name]
    require(manifest_key(plan_subset) == manifest_key(manifest), "Batch manifest disagrees with authoritative 451-patient plan")

    config_file = meta / "preprocessing_config_500.json"
    require(config_file.is_file(), f"Missing configuration: {config_file}")
    with config_file.open("r", encoding="utf-8") as stream:
        config = json.load(stream)
    require(config.get("selected_batch") == root.name, "Preprocessing config selected_batch mismatch")
    require(config.get("authoritative_split") == EXPECTED_SPLITS, "Preprocessing config split mismatch")
    require(config.get("batch_size_limit") == BATCH_LIMIT, "Preprocessing config batch limit mismatch")


def inventory_rows(root: Path, manifest: list[dict[str, str]]) -> list[dict[str, str | int]]:
    expected_images = {f"{r['public_id']}-image.npy" for r in manifest}
    expected_labels = {f"{r['public_id']}-label.npy" for r in manifest}
    for folder, expected in (("images", expected_images), ("labels", expected_labels)):
        path = root / folder
        require(path.is_dir(), f"Missing folder: {path}")
        actual = {f.name for f in path.iterdir() if f.is_file()}
        require(actual == expected, f"Unexpected or missing files in {path}: missing={sorted(expected-actual)}, extra={sorted(actual-expected)}")

    records: list[dict[str, str | int]] = []
    for row in sorted(manifest, key=lambda r: r["public_id"]):
        pid = row["public_id"]
        image = root / "images" / f"{pid}-image.npy"
        label = root / "labels" / f"{pid}-label.npy"
        require(not image.is_symlink() and not label.is_symlink(), f"Symlinked patient files are not allowed: {pid}")
        try:
            x = np.load(image, mmap_mode="r", allow_pickle=False)
            y = np.load(label, mmap_mode="r", allow_pickle=False)
        except (OSError, TypeError, ValueError) as err:
            raise BatchError(f"Unreadable array for {pid}: {err}") from err
        try:
            require(x.ndim == y.ndim == 3, f"Non-3D image/label: {pid}")
            require(x.shape == y.shape, f"Image/label dimension mismatch: {pid} {x.shape} vs {y.shape}")
            require(x.dtype == np.float32, f"CT must be float32: {pid}")
            require(y.dtype == np.int16, f"Label must be int16: {pid}")
        finally:
            del x, y
        for path, rel in ((image, f"images/{image.name}"), (label, f"labels/{label.name}")):
            require(path.stat().st_size > 128, f"Suspiciously small array: {path}")
            records.append({
                "public_id": pid,
                "file": rel,
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            })
    return records


def check_status(root: Path, manifest: list[dict[str, str]]) -> None:
    status = read_csv(root / "metadata" / "processing_status.csv", {"public_id", "status"})
    expected_ids = {row["public_id"] for row in manifest}
    require(len(status) == len(expected_ids), "Processing status file row count mismatch")
    require({row["public_id"] for row in status} == expected_ids, "Processing status patient ID mismatch")
    require(all(row["status"] == "completed" for row in status), "Not all patient processing statuses are completed")


def compare_integrity(root: Path, expected: list[dict[str, str | int]], write_if_missing: bool) -> None:
    inventory = root / "metadata" / "file_integrity.csv"
    expected_by_file = {str(row["file"]): row for row in expected}
    if inventory.exists():
        actual_rows = read_csv(inventory, {"public_id", "file", "size_bytes", "sha256"})
        actual_by_file = {row["file"]: row for row in actual_rows}
        require(len(actual_by_file) == len(actual_rows) and set(actual_by_file) == set(expected_by_file),
                "SHA-256 integrity inventory has missing, extra or duplicate files")
        for rel, record in actual_by_file.items():
            proposed = expected_by_file[rel]
            require(record["public_id"] == proposed["public_id"] and
                    record["size_bytes"] == str(proposed["size_bytes"]) and
                    record["sha256"].lower() == proposed["sha256"],
                    f"SHA-256 inventory mismatch: {rel}")
    elif write_if_missing:
        tmp = inventory.with_suffix(".tmp.csv")
        with tmp.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["public_id", "file", "size_bytes", "sha256"])
            writer.writeheader()
            writer.writerows(expected)
        os.replace(tmp, inventory)
    else:
        raise BatchError(f"Integrity manifest missing: {inventory}. Run 'publish' to generate it before upload, or restore it.")


def validate_batch(root: Path, *, write_integrity: bool = False) -> dict:
    root = root.expanduser()
    require(not root.is_symlink(), "Batch directory must not be a symlink")
    root = root.resolve()
    require(root.is_dir(), f"Batch folder not found: {root}")
    require({child.name for child in root.iterdir()} == {"images", "labels", "metadata"},
            "Batch root must contain only images/, labels/, and metadata/")
    meta = root / "metadata"
    require(meta.is_dir(), f"Metadata folder not found: {meta}")
    names = {entry.name for entry in meta.iterdir()}
    require(REQUIRED_METADATA.issubset(names), f"Required metadata missing: {sorted(REQUIRED_METADATA-names)}")
    require(names.issubset(ALLOWED_METADATA), f"Unexpected metadata files: {sorted(names-ALLOWED_METADATA)}")
    require(all(p.is_file() and not p.is_symlink() for p in meta.iterdir()), "Metadata must be regular files")
    manifest = read_manifest(root)
    check_cohort_and_plan(root, manifest)
    check_status(root, manifest)
    computed = inventory_rows(root, manifest)
    compare_integrity(root, computed, write_if_missing=write_integrity)

    summary = {
        "batch": root.name,
        "patients": len(manifest),
        "file_count": len(computed),
        "split": manifest[0]["split"],
        "status": "fully_verified",
    }
    report = meta / "validation_report.json"
    if report.exists():
        with report.open("r", encoding="utf-8") as stream:
            old_report = json.load(stream)
        require(all(old_report.get(key) == value for key, value in summary.items()),
                "Existing validation_report.json does not match this batch")
    elif write_integrity:
        report.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def do_check(args: argparse.Namespace) -> None:
    summary = validate_batch(Path(args.batch_dir), write_integrity=False)
    print("LOCAL BATCH: PASSED — no upload or files modified")
    print(json.dumps(summary, indent=2))


def do_publish(args: argparse.Namespace) -> None:
    root = Path(args.batch_dir)
    require(args.confirm == root.name, "Publishing blocked. --confirm must exactly match the batch folder name")
    require(re.fullmatch(r"[A-Za-z0-9_-]+", args.owner) is not None, "Invalid Kaggle owner")
    summary = validate_batch(root, write_integrity=True)
    handle = f"{args.owner}/{summary['batch']}"
    print("PREFLIGHT: PASSED", json.dumps(summary, indent=2))
    print(f"Publishing one complete batch to Kaggle: {handle}", flush=True)
    print("NOTE: Kaggle may create a NEW VERSION if this dataset already exists.", flush=True)
    try:
        import kagglehub
    except ImportError as error:
        raise BatchError("Install kagglehub first: pip install -r requirements-upload.txt") from error
    kagglehub.dataset_upload(
        handle,
        str(root.expanduser().resolve()),
        version_notes=(f"Verified RibFrac batch {summary['batch']}; "
                       f"{summary['patients']} pairs; 350/75/75 authoritative split preserved"),
        ignore_patterns=IGNORE_PATTERNS,
    )
    print("UPLOAD CALL RETURNED. This is NOT independent verification.")
    print("Inspect Kaggle Versions; attach the published dataset and run the 'verify' command.")
    print("Local staging was NOT deleted.")


def do_verify(args: argparse.Namespace) -> None:
    published = Path(args.published_dir)
    remote_summary = validate_batch(published, write_integrity=False)
    if args.local_batch_dir:
        local = Path(args.local_batch_dir)
        local_summary = validate_batch(local, write_integrity=False)
        require(remote_summary == local_summary, "Published and local summaries differ")
        for filename in ("batch_manifest.csv", "file_integrity.csv"):
            require(sha256_file(local / "metadata" / filename) ==
                    sha256_file(published / "metadata" / filename), f"Published metadata differs: {filename}")
    print("PUBLISHED DATASET: VERIFIED against manifest and SHA-256 inventory")
    print(json.dumps(remote_summary, indent=2))
    print("No files were deleted.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check", help="Check a staged batch (read-only)")
    check.add_argument("--batch-dir", required=True, help="Path to one complete staged batch")
    check.set_defaults(handler=do_check)
    publish = commands.add_parser("publish", help="Publish one complete batch (explicit confirmation)")
    publish.add_argument("--batch-dir", required=True, help="Path to one complete staged batch")
    publish.add_argument("--owner", default="waboke", help="Kaggle owner (original workflow: waboke)")
    publish.add_argument("--confirm", required=True, help="Must exactly equal the batch folder name")
    publish.set_defaults(handler=do_publish)
    verify = commands.add_parser("verify", help="Verify a dataset reattached from Kaggle")
    verify.add_argument("--published-dir", required=True, help="Read-only directory under /kaggle/input")
    verify.add_argument("--local-batch-dir", help="Optional original staging folder for cross-check")
    verify.set_defaults(handler=do_verify)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        args.handler(args)
    except (BatchError, OSError, json.JSONDecodeError) as error:
        print(f"SAFETY STOP: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
