#!/usr/bin/env python3
"""RibFrac 500-patient acquisition pipeline.

Refactored from 01-load-data-500-patients.ipynb. This module acquires
source metadata and label archives, indexes remotely hosted ZIP/ZIP64 CT
archives using HTTP range requests, and retrieves individual CT/label pairs.
It does not preprocess CT data, train a TensorFlow model, or create a new split.
"""
from __future__ import annotations

import argparse
import hashlib
import logging
import re
import shutil
import struct
import sys
import time
import zipfile
import zlib
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import pandas as pd
import requests

LOG = logging.getLogger("ribfrac_acquisition")
EXPECTED_SPLITS = {"train": 350, "validation": 75, "test": 75}
REQUIRED_COLUMNS = ("public_id", "label_id", "label_code")


@dataclass(frozen=True)
class Source:
    record_id: str
    patients: int
    ct_filename: str
    label_filename: str
    info_filename: str

    def url(self, filename: str) -> str:
        return f"https://zenodo.org/records/{self.record_id}/files/{filename}?download=1"


SOURCES = {
    "train_part1": Source("3893508", 300, "ribfrac-train-images-1.zip", "ribfrac-train-labels-1.zip", "ribfrac-train-info-1.csv"),
    "train_part2": Source("3893498", 120, "ribfrac-train-images-2.zip", "ribfrac-train-labels-2.zip", "ribfrac-train-info-2.csv"),
    "validation": Source("3893496", 80, "ribfrac-val-images.zip", "ribfrac-val-labels.zip", "ribfrac-val-info.csv"),
}
assert sum(item.patients for item in SOURCES.values()) == 500


@dataclass(frozen=True)
class Layout:
    root: Path

    @property
    def metadata(self) -> Path:
        return self.root / "ribfrac_metadata"

    @property
    def images(self) -> Path:
        return self.root / "ribfrac_images"

    @property
    def labels(self) -> Path:
        return self.root / "ribfrac_labels"

    @property
    def archives(self) -> Path:
        return self.root / "ribfrac_label_archives"

    def mkdirs(self) -> None:
        for folder in (self.metadata, self.images, self.labels, self.archives):
            folder.mkdir(parents=True, exist_ok=True)


def _expect(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _atomic_download(session: requests.Session, url: str, path: Path) -> None:
    """Download whole metadata/label file, not whole CT archive."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and path.stat().st_size > 0:
        LOG.info("Using existing file: %s", path)
        return
    temp = path.with_name(path.name + ".part")
    try:
        with session.get(url, stream=True, timeout=(30, 180)) as response:
            response.raise_for_status()
            with temp.open("wb") as output:
                for block in response.iter_content(chunk_size=1024 * 1024):
                    if block:
                        output.write(block)
        _expect(temp.stat().st_size > 0, f"Empty download: {path}")
        temp.replace(path)
    except Exception:
        temp.unlink(missing_ok=True)
        raise


def read_metadata(layout: Layout) -> pd.DataFrame:
    p = layout.metadata / "ribfrac-info-500-combined.csv"
    _expect(p.is_file(), f"Metadata missing: {p}; run 'metadata' first")
    df = pd.read_csv(p, dtype={"public_id": str})
    _expect(set((*REQUIRED_COLUMNS, "source_partition")) <= set(df.columns), "Metadata schema incomplete")
    _expect(df.public_id.nunique() == 500, "Expected 500 unique patients")
    _expect(not df.duplicated(["public_id", "label_id"]).any(), "Duplicate patient/label_id")
    registry = df[["public_id", "source_partition"]].drop_duplicates()
    _expect(len(registry) == 500, "Patient appears in multiple partitions")
    _expect(registry.source_partition.value_counts().to_dict() == {k: v.patients for k, v in SOURCES.items()}, "Source partition counts differ")
    return df


def acquire_metadata(layout: Layout, session: requests.Session) -> pd.DataFrame:
    frames = []
    for name, source in SOURCES.items():
        local = layout.metadata / source.info_filename
        _atomic_download(session, source.url(source.info_filename), local)
        df = pd.read_csv(local, dtype={"public_id": str})
        _expect(set(REQUIRED_COLUMNS) <= set(df.columns), f"Missing required metadata columns: {local}")
        df = df[list(REQUIRED_COLUMNS)].copy()
        df["label_id"] = pd.to_numeric(df["label_id"], errors="raise").astype(int)
        df["label_code"] = pd.to_numeric(df["label_code"], errors="raise").astype(int)
        df["source_partition"] = name
        _expect(df.public_id.nunique() == source.patients, f"Patient count differs for {name}")
        frames.append(df)
    merged = pd.concat(frames, ignore_index=True)
    _expect(merged.public_id.nunique() == 500, "Combined metadata must contain 500 unique patients")
    _expect(not merged.duplicated(["public_id", "label_id"]).any(), "Repeated annotation identifier")
    _expect(merged.groupby("public_id").source_partition.nunique().max() == 1, "Cross-source patient duplication")
    merged.to_csv(layout.metadata / "ribfrac-info-500-combined.csv", index=False)
    registry = merged[["public_id", "source_partition"]].drop_duplicates().sort_values("public_id")
    registry.to_csv(layout.metadata / "patient_source_registry_500.csv", index=False)
    annotation = merged.assign(
        is_fracture=lambda d: d.label_id.gt(0),
        is_unknown=lambda d: d.label_id.gt(0) & d.label_code.eq(-1),
        is_classified=lambda d: d.label_id.gt(0) & d.label_code.isin([1, 2, 3, 4]),
    ).groupby(["public_id", "source_partition"], as_index=False).agg(
        number_of_annotations=("label_id", "count"),
        number_of_fractures=("is_fracture", "sum"),
        number_of_unknown_subtypes=("is_unknown", "sum"),
        number_of_classified_fractures=("is_classified", "sum"),
    )
    _expect(len(annotation) == 500, "Annotation summary must contain 500 patients")
    _expect((annotation.number_of_fractures == annotation.number_of_unknown_subtypes + annotation.number_of_classified_fractures).all(), "Unexpected fracture subtype code")
    annotation.to_csv(layout.metadata / "patient_annotation_table_500.csv", index=False)
    LOG.info("Downloaded and validated metadata for %d patients", len(registry))
    return merged


def acquire_labels(layout: Layout, session: requests.Session) -> pd.DataFrame:
    info = read_metadata(layout)
    records: list[dict[str, str]] = []
    for name, source in SOURCES.items():
        archive_path = layout.archives / source.label_filename
        _atomic_download(session, source.url(source.label_filename), archive_path)
        _expect(zipfile.is_zipfile(archive_path), f"Invalid ZIP: {archive_path}")
        with zipfile.ZipFile(archive_path) as archive:
            bad = archive.testzip()  # archive CRC check: reads all members
            _expect(bad is None, f"Corrupt ZIP member: {bad}")
            members = [member for member in archive.namelist() if member.endswith("-label.nii.gz") and not member.startswith("__MACOSX/")]
        _expect(len(members) == source.patients, f"Expected {source.patients} labels in {name}, got {len(members)}")
        ids = [PurePosixPath(member).name.removesuffix("-label.nii.gz") for member in members]
        expected = set(info.loc[info.source_partition == name, "public_id"])
        _expect(len(set(ids)) == len(ids) and set(ids) == expected, f"Label/metadata patient mismatch: {name}")
        for patient_id, member in zip(ids, members):
            path = PurePosixPath(member)
            _expect(not path.is_absolute() and ".." not in path.parts, f"Unsafe ZIP member: {member}")
            records.append({"patient_id": patient_id, "source_partition": name,
                            "archive_path": str(archive_path.resolve()), "label_member": member,
                            "label_filename": path.name})
        LOG.info("Validated %d annotation files in %s", len(members), name)
    index = pd.DataFrame(records).sort_values(["source_partition", "patient_id"])
    _expect(len(index) == 500 and index.patient_id.nunique() == 500, "Label index must contain 500 unique patients")
    index.to_csv(layout.metadata / "ribfrac_label_file_index_500.csv", index=False)
    return index


class RangeReader:
    """Strict HTTP byte-range reader. Refuses a full-archive HTTP 200 response."""
    RETRYABLE = {429, 500, 502, 503, 504}

    def __init__(self, url: str, session: requests.Session, retries: int = 6):
        self.url, self.session, self.retries = url, session, retries

    def get(self, range_header: str) -> tuple[bytes, int, int, int | None]:
        last: Exception | None = None
        for attempt in range(1, self.retries + 1):
            try:
                with self.session.get(self.url, headers={"Range": range_header, "Accept-Encoding": "identity"},
                                      stream=True, timeout=(30, 180), allow_redirects=True) as response:
                    if response.status_code in self.RETRYABLE:
                        raise requests.HTTPError(f"Temporary HTTP {response.status_code}")
                    if response.status_code != 206:
                        raise RuntimeError(f"Server did not honour byte range: HTTP {response.status_code}; refusing full ZIP download")
                    cr = response.headers.get("Content-Range", "")
                    m = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+|\*)", cr)
                    if not m:
                        raise RuntimeError(f"Missing/invalid Content-Range: {cr}")
                    start, end = int(m[1]), int(m[2])
                    total = None if m[3] == "*" else int(m[3])
                    content = response.content
                    if len(content) != end - start + 1:
                        raise requests.ConnectionError("Incomplete HTTP range response")
                    return content, start, end, total
            except requests.RequestException as exc:
                last = exc
                if attempt == self.retries:
                    break
                pause = min(2 ** attempt, 20)
                LOG.warning("Temporary request failure (%d/%d): %s; retry in %ds", attempt, self.retries, exc, pause)
                time.sleep(pause)
        raise RuntimeError(f"HTTP range request failed: {range_header}: {last}") from last

    def span(self, start: int, end: int) -> bytes:
        if start < 0 or end < start:
            raise ValueError(f"Invalid range {start}-{end}")
        content, actual_start, actual_end, _ = self.get(f"bytes={start}-{end}")
        if actual_start != start or actual_end != end:
            raise RuntimeError("Unexpected response byte offsets")
        return content

    def suffix(self, count: int = 131072) -> tuple[bytes, int]:
        content, start, _, _ = self.get(f"bytes=-{count}")
        return content, start


def _zip64_extra(extra: bytes, uncompressed: int, compressed: int, offset: int, disk: int) -> tuple[int, int, int, int]:
    needs = (uncompressed == 0xFFFFFFFF, compressed == 0xFFFFFFFF, offset == 0xFFFFFFFF, disk == 0xFFFF)
    if not any(needs):
        return uncompressed, compressed, offset, disk
    pos = 0
    data = None
    while pos + 4 <= len(extra):
        identifier, length = struct.unpack_from("<HH", extra, pos)
        end = pos + 4 + length
        if end > len(extra):
            raise RuntimeError("Malformed ZIP extra field")
        if identifier == 0x0001:
            data = extra[pos + 4:end]
            break
        pos = end
    if data is None:
        raise RuntimeError("Required ZIP64 extra data missing")
    values = [uncompressed, compressed, offset, disk]
    cursor = 0
    for i, (needed, fmt) in enumerate(zip(needs, ["<Q", "<Q", "<Q", "<I"])):
        if needed:
            length = struct.calcsize(fmt)
            if cursor + length > len(data):
                raise RuntimeError("Truncated ZIP64 extra data")
            values[i] = struct.unpack_from(fmt, data, cursor)[0]
            cursor += length
    return tuple(values)  # type: ignore[return-value]


def remote_zip_entries(reader: RangeReader) -> list[dict[str, Any]]:
    """Index central directory (ZIP and ZIP64) without fetching CT volumes."""
    tail, tail_start = reader.suffix()
    eocd = tail.rfind(b"PK\x05\x06")
    while eocd >= 0:
        if eocd + 22 <= len(tail) and eocd + 22 + struct.unpack_from("<H", tail, eocd + 20)[0] == len(tail):
            break
        eocd = tail.rfind(b"PK\x05\x06", 0, eocd)
    if eocd < 0:
        raise RuntimeError("Valid ZIP end-of-central-directory record not found")
    disk, central_disk, disk_count, total_entries, central_size, central_start = struct.unpack_from("<HHHHII", tail, eocd + 4)
    if disk or central_disk or disk_count != total_entries:
        raise RuntimeError("Multi-disk ZIP is not supported")
    if eocd >= 20 and tail[eocd - 20:eocd - 16] == b"PK\x06\x07":
        zip64_offset = struct.unpack_from("<Q", tail, eocd - 20 + 8)[0]
        header = reader.span(zip64_offset, zip64_offset + 55)
        if header[:4] != b"PK\x06\x06":
            raise RuntimeError("Invalid ZIP64 EOCD header")
        total_entries, central_size, central_start = struct.unpack_from("<QQQ", header, 32)
    else:
        if (total_entries == 0xFFFF or central_size == 0xFFFFFFFF or central_start == 0xFFFFFFFF):
            raise RuntimeError("ZIP64 metadata missing")
    if central_size <= 0:
        raise RuntimeError("Empty central directory")
    data = reader.span(central_start, central_start + central_size - 1)
    records: list[dict[str, Any]] = []
    pos, entries_seen = 0, 0
    while pos < len(data) and entries_seen < total_entries:
        if data[pos:pos + 4] != b"PK\x01\x02" or pos + 46 > len(data):
            raise RuntimeError(f"Corrupt central directory at {pos}")
        flags, method = struct.unpack_from("<HH", data, pos + 8)
        crc, compressed, uncompressed = struct.unpack_from("<III", data, pos + 16)
        name_len, extra_len, comment_len, disk = struct.unpack_from("<HHHH", data, pos + 28)
        local_offset = struct.unpack_from("<I", data, pos + 42)[0]
        end_name = pos + 46 + name_len
        end_extra = end_name + extra_len
        end_entry = end_extra + comment_len
        if end_entry > len(data):
            raise RuntimeError("Central directory entry truncated")
        name = data[pos + 46:end_name].decode("utf-8" if flags & 0x800 else "cp437")
        uncompressed, compressed, local_offset, disk = _zip64_extra(
            data[end_name:end_extra], uncompressed, compressed, local_offset, disk)
        if disk:
            raise RuntimeError("Multi-disk ZIP member")
        if name.endswith("-image.nii.gz"):
            if flags & 1 or method not in (0, 8):
                raise RuntimeError(f"Unsupported ZIP entry: {name}")
            path = PurePosixPath(name)
            if path.is_absolute() or ".." in path.parts:
                raise RuntimeError(f"Unsafe CT entry: {name}")
            records.append({"patient_id": path.name.removesuffix("-image.nii.gz"),
                            "filename": name, "compressed_size": int(compressed),
                            "uncompressed_size": int(uncompressed),
                            "local_header_offset": int(local_offset),
                            "compression_method": int(method), "crc32": int(crc)})
        pos = end_entry
        entries_seen += 1
    if entries_seen != total_entries:
        raise RuntimeError(f"Expected {total_entries} ZIP entries, parsed {entries_seen}")
    return records


def index_remote_ct(layout: Layout, session: requests.Session) -> pd.DataFrame:
    info = read_metadata(layout)
    records = []
    for name, source in SOURCES.items():
        reader = RangeReader(source.url(source.ct_filename), session)
        entries = remote_zip_entries(reader)
        _expect(len(entries) == source.patients, f"Expected {source.patients} CTs in {name}, got {len(entries)}")
        _expect(len({r['patient_id'] for r in entries}) == len(entries), f"Duplicate CT patient in {name}")
        expected = set(info.loc[info.source_partition == name, "public_id"])
        _expect({r['patient_id'] for r in entries} == expected, f"CT metadata mismatch for {name}")
        for rec in entries:
            rec["source_partition"] = name
        records.extend(entries)
        LOG.info("Indexed %d CT examinations in %s", len(entries), name)
    result = pd.DataFrame(records).sort_values(["source_partition", "patient_id"])
    _expect(len(result) == 500 and result.patient_id.nunique() == 500, "Expected 500 unique CT entries")
    result.to_csv(layout.metadata / "ribfrac_ct_file_index_500.csv", index=False)
    return result


def _verified_existing_ct(path: Path, expected_size: int, expected_crc: int) -> bool:
    if not path.is_file() or path.stat().st_size != expected_size:
        return False
    crc = 0
    with path.open("rb") as input_file:
        for block in iter(lambda: input_file.read(1024 * 1024), b""):
            crc = zlib.crc32(block, crc)
    return (crc & 0xFFFFFFFF) == expected_crc


def fetch_ct(reader: RangeReader, entry: pd.Series, target: Path, chunk_size: int = 1024 * 1024) -> Path:
    """Fetch one indexed CT member and check size plus ZIP CRC32."""
    size = int(entry.uncompressed_size)
    compressed = int(entry.compressed_size)
    expected_crc = int(entry.crc32) & 0xFFFFFFFF
    method = int(entry.compression_method)
    if _verified_existing_ct(target, size, expected_crc):
        LOG.info("Existing CT passed CRC32: %s", target)
        return target
    offset = int(entry.local_header_offset)
    header = reader.span(offset, offset + 29)
    if header[:4] != b"PK\x03\x04":
        raise RuntimeError("Invalid ZIP local header")
    flags, local_method = struct.unpack_from("<HH", header, 6)
    name_len, extra_len = struct.unpack_from("<HH", header, 26)
    if flags & 1 or local_method != method or method not in (0, 8):
        raise RuntimeError("Unsupported/encrypted/mismatched ZIP member")
    if name_len <= 0:
        raise RuntimeError("Empty ZIP member name")
    local_name = reader.span(offset + 30, offset + 30 + name_len - 1).decode(
        "utf-8" if flags & 0x800 else "cp437")
    if local_name != entry.filename:
        raise RuntimeError("ZIP local/central filename mismatch")
    begin = offset + 30 + name_len + extra_len
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(target.name + ".part")
    temp.unlink(missing_ok=True)
    crc, written, done = 0, 0, 0
    dec = zlib.decompressobj(-zlib.MAX_WBITS) if method == 8 else None
    try:
        with temp.open("wb") as output:
            while done < compressed:
                chunk = reader.span(begin + done, begin + done + min(chunk_size, compressed - done) - 1)
                done += len(chunk)
                if dec is not None:
                    # Bound decompressed blocks in memory.
                    pending = chunk
                    while pending:
                        old = len(pending)
                        part = dec.decompress(pending, 1024 * 1024)
                        if part:
                            output.write(part)
                            written += len(part)
                            crc = zlib.crc32(part, crc)
                        pending = dec.unconsumed_tail
                        if not part and len(pending) >= old:
                            raise RuntimeError("DEFLATE extraction stalled")
                    while True:
                        part = dec.decompress(b"", 1024 * 1024)
                        if not part:
                            break
                        output.write(part)
                        written += len(part)
                        crc = zlib.crc32(part, crc)
                else:
                    output.write(chunk)
                    written += len(chunk)
                    crc = zlib.crc32(chunk, crc)
            if dec is not None:
                part = dec.flush()
                if part:
                    output.write(part)
                    written += len(part)
                    crc = zlib.crc32(part, crc)
                if not dec.eof or dec.unused_data:
                    raise RuntimeError("Incomplete DEFLATE stream")
        if written != size or (crc & 0xFFFFFFFF) != expected_crc:
            raise RuntimeError("CT size/CRC32 mismatch")
        temp.replace(target)
    except Exception:
        temp.unlink(missing_ok=True)
        raise
    return target


def fetch_label(index_entry: pd.Series, output_root: Path) -> Path:
    archive_path = Path(index_entry.archive_path)
    member = PurePosixPath(index_entry.label_member)
    patient = str(index_entry.patient_id)
    if member.is_absolute() or ".." in member.parts or member.name != f"{patient}-label.nii.gz":
        raise ValueError("Unsafe label archive member")
    target = output_root.joinpath(*member.parts)
    with zipfile.ZipFile(archive_path) as archive:
        record = archive.getinfo(index_entry.label_member)
        if target.is_file() and target.stat().st_size == record.file_size:
            # A size check alone is not proof of CRC integrity; check full CRC.
            crc = 0
            with target.open("rb") as source:
                for block in iter(lambda: source.read(1024 * 1024), b""):
                    crc = zlib.crc32(block, crc)
            if (crc & 0xFFFFFFFF) == record.CRC:
                return target
        target.parent.mkdir(parents=True, exist_ok=True)
        temp = target.with_name(target.name + ".part")
        try:
            with archive.open(index_entry.label_member) as src, temp.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            _expect(temp.stat().st_size == record.file_size, "Label extraction incomplete")
            temp.replace(target)
        except Exception:
            temp.unlink(missing_ok=True)
            raise
    return target


def validate_pair(ct_path: Path, label_path: Path, info: pd.DataFrame, patient_id: str) -> dict[str, Any]:
    """Validate image/annotation geometry and fracture instance identifiers."""
    import numpy as np
    import nibabel as nib

    ct = nib.load(str(ct_path))
    label = nib.load(str(label_path))
    _expect(ct.ndim == label.ndim == 3, "CT and annotation must be 3D")
    _expect(ct.shape == label.shape, "CT/label shape mismatch")
    _expect(np.allclose(ct.header.get_zooms()[:3], label.header.get_zooms()[:3], rtol=1e-5, atol=1e-4), "Voxel spacing mismatch")
    _expect(np.isfinite(ct.affine).all() and np.isfinite(label.affine).all() and np.allclose(ct.affine, label.affine, rtol=1e-5, atol=1e-3), "Affine mismatch")
    # Read label data only; avoid a second full CT array allocation during verification.
    mask = label.get_fdata(dtype=np.float32, caching="unchanged")
    _expect(np.isfinite(mask).all(), "Non-finite annotation values")
    values = np.unique(mask)
    _expect(np.all(values >= 0) and np.all(values == np.rint(values)), "Invalid label identifiers")
    present = {int(v) for v in values if v > 0}
    known = set(info.loc[(info.public_id == patient_id) & info.label_id.gt(0), "label_id"].astype(int))
    _expect(present == known, f"Annotation/metadata fracture ID mismatch: {sorted(present ^ known)}")
    return {"patient_id": patient_id, "ct_shape": ct.shape, "label_shape": label.shape,
            "fracture_instances": len(present), "metadata_match": True}


def _read_index(layout: Layout, filename: str) -> pd.DataFrame:
    path = layout.metadata / filename
    _expect(path.is_file(), f"Required index missing: {path}")
    return pd.read_csv(path, dtype={"patient_id": str})


def retrieve_patient(layout: Layout, session: requests.Session, patient_id: str, check_nifti: bool = True) -> dict[str, Any]:
    info = read_metadata(layout)
    ct_index = _read_index(layout, "ribfrac_ct_file_index_500.csv")
    label_index = _read_index(layout, "ribfrac_label_file_index_500.csv")
    ct_row = ct_index.loc[ct_index.patient_id == patient_id]
    label_row = label_index.loc[label_index.patient_id == patient_id]
    _expect(len(ct_row) == len(label_row) == 1, f"Patient not present exactly once in both indexes: {patient_id}")
    ct_row, label_row = ct_row.iloc[0], label_row.iloc[0]
    _expect(ct_row.source_partition == label_row.source_partition, "Source partition mismatch")
    source = SOURCES[ct_row.source_partition]
    target = layout.images / f"{patient_id}-image.nii.gz"
    image = fetch_ct(RangeReader(source.url(source.ct_filename), session), ct_row, target)
    label = fetch_label(label_row, layout.labels)
    report = {"patient_id": patient_id, "source_partition": ct_row.source_partition,
              "ct_path": str(image), "label_path": str(label)}
    if check_nifti:
        report.update(validate_pair(image, label, info, patient_id))
    LOG.info("Retrieved pair for %s", patient_id)
    return report


def verify_existing_split(path: Path, patient_ids: set[str]) -> pd.DataFrame:
    """Read an AUTHORITATIVE split; never create or replace a split."""
    _expect(path.is_file(), f"Existing split not found: {path}")
    df = pd.read_csv(path, dtype={"patient_id": str})
    _expect({"patient_id", "split"} <= set(df.columns), "Split needs patient_id,split columns")
    df = df.copy()
    df["split"] = df["split"].str.lower().str.strip().replace({"val": "validation"})
    _expect(len(df) == 500 and df.patient_id.nunique() == 500, "Split requires 500 unique patients")
    _expect(set(df.patient_id) == patient_ids, "Split patient IDs differ from metadata registry")
    _expect(df["split"].value_counts().to_dict() == EXPECTED_SPLITS, "Split sizes differ from 350/75/75")
    return df


def build_manifest(layout: Layout, split_path: Path) -> Path:
    info = read_metadata(layout)
    patient_ids = set(info.public_id)
    split = verify_existing_split(split_path, patient_ids)
    registry = info[["public_id", "source_partition"]].drop_duplicates().rename(columns={"public_id": "patient_id"})
    if "source_partition" in split.columns:
        check = split.merge(registry, on="patient_id", suffixes=("_split", "_actual"), validate="one_to_one")
        _expect((check.source_partition_split == check.source_partition_actual).all(), "Source mismatch in saved split")
    manifest = registry.merge(split[["patient_id", "split"]], on="patient_id", validate="one_to_one")
    ct = _read_index(layout, "ribfrac_ct_file_index_500.csv")
    labels = _read_index(layout, "ribfrac_label_file_index_500.csv")
    _expect(len(ct) == len(labels) == 500, "Expected 500 CT and label index rows")
    ct = ct.rename(columns={"filename": "ct_member", "compressed_size": "ct_compressed_size",
                            "uncompressed_size": "ct_uncompressed_size", "local_header_offset": "ct_local_header_offset",
                            "compression_method": "ct_compression_method", "crc32": "ct_crc32"})
    labels = labels.rename(columns={"archive_path": "label_archive_path"})
    manifest = manifest.merge(ct, on=["patient_id", "source_partition"], validate="one_to_one")
    manifest = manifest.merge(labels, on=["patient_id", "source_partition"], validate="one_to_one")
    counts = pd.read_csv(layout.metadata / "patient_annotation_table_500.csv", dtype={"public_id": str})
    counts = counts.rename(columns={"public_id": "patient_id"})
    manifest = manifest.merge(counts, on=["patient_id", "source_partition"], validate="one_to_one")
    manifest["ct_archive_url"] = manifest.source_partition.map(lambda name: SOURCES[name].url(SOURCES[name].ct_filename))
    manifest["has_ct"] = manifest.ct_member.notna() & manifest.ct_archive_url.notna()
    manifest["has_label"] = manifest.label_member.notna() & manifest.label_archive_path.notna()
    _expect(len(manifest) == 500 and manifest.patient_id.nunique() == 500, "Incomplete final patient manifest")
    _expect(manifest.has_ct.all() and manifest.has_label.all(), "Missing image or annotation index")
    columns = ["patient_id", "source_partition", "split", "ct_archive_url", "ct_member",
               "ct_compressed_size", "ct_uncompressed_size", "ct_local_header_offset",
               "ct_compression_method", "ct_crc32", "label_archive_path", "label_member",
               "label_filename", "has_ct", "has_label", "number_of_annotations", "number_of_fractures",
               "number_of_classified_fractures", "number_of_unknown_subtypes"]
    path = layout.metadata / "ribfrac_patient_manifest.csv"
    # Never overwrite silently: mismatching assignments must be reconciled first.
    if path.is_file():
        old = pd.read_csv(path, dtype={"patient_id": str})
        old_split = dict(zip(old.patient_id, old.split))
        new_split = dict(zip(manifest.patient_id, manifest.split))
        _expect(old_split == new_split, "Existing patient manifest has different split assignments")
    manifest[columns].sort_values("patient_id").to_csv(path, index=False)
    LOG.info("Saved patient manifest: %s", path)
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/kaggle/working"), help="Output/data workspace (default: /kaggle/working)")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("metadata", help="Download and verify three Zenodo CSV metadata files")
    sub.add_parser("labels", help="Download full annotation ZIP archives and verify 500 files")
    sub.add_parser("index-ct", help="Index remote CT ZIP/ZIP64 members with HTTP Range requests")
    m = sub.add_parser("manifest", help="Create patient manifest with supplied authoritative split")
    m.add_argument("--split-csv", type=Path, required=True, help="Existing 500-patient patient_split_500.csv; never auto-generated")
    f = sub.add_parser("fetch", help="Acquire an individual patient CT and label")
    f.add_argument("--patient", required=True, help="Patient ID such as RibFrac128")
    f.add_argument("--skip-nifti-check", action="store_true", help="Skip loading NIfTI arrays for validation")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    layout = Layout(args.root.expanduser().resolve())
    layout.mkdirs()
    with requests.Session() as session:
        if args.command == "metadata":
            acquire_metadata(layout, session)
        elif args.command == "labels":
            acquire_labels(layout, session)
        elif args.command == "index-ct":
            index_remote_ct(layout, session)
        elif args.command == "manifest":
            build_manifest(layout, args.split_csv)
        elif args.command == "fetch":
            print(retrieve_patient(layout, session, args.patient, not args.skip_nifti_check))
    return 0


if __name__ == "__main__":
    sys.exit(main())
