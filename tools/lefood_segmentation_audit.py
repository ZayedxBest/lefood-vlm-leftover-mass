#!/usr/bin/env python3
"""
LeFood segmentation audit and human-mask evaluation tool.

Purpose
-------
This script tests whether the frozen LeFood segmented/muted representation is
itself defective, rather than spending more money rerunning VLM calls. It keeps
human visual review and optional human mask annotation separate from protected
mass truth and VLM outcomes. Only after ratings are frozen may an optional
row-level effects CSV be joined for correlation analysis.

Commands
--------
1) Build an audit manifest from paired raw/segmented image folders:

   python lefood_segmentation_audit.py make-manifest \
       --raw-dir ".../raw_composites" \
       --segmented-dir ".../segmented_composites" \
       --mask-dir ".../predicted_masks" \
       --output-dir ".../segmentation_audit" \
       --split-composites

2) Review raw versus segmented images locally (no API calls, no truth shown):

   python lefood_segmentation_audit.py review \
       --manifest ".../segmentation_audit/audit_manifest.csv" \
       --ratings ".../segmentation_audit/ratings_zayed.csv" \
       --reviewer "zayed" --seed 20260822

3) Optionally create blinded human food masks for IoU/Dice:

   python lefood_segmentation_audit.py annotate \
       --manifest ".../segmentation_audit/audit_manifest.csv" \
       --gold-mask-dir ".../segmentation_audit/gold_masks" \
       --reviewer "zayed" --seed 20260822

4) Optionally generate oracle-mask diagnostic renderings (still no API calls):

   python lefood_segmentation_audit.py render-oracle \
       --manifest ".../segmentation_audit/audit_manifest.csv" \
       --gold-mask-dir ".../segmentation_audit/gold_masks/zayed" \
       --output-dir ".../segmentation_audit/oracle_renderings"

5) Generate a frozen report:

   python lefood_segmentation_audit.py report \
       --manifest ".../segmentation_audit/audit_manifest.csv" \
       --ratings ".../segmentation_audit/ratings_zayed.csv" \
       --gold-mask-dir ".../segmentation_audit/gold_masks/zayed" \
       --output-dir ".../segmentation_audit/report"

Optional post-freeze VLM-effect join (never load this during visual review):

   python lefood_segmentation_audit.py report ... \
       --effects-csv ".../segmentation_effects_private.csv"

The effects CSV may contain either:
  * segmentation_penalty_g, or
  * raw_abs_error_g and segmented_abs_error_g, or
  * truth_g, raw_prediction_g, and segmented_prediction_g.
It should also contain pair_id (preferred) or item_id, plus optional model_id and
view_setup. Positive segmentation_penalty_g means segmented was worse.

Dependencies
------------
Python 3.10+, Pillow, pandas, numpy. Matplotlib is optional for plots. Tkinter
normally ships with Windows Python. This script makes no network/API calls.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import os
import random
import re
import shutil
import statistics
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, MutableMapping, Sequence

try:
    import numpy as np
    import pandas as pd
    from PIL import Image, ImageChops, ImageDraw, ImageEnhance, ImageOps
except ImportError as exc:  # pragma: no cover - clear runtime guidance
    raise SystemExit(
        "Missing dependency. Install with: pip install pillow pandas numpy"
    ) from exc


SCRIPT_VERSION = "1.0.0"
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
STATUS_ORDER = {"pass": 0, "minor": 1, "major": 2, "fail": 3}
STATUS_LABELS = {
    "pass": "Pass — no meaningful defect",
    "minor": "Minor — visible defect unlikely to change grams",
    "major": "Major — likely to change the mass estimate",
    "fail": "Fail — unusable, badly misaligned, or most food lost",
}
SCORE_FIELDS = [
    "food_preservation",
    "nonfood_suppression",
    "boundary_integrity",
    "scale_context_visibility",
    "mass_estimation_usability",
]
SCORE_LABELS = {
    "food_preservation": "Food preservation",
    "nonfood_suppression": "Non-food suppression",
    "boundary_integrity": "Boundary integrity",
    "scale_context_visibility": "Scale/context visibility",
    "mass_estimation_usability": "Usability for gram estimation",
}
SCORE_ANCHOR = "0 unusable · 1 major error · 2 noticeable error · 3 minor error · 4 excellent"
ISSUE_FLAGS = [
    ("missed_entire_food", "Missed an entire food region"),
    ("missed_small_leftovers", "Missed small leftovers"),
    ("missed_sauce_or_thin_residue", "Missed sauce or thin residue"),
    ("missed_crumbs", "Missed crumbs"),
    ("plate_or_bowl_marked_as_food", "Plate/bowl marked as food"),
    ("checkerboard_or_scale_cue_removed", "Checkerboard/scale cue removed or obscured"),
    ("container_boundary_removed", "Plate/container boundary removed"),
    ("shadow_or_reflection_marked_as_food", "Shadow/reflection marked as food"),
    ("mask_holes_or_fragmentation", "Mask holes or fragmentation"),
    ("excessive_context_muting", "Context muted too aggressively"),
    ("under_segmentation", "Under-segmentation"),
    ("over_segmentation", "Over-segmentation"),
    ("raw_segmented_misalignment", "Raw/segmented misalignment"),
    ("other", "Other issue"),
]
RATING_COLUMNS = [
    "schema_version",
    "script_version",
    "reviewer_id",
    "item_id",
    "pair_id",
    "sample_id",
    "panel_role",
    "reviewed_at_utc",
    "raw_sha256",
    "segmented_sha256",
    "mask_sha256",
    "visible_food_present",
    *SCORE_FIELDS,
    "overall_status",
    "would_trust_for_mass",
    "issue_flags",
    "notes",
]


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def combined_directory_hash(directory: Path, suffixes: set[str] | None = None) -> str | None:
    if not directory.exists():
        return None
    digest = hashlib.sha256()
    files = [p for p in directory.rglob("*") if p.is_file()]
    if suffixes is not None:
        files = [p for p in files if p.suffix.lower() in suffixes]
    for path in sorted(files, key=lambda p: p.relative_to(directory).as_posix().lower()):
        rel = path.relative_to(directory).as_posix()
        digest.update(rel.encode("utf-8"))
        digest.update(b"\0")
        digest.update(sha256_file(path).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def atomic_write_dataframe(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    os.close(fd)
    temp_path = Path(temp_name)
    try:
        df.to_csv(temp_path, index=False, lineterminator="\n")
        os.replace(temp_path, path)
    finally:
        if temp_path.exists():
            temp_path.unlink(missing_ok=True)


def atomic_write_text(text: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    os.close(fd)
    temp_path = Path(temp_name)
    try:
        temp_path.write_text(text, encoding="utf-8")
        os.replace(temp_path, path)
    finally:
        if temp_path.exists():
            temp_path.unlink(missing_ok=True)


def atomic_write_json(value: Any, path: Path) -> None:
    atomic_write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n", path)


def load_table(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path, dtype=str, keep_default_na=False)
    if suffix in {".jsonl", ".ndjson"}:
        return pd.read_json(path, lines=True, dtype=False).fillna("")
    if suffix == ".json":
        value = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(value, list):
            return pd.DataFrame(value).fillna("")
        if isinstance(value, dict):
            for key in ("items", "records", "samples", "rows"):
                if isinstance(value.get(key), list):
                    return pd.DataFrame(value[key]).fillna("")
        raise ValueError(f"Cannot find a list of records in JSON file: {path}")
    raise ValueError(f"Unsupported table format: {path}")


def resolve_manifest_path(value: Any, manifest_path: Path) -> Path | None:
    text = str(value or "").strip()
    if not text:
        return None
    path = Path(text).expanduser()
    if not path.is_absolute():
        path = (manifest_path.parent / path).resolve()
    return path


def safe_relative(path: Path, base: Path) -> str:
    try:
        return path.resolve().relative_to(base.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def list_images(directory: Path, include_regex: str | None = None) -> list[Path]:
    if not directory.exists():
        raise FileNotFoundError(directory)
    pattern = re.compile(include_regex, re.IGNORECASE) if include_regex else None
    paths: list[Path] = []
    for path in directory.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            rel = path.relative_to(directory).as_posix()
            if pattern is None or pattern.search(rel):
                paths.append(path)
    return sorted(paths, key=lambda p: p.relative_to(directory).as_posix().lower())


_NORMALIZE_TOKENS = {
    "raw",
    "rgb",
    "image",
    "img",
    "seg",
    "segmented",
    "muted",
    "render",
    "rendered",
    "foodseg",
    "refined",
    "mask",
    "binary",
    "prediction",
    "pred",
    "composite",
}


def normalize_match_key(path: Path, root: Path) -> str:
    rel = path.relative_to(root).with_suffix("").as_posix().lower()
    tokens = re.split(r"[^a-z0-9]+", rel)
    kept = [token for token in tokens if token and token not in _NORMALIZE_TOKENS]
    return "_".join(kept)


def infer_view_setup(text: str) -> str:
    value = text.lower()
    if any(token in value for token in ("post_only", "after_only", "afteronly", "postonly")):
        return "post_only"
    if any(token in value for token in ("pre_post", "before_after", "beforeafter", "prepost")):
        return "pre_post"
    return "unknown"


def infer_pair_id(text: str) -> str:
    value = text.lower()
    for token in (
        "post_only",
        "after_only",
        "afteronly",
        "postonly",
        "pre_post",
        "before_after",
        "beforeafter",
        "prepost",
        "raw",
        "segmented",
        "muted",
        "composite",
    ):
        value = value.replace(token, "_")
    value = re.sub(r"[^a-z0-9]+", "_", value).strip("_")
    return value or sha256_text(text)[:16]


def build_unique_index(paths: Sequence[Path], root: Path) -> tuple[dict[str, Path], dict[str, list[str]]]:
    index: dict[str, Path] = {}
    collisions: dict[str, list[str]] = defaultdict(list)
    for path in paths:
        key = normalize_match_key(path, root)
        if key in index:
            collisions[key].append(str(index[key]))
            collisions[key].append(str(path))
        else:
            index[key] = path
    for key in list(collisions):
        collisions[key] = sorted(set(collisions[key]))
        index.pop(key, None)
    return index, collisions


def pair_source_images(
    raw_dir: Path,
    segmented_dir: Path,
    mask_dir: Path | None,
    include_regex: str | None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    raw_paths = list_images(raw_dir, include_regex)
    segmented_paths = list_images(segmented_dir, include_regex)
    mask_paths = list_images(mask_dir, include_regex) if mask_dir else []

    raw_index, raw_collisions = build_unique_index(raw_paths, raw_dir)
    seg_index, seg_collisions = build_unique_index(segmented_paths, segmented_dir)
    mask_index, mask_collisions = build_unique_index(mask_paths, mask_dir) if mask_dir else ({}, {})

    common = sorted(set(raw_index) & set(seg_index))
    records: list[dict[str, Any]] = []
    for key in common:
        record: dict[str, Any] = {
            "source_key": key,
            "sample_id": key,
            "pair_id": infer_pair_id(key),
            "view_setup": infer_view_setup(key),
            "raw_path": raw_index[key],
            "segmented_path": seg_index[key],
            "mask_path": mask_index.get(key),
        }
        records.append(record)

    audit = {
        "script_version": SCRIPT_VERSION,
        "created_at_utc": utc_now(),
        "raw_count": len(raw_paths),
        "segmented_count": len(segmented_paths),
        "mask_count": len(mask_paths),
        "paired_count": len(records),
        "unmatched_raw_keys": sorted(set(raw_index) - set(seg_index)),
        "unmatched_segmented_keys": sorted(set(seg_index) - set(raw_index)),
        "unmatched_mask_keys": sorted(set(mask_index) - set(raw_index)),
        "raw_collisions": raw_collisions,
        "segmented_collisions": seg_collisions,
        "mask_collisions": mask_collisions,
    }
    return records, audit


def image_bytes_hash(image: Image.Image) -> str:
    normalized = image.convert("RGB")
    digest = hashlib.sha256()
    digest.update(f"{normalized.width}x{normalized.height}|RGB|".encode("ascii"))
    digest.update(normalized.tobytes())
    return digest.hexdigest()


def mask_bytes_hash(image: Image.Image) -> str:
    normalized = image.convert("L")
    digest = hashlib.sha256()
    digest.update(f"{normalized.width}x{normalized.height}|L|".encode("ascii"))
    digest.update(normalized.tobytes())
    return digest.hexdigest()


def image_difference_stats(left: Image.Image, right: Image.Image) -> tuple[float, float, int]:
    if left.size != right.size:
        return float("inf"), float("inf"), 255
    a = np.asarray(left.convert("RGB"), dtype=np.int16)
    b = np.asarray(right.convert("RGB"), dtype=np.int16)
    diff = np.abs(a - b).astype(np.float32)
    return float(diff.mean()), float(np.quantile(diff, 0.99)), int(diff.max())


def images_near_equal(left: Image.Image, right: Image.Image) -> bool:
    mean_diff, p99_diff, max_diff = image_difference_stats(left, right)
    return mean_diff <= 1.0 and p99_diff <= 4.0 and max_diff <= 24


def open_verified_pair(raw_path: Path, segmented_path: Path) -> tuple[Image.Image, Image.Image]:
    raw = ImageOps.exif_transpose(Image.open(raw_path)).convert("RGB")
    segmented = ImageOps.exif_transpose(Image.open(segmented_path)).convert("RGB")
    if raw.size != segmented.size:
        raise ValueError(
            f"Raw/segmented size mismatch: {raw_path} {raw.size} vs {segmented_path} {segmented.size}"
        )
    return raw, segmented


def open_optional_mask(mask_path: Path | None, expected_size: tuple[int, int]) -> Image.Image | None:
    if mask_path is None:
        return None
    mask = ImageOps.exif_transpose(Image.open(mask_path)).convert("L")
    if mask.size != expected_size:
        raise ValueError(f"Mask size mismatch: {mask_path} {mask.size} vs expected {expected_size}")
    return mask


def save_png_lossless(image: Image.Image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, format="PNG", optimize=False, compress_level=6)


def _split_halves(image: Image.Image) -> tuple[Image.Image, Image.Image]:
    width, height = image.size
    if width < 2:
        raise ValueError(f"Cannot split image with width {width}")
    midpoint = width // 2
    return image.crop((0, 0, midpoint, height)), image.crop((midpoint, 0, width, height))


def materialize_audit_manifest(
    paired_records: Sequence[Mapping[str, Any]],
    output_dir: Path,
    split_composites: bool,
    deduplicate_panels: bool,
    allow_mask_conflicts: bool,
) -> tuple[pd.DataFrame, list[str]]:
    images_dir = output_dir / "audit_images"
    warnings: list[str] = []
    rows_by_key: dict[str, dict[str, Any]] = {}

    for record in paired_records:
        raw_path = Path(record["raw_path"])
        segmented_path = Path(record["segmented_path"])
        mask_path = Path(record["mask_path"]) if record.get("mask_path") else None
        raw, segmented = open_verified_pair(raw_path, segmented_path)
        mask = open_optional_mask(mask_path, raw.size)

        if split_composites:
            raw_parts = _split_halves(raw)
            seg_parts = _split_halves(segmented)
            mask_parts = _split_halves(mask) if mask is not None else (None, None)
            view_setup = str(record.get("view_setup", "unknown"))
            if view_setup == "post_only":
                roles = ("after", "after")
            elif view_setup == "pre_post":
                roles = ("before", "after")
            else:
                left_equals_right = image_bytes_hash(raw_parts[0]) == image_bytes_hash(raw_parts[1])
                roles = ("after", "after") if left_equals_right else ("before", "after")
            parts = list(zip(("A", "B"), roles, raw_parts, seg_parts, mask_parts))
        else:
            parts = [("composite", "composite", raw, segmented, mask)]

        for panel_name, panel_role, raw_part, seg_part, mask_part in parts:
            raw_pixel_hash = image_bytes_hash(raw_part)
            seg_pixel_hash = image_bytes_hash(seg_part)
            mask_pixel_hash = mask_bytes_hash(mask_part) if mask_part is not None else ""
            item_seed = (
                f"{record.get('pair_id', '')}|{raw_pixel_hash}|{seg_pixel_hash}|{panel_role}"
            )
            item_id = sha256_text(item_seed)[:20]
            if deduplicate_panels:
                if split_composites and panel_role in {"before", "after"}:
                    dedupe_key = f"{record.get('pair_id', '')}:{panel_role}"
                else:
                    dedupe_key = f"{record.get('pair_id', '')}:{raw_pixel_hash}"
            else:
                dedupe_key = f"{record['source_key']}:{panel_name}"

            existing = rows_by_key.get(dedupe_key)
            if existing is not None:
                existing_raw_path = output_dir / str(existing["raw_path"])
                existing_seg_path = output_dir / str(existing["segmented_path"])
                if existing["raw_pixel_sha256"] != raw_pixel_hash:
                    existing_raw = Image.open(existing_raw_path).convert("RGB")
                    message = (
                        f"Same pair/panel role produced different raw pixels: {record['source_key']} {panel_name}. "
                        f"Existing item {existing['item_id']}."
                    )
                    if not images_near_equal(existing_raw, raw_part) and not allow_mask_conflicts:
                        raise ValueError(message)
                    warnings.append(message + " Treated as the same panel after tolerance check.")
                if existing["segmented_pixel_sha256"] != seg_pixel_hash:
                    existing_seg = Image.open(existing_seg_path).convert("RGB")
                    message = (
                        f"Same pair/panel role produced different segmented pixels: {record['source_key']} {panel_name}. "
                        f"Existing item {existing['item_id']}."
                    )
                    if not images_near_equal(existing_seg, seg_part) and not allow_mask_conflicts:
                        raise ValueError(message)
                    warnings.append(message + " Treated as the same panel after tolerance check.")
                if mask_pixel_hash and existing.get("mask_pixel_sha256") and existing["mask_pixel_sha256"] != mask_pixel_hash:
                    message = (
                        f"Same pair/panel role produced different predicted masks: {record['source_key']} {panel_name}. "
                        f"Existing item {existing['item_id']}."
                    )
                    if not allow_mask_conflicts:
                        raise ValueError(message)
                    warnings.append(message)
                existing["source_keys"] = ";".join(
                    sorted(set(filter(None, existing["source_keys"].split(";"))) | {str(record["source_key"])})
                )
                existing["view_setups"] = ";".join(
                    sorted(set(filter(None, existing["view_setups"].split(";"))) | {str(record["view_setup"])})
                )
                if panel_role == "after":
                    existing["panel_role"] = "after"
                continue

            raw_out = images_dir / "raw" / f"{item_id}.png"
            seg_out = images_dir / "segmented" / f"{item_id}.png"
            mask_out = images_dir / "predicted_masks" / f"{item_id}.png" if mask_part is not None else None
            save_png_lossless(raw_part, raw_out)
            save_png_lossless(seg_part, seg_out)
            if mask_part is not None and mask_out is not None:
                save_png_lossless(mask_part, mask_out)

            row = {
                "schema_version": "lefood-segmentation-audit-manifest-1.0",
                "script_version": SCRIPT_VERSION,
                "item_id": item_id,
                "pair_id": str(record.get("pair_id", "")),
                "sample_id": str(record.get("sample_id", "")),
                "panel_role": panel_role,
                "source_panel": panel_name,
                "view_setup": str(record.get("view_setup", "unknown")),
                "view_setups": str(record.get("view_setup", "unknown")),
                "source_key": str(record.get("source_key", "")),
                "source_keys": str(record.get("source_key", "")),
                "raw_path": safe_relative(raw_out, output_dir),
                "segmented_path": safe_relative(seg_out, output_dir),
                "mask_path": safe_relative(mask_out, output_dir) if mask_out else "",
                "raw_sha256": sha256_file(raw_out),
                "segmented_sha256": sha256_file(seg_out),
                "mask_sha256": sha256_file(mask_out) if mask_out else "",
                "raw_pixel_sha256": raw_pixel_hash,
                "segmented_pixel_sha256": seg_pixel_hash,
                "mask_pixel_sha256": mask_pixel_hash,
                "source_raw_composite": str(raw_path.resolve()),
                "source_segmented_composite": str(segmented_path.resolve()),
                "source_mask_composite": str(mask_path.resolve()) if mask_path else "",
            }
            rows_by_key[dedupe_key] = row

    df = pd.DataFrame(list(rows_by_key.values()))
    if df.empty:
        raise ValueError("No audit items were created")
    role_rank = {"after": 0, "before": 1, "composite": 2, "unknown": 3}
    df["_role_rank"] = df["panel_role"].map(role_rank).fillna(9)
    df = df.sort_values(["pair_id", "_role_rank", "item_id"]).drop(columns=["_role_rank"]).reset_index(drop=True)
    return df, warnings


def validate_manifest(df: pd.DataFrame, manifest_path: Path, verify_hashes: bool = True) -> pd.DataFrame:
    required = {"item_id", "raw_path", "segmented_path"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Manifest is missing required columns: {missing}")
    if df["item_id"].duplicated().any():
        duplicates = df.loc[df["item_id"].duplicated(keep=False), "item_id"].tolist()
        raise ValueError(f"Manifest item_id values are not unique: {duplicates[:10]}")

    normalized = df.copy().fillna("")
    for index, row in normalized.iterrows():
        for field in ("raw_path", "segmented_path"):
            path = resolve_manifest_path(row[field], manifest_path)
            if path is None or not path.exists():
                raise FileNotFoundError(f"Manifest row {index} missing {field}: {row[field]}")
        mask_path = resolve_manifest_path(row.get("mask_path", ""), manifest_path)
        if mask_path is not None and not mask_path.exists():
            raise FileNotFoundError(f"Manifest row {index} missing mask_path: {row.get('mask_path')}")

        if verify_hashes:
            for field, hash_field in (
                ("raw_path", "raw_sha256"),
                ("segmented_path", "segmented_sha256"),
                ("mask_path", "mask_sha256"),
            ):
                expected = str(row.get(hash_field, "")).strip()
                path = resolve_manifest_path(row.get(field, ""), manifest_path)
                if expected and path is not None:
                    actual = sha256_file(path)
                    if actual != expected:
                        raise ValueError(
                            f"Hash mismatch for item {row['item_id']} {field}: expected {expected}, got {actual}"
                        )
    return normalized


def command_make_manifest(args: argparse.Namespace) -> int:
    raw_dir = Path(args.raw_dir).expanduser().resolve()
    segmented_dir = Path(args.segmented_dir).expanduser().resolve()
    mask_dir = Path(args.mask_dir).expanduser().resolve() if args.mask_dir else None
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    paired, pairing_audit = pair_source_images(raw_dir, segmented_dir, mask_dir, args.include_regex)
    if not paired:
        raise SystemExit(
            "No raw/segmented pairs were found. Check folder contents and naming. "
            "Files are paired by normalized relative filename."
        )
    manifest, warnings = materialize_audit_manifest(
        paired,
        output_dir,
        split_composites=args.split_composites,
        deduplicate_panels=not args.keep_duplicates,
        allow_mask_conflicts=args.allow_conflicts,
    )
    manifest_path = output_dir / "audit_manifest.csv"
    atomic_write_dataframe(manifest, manifest_path)
    pairing_audit["manifest_item_count"] = int(len(manifest))
    pairing_audit["split_composites"] = bool(args.split_composites)
    pairing_audit["deduplicated_panels"] = not bool(args.keep_duplicates)
    pairing_audit["warnings"] = warnings
    pairing_audit["manifest_sha256"] = sha256_file(manifest_path)
    atomic_write_json(pairing_audit, output_dir / "manifest_build_audit.json")

    print(f"Created {len(manifest)} audit items")
    print(f"Manifest: {manifest_path}")
    print(f"Build audit: {output_dir / 'manifest_build_audit.json'}")
    if pairing_audit["unmatched_raw_keys"] or pairing_audit["unmatched_segmented_keys"]:
        print("Warning: unmatched files exist; inspect manifest_build_audit.json", file=sys.stderr)
    return 0


def load_ratings(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=RATING_COLUMNS)
    ratings = pd.read_csv(path, dtype=str, keep_default_na=False)
    for column in RATING_COLUMNS:
        if column not in ratings.columns:
            ratings[column] = ""
    return ratings[RATING_COLUMNS]


def save_or_update_rating(path: Path, rating: Mapping[str, Any]) -> None:
    ratings = load_ratings(path)
    key_mask = (ratings["reviewer_id"] == str(rating["reviewer_id"])) & (
        ratings["item_id"] == str(rating["item_id"])
    )
    if key_mask.any():
        for field in RATING_COLUMNS:
            ratings.loc[key_mask, field] = str(rating.get(field, ""))
    else:
        new_row = {field: str(rating.get(field, "")) for field in RATING_COLUMNS}
        ratings = pd.concat([ratings, pd.DataFrame([new_row])], ignore_index=True)
    ratings = ratings.sort_values(["reviewer_id", "item_id"]).reset_index(drop=True)
    atomic_write_dataframe(ratings, path)


def deterministic_order(item_ids: Iterable[str], seed: int) -> list[str]:
    return sorted(item_ids, key=lambda item: sha256_text(f"{seed}:{item}"))


def fit_image(image: Image.Image, max_width: int, max_height: int) -> Image.Image:
    copy = image.copy()
    copy.thumbnail((max_width, max_height), Image.Resampling.LANCZOS)
    return copy


def mask_to_binary(mask: Image.Image) -> np.ndarray:
    array = np.asarray(mask.convert("L"), dtype=np.uint8)
    return array > 0


def overlay_mask(raw: Image.Image, mask: Image.Image, alpha: float = 0.38) -> Image.Image:
    raw_rgb = raw.convert("RGB")
    binary = mask_to_binary(mask)
    overlay = np.asarray(raw_rgb, dtype=np.uint8).copy()
    tint = np.zeros_like(overlay)
    tint[..., 0] = 255
    overlay[binary] = np.clip(
        (1.0 - alpha) * overlay[binary].astype(float) + alpha * tint[binary].astype(float),
        0,
        255,
    ).astype(np.uint8)
    return Image.fromarray(overlay, mode="RGB")


def render_muted_context(
    raw: Image.Image,
    mask: Image.Image,
    context_retention: float = 0.22,
    background_rgb: tuple[int, int, int] = (242, 242, 242),
) -> Image.Image:
    if not 0.0 <= context_retention <= 1.0:
        raise ValueError("context_retention must be between 0 and 1")
    raw_rgb = raw.convert("RGB")
    mask_l = mask.convert("L")
    if raw_rgb.size != mask_l.size:
        raise ValueError(f"Raw/mask size mismatch: {raw_rgb.size} vs {mask_l.size}")
    array = np.asarray(raw_rgb, dtype=np.float32)
    binary = mask_to_binary(mask_l)
    background = np.asarray(background_rgb, dtype=np.float32).reshape(1, 1, 3)
    muted = context_retention * array + (1.0 - context_retention) * background
    output = np.where(binary[..., None], array, muted)
    return Image.fromarray(np.clip(np.rint(output), 0, 255).astype(np.uint8), mode="RGB")


def parse_rgb(value: str) -> tuple[int, int, int]:
    parts = [part.strip() for part in value.split(",")]
    if len(parts) != 3:
        raise argparse.ArgumentTypeError("RGB must be written as R,G,B")
    try:
        rgb = tuple(int(part) for part in parts)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("RGB components must be integers") from exc
    if any(component < 0 or component > 255 for component in rgb):
        raise argparse.ArgumentTypeError("RGB components must be between 0 and 255")
    return rgb  # type: ignore[return-value]


def concatenate_panels(left: Image.Image, right: Image.Image) -> Image.Image:
    left_rgb = left.convert("RGB")
    right_rgb = right.convert("RGB")
    if left_rgb.size != right_rgb.size:
        raise ValueError(f"Panel size mismatch: {left_rgb.size} vs {right_rgb.size}")
    output = Image.new("RGB", (left_rgb.width + right_rgb.width, left_rgb.height))
    output.paste(left_rgb, (0, 0))
    output.paste(right_rgb, (left_rgb.width, 0))
    return output


class SegmentationReviewApp:
    def __init__(
        self,
        manifest: pd.DataFrame,
        manifest_path: Path,
        ratings_path: Path,
        reviewer: str,
        seed: int,
        start_item: str | None,
    ) -> None:
        import tkinter as tk
        from tkinter import messagebox, ttk
        from PIL import ImageTk

        self.tk = tk
        self.ImageTk = ImageTk
        self.ttk = ttk
        self.messagebox = messagebox
        self.root = tk.Tk()
        self.root.title("LeFood Segmentation Audit — blind visual review")
        self.root.geometry("1680x980")
        self.root.minsize(1200, 800)

        self.manifest = manifest.set_index("item_id", drop=False)
        self.manifest_path = manifest_path
        self.ratings_path = ratings_path
        self.reviewer = reviewer
        self.seed = seed
        self.order = deterministic_order(self.manifest.index.tolist(), seed)
        if start_item and start_item in self.order:
            self.index = self.order.index(start_item)
        else:
            self.index = self._first_unrated_index()

        self.photo_refs: list[Any] = []
        self.score_vars: dict[str, tk.IntVar] = {}
        self.issue_vars: dict[str, tk.BooleanVar] = {}
        self._build_ui()
        self._load_current()

    def _first_unrated_index(self) -> int:
        ratings = load_ratings(self.ratings_path)
        rated = set(
            ratings.loc[ratings["reviewer_id"] == self.reviewer, "item_id"].astype(str).tolist()
        )
        for idx, item_id in enumerate(self.order):
            if item_id not in rated:
                return idx
        return 0

    def _build_ui(self) -> None:
        tk = self.tk
        ttk = self.ttk

        header = ttk.Frame(self.root, padding=8)
        header.pack(fill="x")
        self.progress_label = ttk.Label(header, text="", font=("Segoe UI", 12, "bold"))
        self.progress_label.pack(side="left")
        ttk.Label(
            header,
            text="Review is blind: no mass truth or VLM result is loaded.",
            foreground="#7a1f1f",
        ).pack(side="right")

        image_frame = ttk.Frame(self.root, padding=(8, 0, 8, 4))
        image_frame.pack(fill="both", expand=True)
        self.image_labels: list[Any] = []
        for column, title in enumerate(("Raw image", "Segmented / muted image", "Predicted mask overlay")):
            container = ttk.LabelFrame(image_frame, text=title, padding=4)
            container.grid(row=0, column=column, sticky="nsew", padx=4)
            label = ttk.Label(container, anchor="center")
            label.pack(fill="both", expand=True)
            self.image_labels.append(label)
            image_frame.columnconfigure(column, weight=1)
        image_frame.rowconfigure(0, weight=1)

        form = ttk.LabelFrame(self.root, text="Human quality rating", padding=8)
        form.pack(fill="x", padx=8, pady=4)

        meta = ttk.Frame(form)
        meta.grid(row=0, column=0, columnspan=6, sticky="ew", pady=(0, 4))
        ttk.Label(meta, text="Visible edible food in raw image:").pack(side="left")
        self.food_present_var = tk.StringVar(value="uncertain")
        for value, label in (("yes", "Yes"), ("no", "No / empty"), ("uncertain", "Uncertain")):
            ttk.Radiobutton(meta, text=label, value=value, variable=self.food_present_var).pack(
                side="left", padx=5
            )
        ttk.Label(meta, text="  Would you trust this representation for mass estimation?").pack(side="left")
        self.trust_var = tk.StringVar(value="uncertain")
        for value, label in (("yes", "Yes"), ("no", "No"), ("uncertain", "Uncertain")):
            ttk.Radiobutton(meta, text=label, value=value, variable=self.trust_var).pack(
                side="left", padx=5
            )

        ttk.Label(form, text=SCORE_ANCHOR, foreground="#444444").grid(
            row=1, column=0, columnspan=6, sticky="w", pady=(0, 4)
        )
        for row_idx, field in enumerate(SCORE_FIELDS, start=2):
            ttk.Label(form, text=SCORE_LABELS[field] + ":").grid(row=row_idx, column=0, sticky="w")
            variable = tk.IntVar(value=2)
            self.score_vars[field] = variable
            for score in range(5):
                ttk.Radiobutton(form, text=str(score), value=score, variable=variable).grid(
                    row=row_idx, column=score + 1, padx=10, sticky="w"
                )

        status_row = 2
        status_frame = ttk.LabelFrame(form, text="Overall status", padding=4)
        status_frame.grid(row=status_row, column=6, rowspan=5, sticky="nsew", padx=(20, 0))
        self.status_var = tk.StringVar(value="minor")
        for key in ("pass", "minor", "major", "fail"):
            ttk.Radiobutton(
                status_frame,
                text=STATUS_LABELS[key],
                value=key,
                variable=self.status_var,
            ).pack(anchor="w", pady=2)

        issues = ttk.LabelFrame(self.root, text="Observed problems (select all that apply)", padding=6)
        issues.pack(fill="x", padx=8, pady=4)
        for idx, (key, label) in enumerate(ISSUE_FLAGS):
            variable = tk.BooleanVar(value=False)
            self.issue_vars[key] = variable
            ttk.Checkbutton(issues, text=label, variable=variable).grid(
                row=idx // 4, column=idx % 4, sticky="w", padx=8, pady=1
            )
        for column in range(4):
            issues.columnconfigure(column, weight=1)

        notes_frame = ttk.Frame(self.root, padding=(8, 2))
        notes_frame.pack(fill="x")
        ttk.Label(notes_frame, text="Notes:").pack(side="left")
        self.notes = tk.Text(notes_frame, height=3, wrap="word")
        self.notes.pack(side="left", fill="x", expand=True, padx=6)

        buttons = ttk.Frame(self.root, padding=8)
        buttons.pack(fill="x")
        ttk.Button(buttons, text="← Previous", command=self.previous_item).pack(side="left")
        ttk.Button(buttons, text="Skip", command=self.next_item).pack(side="left", padx=6)
        ttk.Button(buttons, text="Save rating", command=self.save_current).pack(side="right", padx=6)
        ttk.Button(buttons, text="Save & next →", command=self.save_and_next).pack(side="right")

        self.root.bind("<Control-s>", lambda _event: self.save_and_next())
        self.root.bind("<Left>", lambda _event: self.previous_item())
        self.root.bind("<Right>", lambda _event: self.next_item())

    def _current_row(self) -> pd.Series:
        item_id = self.order[self.index]
        return self.manifest.loc[item_id]

    def _load_current(self) -> None:
        row = self._current_row()
        item_id = str(row["item_id"])
        self.progress_label.configure(
            text=(
                f"{self.index + 1}/{len(self.order)}  ·  item {item_id}  ·  "
                f"pair {row.get('pair_id', '')}  ·  panel {row.get('panel_role', 'unknown')}"
            )
        )
        raw_path = resolve_manifest_path(row["raw_path"], self.manifest_path)
        seg_path = resolve_manifest_path(row["segmented_path"], self.manifest_path)
        mask_path = resolve_manifest_path(row.get("mask_path", ""), self.manifest_path)
        assert raw_path is not None and seg_path is not None
        raw, segmented = open_verified_pair(raw_path, seg_path)
        mask = open_optional_mask(mask_path, raw.size)
        third = overlay_mask(raw, mask) if mask is not None else Image.new("RGB", raw.size, (238, 238, 238))
        if mask is None:
            draw = ImageDraw.Draw(third)
            draw.text((20, 20), "No predicted mask path in manifest", fill=(40, 40, 40))

        max_width = max(360, int((self.root.winfo_screenwidth() - 100) / 3))
        max_height = min(530, int(self.root.winfo_screenheight() * 0.50))
        photos: list[Any] = []
        for label, image in zip(self.image_labels, (raw, segmented, third)):
            fitted = fit_image(image, max_width, max_height)
            photo = self.ImageTk.PhotoImage(fitted)
            label.configure(image=photo)
            photos.append(photo)
        self.photo_refs = photos
        self._restore_existing_rating(item_id)

    def _restore_existing_rating(self, item_id: str) -> None:
        ratings = load_ratings(self.ratings_path)
        rows = ratings[
            (ratings["reviewer_id"] == self.reviewer) & (ratings["item_id"] == item_id)
        ]
        if rows.empty:
            self.food_present_var.set("uncertain")
            self.trust_var.set("uncertain")
            self.status_var.set("minor")
            for variable in self.score_vars.values():
                variable.set(2)
            for variable in self.issue_vars.values():
                variable.set(False)
            self.notes.delete("1.0", "end")
            return
        row = rows.iloc[-1]
        self.food_present_var.set(row.get("visible_food_present", "uncertain") or "uncertain")
        self.trust_var.set(row.get("would_trust_for_mass", "uncertain") or "uncertain")
        self.status_var.set(row.get("overall_status", "minor") or "minor")
        for field, variable in self.score_vars.items():
            try:
                variable.set(int(float(row.get(field, 2))))
            except (TypeError, ValueError):
                variable.set(2)
        active_issues = set(filter(None, str(row.get("issue_flags", "")).split(";")))
        for key, variable in self.issue_vars.items():
            variable.set(key in active_issues)
        self.notes.delete("1.0", "end")
        self.notes.insert("1.0", str(row.get("notes", "")))

    def _rating_record(self) -> dict[str, Any]:
        row = self._current_row()
        active_issues = [key for key, variable in self.issue_vars.items() if variable.get()]
        return {
            "schema_version": "lefood-segmentation-human-rating-1.0",
            "script_version": SCRIPT_VERSION,
            "reviewer_id": self.reviewer,
            "item_id": row["item_id"],
            "pair_id": row.get("pair_id", ""),
            "sample_id": row.get("sample_id", ""),
            "panel_role": row.get("panel_role", "unknown"),
            "reviewed_at_utc": utc_now(),
            "raw_sha256": row.get("raw_sha256", ""),
            "segmented_sha256": row.get("segmented_sha256", ""),
            "mask_sha256": row.get("mask_sha256", ""),
            "visible_food_present": self.food_present_var.get(),
            **{field: self.score_vars[field].get() for field in SCORE_FIELDS},
            "overall_status": self.status_var.get(),
            "would_trust_for_mass": self.trust_var.get(),
            "issue_flags": ";".join(active_issues),
            "notes": self.notes.get("1.0", "end").strip(),
        }

    def save_current(self) -> None:
        record = self._rating_record()
        save_or_update_rating(self.ratings_path, record)
        self.progress_label.configure(text=self.progress_label.cget("text") + "  ✓ saved")

    def save_and_next(self) -> None:
        self.save_current()
        self.next_item()

    def next_item(self) -> None:
        if self.index < len(self.order) - 1:
            self.index += 1
            self._load_current()
        else:
            self.messagebox.showinfo("Audit complete", "You reached the last item.")

    def previous_item(self) -> None:
        if self.index > 0:
            self.index -= 1
            self._load_current()

    def run(self) -> None:
        self.root.mainloop()


def command_review(args: argparse.Namespace) -> int:
    manifest_path = Path(args.manifest).expanduser().resolve()
    ratings_path = Path(args.ratings).expanduser().resolve()
    manifest = validate_manifest(load_table(manifest_path), manifest_path, verify_hashes=not args.skip_hash_check)
    if args.panel_role != "all":
        manifest = manifest[manifest.get("panel_role", "").astype(str) == args.panel_role].reset_index(drop=True)
        if manifest.empty:
            raise ValueError(f"No manifest items have panel_role={args.panel_role!r}")
    app = SegmentationReviewApp(
        manifest=manifest,
        manifest_path=manifest_path,
        ratings_path=ratings_path,
        reviewer=args.reviewer.strip(),
        seed=args.seed,
        start_item=args.start_item,
    )
    app.run()
    return 0


class GoldMaskAnnotationApp:
    def __init__(
        self,
        manifest: pd.DataFrame,
        manifest_path: Path,
        gold_mask_dir: Path,
        reviewer: str,
        seed: int,
        start_item: str | None,
        max_canvas_width: int,
        max_canvas_height: int,
    ) -> None:
        import tkinter as tk
        from tkinter import messagebox, ttk
        from PIL import ImageTk

        self.tk = tk
        self.ImageTk = ImageTk
        self.ttk = ttk
        self.messagebox = messagebox
        self.root = tk.Tk()
        self.root.title("LeFood Gold Mask Annotation — blinded to predicted mask")
        self.root.geometry("1450x920")

        self.manifest = manifest.set_index("item_id", drop=False)
        self.manifest_path = manifest_path
        self.gold_root = gold_mask_dir / reviewer
        self.gold_root.mkdir(parents=True, exist_ok=True)
        self.log_path = self.gold_root / "annotation_log.csv"
        self.reviewer = reviewer
        self.seed = seed
        self.order = deterministic_order(self.manifest.index.tolist(), seed)
        self.index = 0
        if start_item and start_item in self.order:
            self.index = self.order.index(start_item)
        else:
            for idx, item_id in enumerate(self.order):
                if not (self.gold_root / f"{item_id}.png").exists():
                    self.index = idx
                    break

        self.max_canvas_width = max_canvas_width
        self.max_canvas_height = max_canvas_height
        self.raw_original: Image.Image | None = None
        self.mask_original: Image.Image | None = None
        self.undo_mask: Image.Image | None = None
        self.display_scale = 1.0
        self.display_offset = (0, 0)
        self.photo_ref: Any = None
        self.last_point: tuple[int, int] | None = None
        self.stroke_mode = "paint"
        self._build_ui()
        self._load_current()

    def _build_ui(self) -> None:
        tk = self.tk
        ttk = self.ttk
        header = ttk.Frame(self.root, padding=8)
        header.pack(fill="x")
        self.progress_label = ttk.Label(header, text="", font=("Segoe UI", 12, "bold"))
        self.progress_label.pack(side="left")
        ttk.Label(
            header,
            text="Annotate food on RAW pixels only. Predicted masks and VLM outcomes are intentionally hidden.",
            foreground="#7a1f1f",
        ).pack(side="right")

        main = ttk.Frame(self.root, padding=8)
        main.pack(fill="both", expand=True)
        self.canvas = tk.Canvas(main, bg="#dddddd", cursor="crosshair")
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<ButtonPress-1>", self._paint_start)
        self.canvas.bind("<B1-Motion>", self._paint_drag)
        self.canvas.bind("<ButtonRelease-1>", self._paint_end)
        self.canvas.bind("<ButtonPress-3>", self._erase_start)
        self.canvas.bind("<B3-Motion>", self._erase_drag)
        self.canvas.bind("<ButtonRelease-3>", self._paint_end)

        controls = ttk.Frame(self.root, padding=8)
        controls.pack(fill="x")
        ttk.Label(controls, text="Brush size (original pixels):").pack(side="left")
        self.brush_var = tk.IntVar(value=24)
        ttk.Scale(controls, from_=2, to=150, variable=self.brush_var, orient="horizontal").pack(
            side="left", fill="x", expand=True, padx=8
        )
        ttk.Button(controls, text="Clear", command=self.clear_mask).pack(side="left", padx=4)
        ttk.Button(controls, text="Undo stroke", command=self.undo).pack(side="left", padx=4)
        ttk.Button(controls, text="← Previous", command=self.previous_item).pack(side="left", padx=4)
        ttk.Button(controls, text="Save & next →", command=self.save_and_next).pack(side="right", padx=4)
        ttk.Button(controls, text="Save", command=self.save_current).pack(side="right", padx=4)

        instructions = (
            "Left-drag paints food. Right-drag erases. Leave the mask empty for a true zero-food image, "
            "then save. Include all visible edible residue; exclude plates, bowls, checkerboard, utensils, "
            "packaging, shadows, and reflections."
        )
        ttk.Label(self.root, text=instructions, padding=(8, 0, 8, 8), wraplength=1350).pack(fill="x")

    def _current_row(self) -> pd.Series:
        return self.manifest.loc[self.order[self.index]]

    def _load_current(self) -> None:
        row = self._current_row()
        item_id = str(row["item_id"])
        raw_path = resolve_manifest_path(row["raw_path"], self.manifest_path)
        assert raw_path is not None
        self.raw_original = ImageOps.exif_transpose(Image.open(raw_path)).convert("RGB")
        mask_path = self.gold_root / f"{item_id}.png"
        if mask_path.exists():
            mask = Image.open(mask_path).convert("L")
            if mask.size != self.raw_original.size:
                raise ValueError(f"Existing gold mask size mismatch: {mask_path}")
            self.mask_original = mask
        else:
            self.mask_original = Image.new("L", self.raw_original.size, 0)
        self.undo_mask = None
        self.progress_label.configure(
            text=(
                f"{self.index + 1}/{len(self.order)} · item {item_id} · pair {row.get('pair_id', '')} · "
                f"panel {row.get('panel_role', 'unknown')}"
            )
        )
        self._render_canvas()

    def _render_canvas(self) -> None:
        assert self.raw_original is not None and self.mask_original is not None
        available_w = max(600, self.canvas.winfo_width() - 10)
        available_h = max(500, self.canvas.winfo_height() - 10)
        max_w = min(self.max_canvas_width, available_w)
        max_h = min(self.max_canvas_height, available_h)
        scale = min(max_w / self.raw_original.width, max_h / self.raw_original.height, 1.0)
        self.display_scale = scale
        display_size = (
            max(1, int(round(self.raw_original.width * scale))),
            max(1, int(round(self.raw_original.height * scale))),
        )
        raw_display = self.raw_original.resize(display_size, Image.Resampling.LANCZOS)
        mask_display = self.mask_original.resize(display_size, Image.Resampling.NEAREST)
        composited = overlay_mask(raw_display, mask_display, alpha=0.36)
        self.photo_ref = self.ImageTk.PhotoImage(composited)
        self.canvas.delete("all")
        canvas_w = max(self.canvas.winfo_width(), display_size[0])
        canvas_h = max(self.canvas.winfo_height(), display_size[1])
        offset_x = max(0, (canvas_w - display_size[0]) // 2)
        offset_y = max(0, (canvas_h - display_size[1]) // 2)
        self.display_offset = (offset_x, offset_y)
        self.canvas.create_image(offset_x, offset_y, image=self.photo_ref, anchor="nw")

    def _canvas_to_original(self, event: Any) -> tuple[int, int] | None:
        assert self.raw_original is not None
        x = (event.x - self.display_offset[0]) / self.display_scale
        y = (event.y - self.display_offset[1]) / self.display_scale
        if x < 0 or y < 0 or x >= self.raw_original.width or y >= self.raw_original.height:
            return None
        return int(round(x)), int(round(y))

    def _start_stroke(self, event: Any, mode: str) -> None:
        assert self.mask_original is not None
        self.undo_mask = self.mask_original.copy()
        self.stroke_mode = mode
        self.last_point = self._canvas_to_original(event)
        if self.last_point is not None:
            self._draw_segment(self.last_point, self.last_point)

    def _paint_start(self, event: Any) -> None:
        self._start_stroke(event, "paint")

    def _erase_start(self, event: Any) -> None:
        self._start_stroke(event, "erase")

    def _paint_drag(self, event: Any) -> None:
        point = self._canvas_to_original(event)
        if point is None:
            return
        if self.last_point is None:
            self.last_point = point
        self._draw_segment(self.last_point, point)
        self.last_point = point

    def _erase_drag(self, event: Any) -> None:
        self.stroke_mode = "erase"
        self._paint_drag(event)

    def _paint_end(self, _event: Any) -> None:
        self.last_point = None
        self._render_canvas()

    def _draw_segment(self, start: tuple[int, int], end: tuple[int, int]) -> None:
        assert self.mask_original is not None
        draw = ImageDraw.Draw(self.mask_original)
        width = max(1, int(self.brush_var.get()))
        fill = 255 if self.stroke_mode == "paint" else 0
        draw.line([start, end], fill=fill, width=width)
        radius = width // 2
        for x, y in (start, end):
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=fill)
        self._render_canvas()

    def clear_mask(self) -> None:
        assert self.mask_original is not None
        self.undo_mask = self.mask_original.copy()
        self.mask_original = Image.new("L", self.mask_original.size, 0)
        self._render_canvas()

    def undo(self) -> None:
        if self.undo_mask is not None:
            self.mask_original = self.undo_mask
            self.undo_mask = None
            self._render_canvas()

    def save_current(self) -> None:
        assert self.mask_original is not None
        row = self._current_row()
        item_id = str(row["item_id"])
        path = self.gold_root / f"{item_id}.png"
        binary = self.mask_original.point(lambda value: 255 if value > 0 else 0, mode="L")
        save_png_lossless(binary, path)
        log = pd.read_csv(self.log_path, dtype=str, keep_default_na=False) if self.log_path.exists() else pd.DataFrame()
        record = {
            "schema_version": "lefood-gold-mask-log-1.0",
            "script_version": SCRIPT_VERSION,
            "reviewer_id": self.reviewer,
            "item_id": item_id,
            "pair_id": row.get("pair_id", ""),
            "panel_role": row.get("panel_role", "unknown"),
            "annotated_at_utc": utc_now(),
            "raw_sha256": row.get("raw_sha256", ""),
            "gold_mask_sha256": sha256_file(path),
            "gold_positive_pixels": int(np.count_nonzero(np.asarray(binary) > 0)),
            "gold_mask_path": path.name,
        }
        if not log.empty and {"reviewer_id", "item_id"}.issubset(log.columns):
            key = (log["reviewer_id"] == self.reviewer) & (log["item_id"] == item_id)
            if key.any():
                for field, value in record.items():
                    log.loc[key, field] = str(value)
            else:
                log = pd.concat([log, pd.DataFrame([record])], ignore_index=True)
        else:
            log = pd.DataFrame([record]) if log.empty else pd.concat([log, pd.DataFrame([record])], ignore_index=True)
        atomic_write_dataframe(log, self.log_path)
        self.progress_label.configure(text=self.progress_label.cget("text") + "  ✓ saved")

    def save_and_next(self) -> None:
        self.save_current()
        if self.index < len(self.order) - 1:
            self.index += 1
            self._load_current()
        else:
            self.messagebox.showinfo("Annotation complete", "You reached the last item.")

    def previous_item(self) -> None:
        if self.index > 0:
            self.index -= 1
            self._load_current()

    def run(self) -> None:
        self.root.mainloop()


def command_annotate(args: argparse.Namespace) -> int:
    manifest_path = Path(args.manifest).expanduser().resolve()
    manifest = validate_manifest(load_table(manifest_path), manifest_path, verify_hashes=not args.skip_hash_check)
    if args.panel_role != "all":
        manifest = manifest[manifest.get("panel_role", "").astype(str) == args.panel_role].reset_index(drop=True)
        if manifest.empty:
            raise ValueError(f"No manifest items have panel_role={args.panel_role!r}")
    gold_mask_dir = Path(args.gold_mask_dir).expanduser().resolve()
    app = GoldMaskAnnotationApp(
        manifest=manifest,
        manifest_path=manifest_path,
        gold_mask_dir=gold_mask_dir,
        reviewer=args.reviewer.strip(),
        seed=args.seed,
        start_item=args.start_item,
        max_canvas_width=args.max_canvas_width,
        max_canvas_height=args.max_canvas_height,
    )
    app.run()
    return 0


def command_render_oracle(args: argparse.Namespace) -> int:
    manifest_path = Path(args.manifest).expanduser().resolve()
    manifest = validate_manifest(load_table(manifest_path), manifest_path, verify_hashes=not args.skip_hash_check)
    required = {"pair_id", "panel_role", "raw_path"}
    missing = sorted(required - set(manifest.columns))
    if missing:
        raise ValueError(f"Oracle rendering requires manifest columns: {missing}")
    gold_dir = Path(args.gold_mask_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    representations = [item.strip() for item in args.representations.split(",") if item.strip()]
    allowed = {"oracle_muted", "oracle_cutout", "oracle_overlay"}
    invalid = sorted(set(representations) - allowed)
    if invalid:
        raise ValueError(f"Unsupported representations: {invalid}; choose from {sorted(allowed)}")
    if not representations:
        raise ValueError("At least one representation is required")

    rows: list[dict[str, Any]] = []
    missing_gold: list[str] = []
    incomplete_pairs: list[str] = []
    for pair_id, group in manifest.groupby("pair_id", sort=True):
        role_rows: dict[str, pd.Series] = {}
        for role in ("before", "after"):
            matches = group[group["panel_role"].astype(str) == role]
            if not matches.empty:
                role_rows[role] = matches.iloc[0]
        if "after" not in role_rows:
            incomplete_pairs.append(str(pair_id))
            continue

        panel_images: dict[str, dict[str, Image.Image]] = {}
        pair_missing = False
        for role, row in role_rows.items():
            item_id = str(row["item_id"])
            raw_path = resolve_manifest_path(row["raw_path"], manifest_path)
            gold_path = gold_dir / f"{item_id}.png"
            if raw_path is None or not raw_path.exists():
                raise FileNotFoundError(f"Missing raw image for {item_id}")
            if not gold_path.exists():
                missing_gold.append(item_id)
                pair_missing = True
                continue
            raw = Image.open(raw_path).convert("RGB")
            gold = Image.open(gold_path).convert("L")
            if raw.size != gold.size:
                raise ValueError(f"Raw/gold mask size mismatch for {item_id}: {raw.size} vs {gold.size}")
            panel_images[role] = {
                "oracle_muted": render_muted_context(
                    raw, gold, context_retention=args.context_retention, background_rgb=args.background_rgb
                ),
                "oracle_cutout": render_muted_context(
                    raw, gold, context_retention=0.0, background_rgb=args.background_rgb
                ),
                "oracle_overlay": overlay_mask(raw, gold, alpha=args.overlay_alpha),
            }
        if pair_missing or "after" not in panel_images:
            continue

        view_panels: dict[str, tuple[str, str]] = {"post_only": ("after", "after")}
        if "before" in panel_images:
            view_panels["pre_post"] = ("before", "after")
        for representation in representations:
            for view_setup, (left_role, right_role) in view_panels.items():
                composite = concatenate_panels(
                    panel_images[left_role][representation], panel_images[right_role][representation]
                )
                sample_id = f"{pair_id}__{view_setup}__{representation}"
                out_path = output_dir / representation / f"{sample_id}.png"
                save_png_lossless(composite, out_path)
                rows.append(
                    {
                        "schema_version": "lefood-oracle-render-manifest-1.0",
                        "script_version": SCRIPT_VERSION,
                        "sample_id": sample_id,
                        "pair_id": str(pair_id),
                        "view_setup": view_setup,
                        "representation": representation,
                        "image_path": safe_relative(out_path, output_dir),
                        "image_sha256": sha256_file(out_path),
                        "width": composite.width,
                        "height": composite.height,
                        "context_retention": args.context_retention if representation == "oracle_muted" else "",
                        "background_rgb": ",".join(map(str, args.background_rgb)),
                        "overlay_alpha": args.overlay_alpha if representation == "oracle_overlay" else "",
                    }
                )

    if not rows:
        raise ValueError("No oracle composites were produced; check gold-mask coverage and pair IDs")
    output_manifest = pd.DataFrame(rows).sort_values(["pair_id", "view_setup", "representation"])
    manifest_out = output_dir / "oracle_render_manifest.csv"
    atomic_write_dataframe(output_manifest, manifest_out)
    audit = {
        "schema_version": "lefood-oracle-render-audit-1.0",
        "script_version": SCRIPT_VERSION,
        "created_at_utc": utc_now(),
        "source_manifest_sha256": sha256_file(manifest_path),
        "gold_mask_directory_sha256": combined_directory_hash(gold_dir, IMAGE_EXTENSIONS),
        "output_manifest_sha256": sha256_file(manifest_out),
        "representations": representations,
        "context_retention": args.context_retention,
        "background_rgb": list(args.background_rgb),
        "overlay_alpha": args.overlay_alpha,
        "n_composites": int(len(output_manifest)),
        "n_pairs": int(output_manifest["pair_id"].nunique()),
        "missing_gold_item_ids": sorted(set(missing_gold)),
        "incomplete_pair_ids": sorted(set(incomplete_pairs)),
        "warning": "Diagnostic images only. No VLM calls were made.",
    }
    atomic_write_json(audit, output_dir / "oracle_render_audit.json")
    print(f"Created {len(output_manifest)} oracle diagnostic composites")
    print(f"Manifest: {manifest_out}")
    return 0


def safe_float(value: Any) -> float | None:
    text = str(value or "").strip()
    if not text:
        return None
    try:
        result = float(text)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(result):
        return None
    return result


def mode_with_tie(values: Sequence[str]) -> str:
    filtered = [value for value in values if value]
    if not filtered:
        return ""
    counts = Counter(filtered)
    max_count = max(counts.values())
    winners = sorted([value for value, count in counts.items() if count == max_count])
    if len(winners) == 1:
        return winners[0]
    return "/".join(winners)


def percent_agreement(ratings: pd.DataFrame, field: str) -> dict[str, Any]:
    if ratings["reviewer_id"].nunique() < 2:
        return {"available": False, "reason": "fewer_than_two_reviewers"}
    pairs: list[float] = []
    per_item: list[float] = []
    for _, group in ratings.groupby("item_id"):
        values = [str(v) for v in group[field].tolist() if str(v) != ""]
        if len(values) < 2:
            continue
        total_pairs = 0
        agreeing_pairs = 0
        for i in range(len(values)):
            for j in range(i + 1, len(values)):
                total_pairs += 1
                agreeing_pairs += int(values[i] == values[j])
        if total_pairs:
            value = agreeing_pairs / total_pairs
            pairs.append(value)
            per_item.append(value)
    if not pairs:
        return {"available": False, "reason": "no_overlapping_items"}
    return {
        "available": True,
        "mean_pairwise_agreement": float(np.mean(pairs)),
        "items_with_multiple_reviews": len(per_item),
    }


def quadratic_weighted_kappa_two_reviewers(ratings: pd.DataFrame, field: str) -> dict[str, Any]:
    reviewers = sorted(ratings["reviewer_id"].unique().tolist())
    if len(reviewers) != 2:
        return {"available": False, "reason": "requires_exactly_two_reviewers"}
    left = ratings[ratings["reviewer_id"] == reviewers[0]][["item_id", field]].rename(columns={field: "a"})
    right = ratings[ratings["reviewer_id"] == reviewers[1]][["item_id", field]].rename(columns={field: "b"})
    merged = left.merge(right, on="item_id", how="inner")
    mapping = STATUS_ORDER if field == "overall_status" else None
    if mapping is None or merged.empty:
        return {"available": False, "reason": "unsupported_field_or_no_overlap"}
    a = merged["a"].map(mapping).dropna().to_numpy(dtype=int)
    b = merged.loc[merged["a"].map(mapping).notna(), "b"].map(mapping).to_numpy(dtype=float)
    valid = np.isfinite(b)
    a = a[valid]
    b = b[valid].astype(int)
    if len(a) < 2:
        return {"available": False, "reason": "too_few_overlapping_ratings"}
    k = max(mapping.values()) + 1
    observed = np.zeros((k, k), dtype=float)
    for x, y in zip(a, b):
        observed[x, y] += 1
    observed /= observed.sum()
    hist_a = np.bincount(a, minlength=k).astype(float)
    hist_b = np.bincount(b, minlength=k).astype(float)
    expected = np.outer(hist_a, hist_b)
    expected /= expected.sum()
    weights = np.zeros((k, k), dtype=float)
    for i in range(k):
        for j in range(k):
            weights[i, j] = ((i - j) ** 2) / ((k - 1) ** 2)
    denominator = float((weights * expected).sum())
    if denominator == 0:
        return {"available": False, "reason": "zero_expected_disagreement"}
    kappa = 1.0 - float((weights * observed).sum()) / denominator
    return {
        "available": True,
        "reviewers": reviewers,
        "n_overlap": int(len(a)),
        "quadratic_weighted_kappa": kappa,
    }


def aggregate_human_ratings(ratings: pd.DataFrame, manifest: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    if ratings.empty:
        return pd.DataFrame(), {
            "n_reviews": 0,
            "n_reviewers": 0,
            "n_manifest_items": int(len(manifest)),
            "items_with_any_review": 0,
            "item_review_coverage": 0.0,
        }
    ratings = ratings.copy()
    ratings = ratings[ratings["item_id"].isin(manifest["item_id"])].copy()
    for field in SCORE_FIELDS:
        ratings[field] = pd.to_numeric(ratings[field], errors="coerce")
    ratings["status_severity"] = ratings["overall_status"].map(STATUS_ORDER)
    ratings["quality_index"] = ratings[SCORE_FIELDS].mean(axis=1) / 4.0
    ratings["issue_list"] = ratings["issue_flags"].apply(
        lambda value: [item for item in str(value).split(";") if item]
    )

    item_rows: list[dict[str, Any]] = []
    for item_id, group in ratings.groupby("item_id", sort=False):
        row: dict[str, Any] = {
            "item_id": item_id,
            "n_reviews": int(len(group)),
            "reviewers": ";".join(sorted(group["reviewer_id"].astype(str).unique())),
            "visible_food_present_consensus": mode_with_tie(group["visible_food_present"].astype(str).tolist()),
            "overall_status_consensus": mode_with_tie(group["overall_status"].astype(str).tolist()),
            "status_severity_median": float(group["status_severity"].median()),
            "would_trust_for_mass_consensus": mode_with_tie(group["would_trust_for_mass"].astype(str).tolist()),
            "quality_index_mean": float(group["quality_index"].mean()),
            "quality_index_median": float(group["quality_index"].median()),
            "major_or_fail_any": bool((group["status_severity"] >= 2).any()),
            "major_or_fail_majority": bool((group["status_severity"] >= 2).mean() >= 0.5),
        }
        for field in SCORE_FIELDS:
            row[f"{field}_mean"] = float(group[field].mean())
            row[f"{field}_median"] = float(group[field].median())
        issue_counter = Counter(item for values in group["issue_list"] for item in values)
        row["issue_flags_union"] = ";".join(sorted(issue_counter))
        row["issue_flags_majority"] = ";".join(
            sorted(issue for issue, count in issue_counter.items() if count >= math.ceil(len(group) / 2))
        )
        item_rows.append(row)

    items = pd.DataFrame(item_rows)
    items = manifest.merge(items, on="item_id", how="left")
    reviewed = items["n_reviews"].fillna(0).astype(float) > 0
    issue_counter = Counter(
        item
        for values in ratings["issue_list"].tolist()
        for item in values
    )
    summary = {
        "n_reviews": int(len(ratings)),
        "n_reviewers": int(ratings["reviewer_id"].nunique()),
        "reviewer_ids": sorted(ratings["reviewer_id"].astype(str).unique().tolist()),
        "n_manifest_items": int(len(manifest)),
        "items_with_any_review": int(reviewed.sum()),
        "item_review_coverage": float(reviewed.mean()) if len(items) else 0.0,
        "overall_status_counts": ratings["overall_status"].value_counts().sort_index().to_dict(),
        "major_or_fail_review_rate": float((ratings["status_severity"] >= 2).mean()),
        "trust_no_review_rate": float((ratings["would_trust_for_mass"] == "no").mean()),
        "mean_scores": {field: float(ratings[field].mean()) for field in SCORE_FIELDS},
        "median_scores": {field: float(ratings[field].median()) for field in SCORE_FIELDS},
        "mean_quality_index": float(ratings["quality_index"].mean()),
        "issue_flag_counts": dict(sorted(issue_counter.items(), key=lambda kv: (-kv[1], kv[0]))),
        "agreement_overall_status": percent_agreement(ratings, "overall_status"),
        "weighted_kappa_overall_status": quadratic_weighted_kappa_two_reviewers(ratings, "overall_status"),
    }
    by_role: dict[str, Any] = {}
    manifest_role = manifest[["item_id", "panel_role"]].drop_duplicates()
    ratings_role = ratings.merge(manifest_role, on="item_id", how="left", suffixes=("", "_manifest"))
    role_column = "panel_role_manifest" if "panel_role_manifest" in ratings_role.columns else "panel_role"
    for role, group in ratings_role.groupby(role_column):
        by_role[str(role)] = {
            "n_reviews": int(len(group)),
            "major_or_fail_rate": float((group["status_severity"] >= 2).mean()),
            "mean_quality_index": float(group["quality_index"].mean()),
            "mean_mass_estimation_usability": float(group["mass_estimation_usability"].mean()),
        }
    summary["by_panel_role"] = by_role
    return items, summary


def rendering_reproduction_metrics(
    raw_path: Path,
    segmented_path: Path,
    mask_path: Path,
    context_retention: float,
    background_rgb: tuple[int, int, int],
) -> dict[str, Any]:
    raw = Image.open(raw_path).convert("RGB")
    segmented = Image.open(segmented_path).convert("RGB")
    mask = Image.open(mask_path).convert("L")
    if raw.size != segmented.size or raw.size != mask.size:
        raise ValueError(
            f"Rendering reproduction size mismatch: raw={raw.size}, segmented={segmented.size}, mask={mask.size}"
        )
    expected = render_muted_context(raw, mask, context_retention, background_rgb)
    expected_array = np.asarray(expected, dtype=np.int16)
    actual_array = np.asarray(segmented, dtype=np.int16)
    difference = np.abs(expected_array - actual_array).astype(np.float32)
    binary = mask_to_binary(mask)
    per_pixel = difference.mean(axis=2)
    food_values = per_pixel[binary]
    background_values = per_pixel[~binary]
    return {
        "render_reproduction_mae": float(difference.mean()),
        "render_reproduction_p95_abs_error": float(np.quantile(difference, 0.95)),
        "render_reproduction_max_abs_error": int(difference.max()),
        "render_reproduction_fraction_channels_within_3": float((difference <= 3).mean()),
        "render_reproduction_food_region_mae": float(food_values.mean()) if food_values.size else None,
        "render_reproduction_background_region_mae": float(background_values.mean()) if background_values.size else None,
    }


def add_rendering_reproduction_metrics(
    items: pd.DataFrame,
    manifest_path: Path,
    context_retention: float,
    background_rgb: tuple[int, int, int],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    missing_masks = 0
    for _, row in items.iterrows():
        raw_path = resolve_manifest_path(row.get("raw_path", ""), manifest_path)
        segmented_path = resolve_manifest_path(row.get("segmented_path", ""), manifest_path)
        mask_path = resolve_manifest_path(row.get("mask_path", ""), manifest_path)
        if mask_path is None or not mask_path.exists():
            missing_masks += 1
            continue
        if raw_path is None or segmented_path is None:
            continue
        metrics = rendering_reproduction_metrics(
            raw_path, segmented_path, mask_path, context_retention, background_rgb
        )
        rows.append({"item_id": str(row["item_id"]), **metrics})
    metrics_df = pd.DataFrame(rows)
    result = items.copy()
    if metrics_df.empty:
        return result, {
            "available": False,
            "reason": "no_items_with_predicted_masks",
            "missing_predicted_masks": missing_masks,
        }
    result = result.merge(metrics_df, on="item_id", how="left")
    summary = {
        "available": True,
        "n_scored_items": int(len(metrics_df)),
        "missing_predicted_masks": missing_masks,
        "documented_context_retention": context_retention,
        "documented_background_rgb": list(background_rgb),
        "mean_reproduction_mae": float(metrics_df["render_reproduction_mae"].mean()),
        "median_reproduction_mae": float(metrics_df["render_reproduction_mae"].median()),
        "mean_fraction_channels_within_3": float(
            metrics_df["render_reproduction_fraction_channels_within_3"].mean()
        ),
        "mean_food_region_mae": float(metrics_df["render_reproduction_food_region_mae"].dropna().mean())
        if metrics_df["render_reproduction_food_region_mae"].notna().any()
        else None,
        "mean_background_region_mae": float(
            metrics_df["render_reproduction_background_region_mae"].dropna().mean()
        )
        if metrics_df["render_reproduction_background_region_mae"].notna().any()
        else None,
    }
    return result, summary


def binary_mask_metrics(predicted_path: Path, gold_path: Path) -> dict[str, Any]:
    predicted_image = Image.open(predicted_path).convert("L")
    gold_image = Image.open(gold_path).convert("L")
    if predicted_image.size != gold_image.size:
        raise ValueError(
            f"Predicted/gold mask size mismatch: {predicted_path} {predicted_image.size} vs "
            f"{gold_path} {gold_image.size}"
        )
    pred = np.asarray(predicted_image, dtype=np.uint8) > 0
    gold = np.asarray(gold_image, dtype=np.uint8) > 0
    tp = int(np.count_nonzero(pred & gold))
    fp = int(np.count_nonzero(pred & ~gold))
    fn = int(np.count_nonzero(~pred & gold))
    tn = int(np.count_nonzero(~pred & ~gold))
    pred_positive = tp + fp
    gold_positive = tp + fn
    union = tp + fp + fn
    if pred_positive == 0 and gold_positive == 0:
        iou = dice = precision = recall = 1.0
        empty_case = "both_empty"
    else:
        iou = tp / union if union else 0.0
        dice = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        precision = tp / pred_positive if pred_positive else 0.0
        recall = tp / gold_positive if gold_positive else 0.0
        if gold_positive == 0:
            empty_case = "gold_empty_pred_nonempty"
        elif pred_positive == 0:
            empty_case = "gold_nonempty_pred_empty"
        else:
            empty_case = "nonempty"
    return {
        "mask_iou": float(iou),
        "mask_dice": float(dice),
        "mask_precision": float(precision),
        "mask_recall": float(recall),
        "mask_true_positive": tp,
        "mask_false_positive": fp,
        "mask_false_negative": fn,
        "mask_true_negative": tn,
        "predicted_positive_pixels": pred_positive,
        "gold_positive_pixels": gold_positive,
        "empty_mask_case": empty_case,
    }


def add_gold_mask_metrics(
    items: pd.DataFrame,
    manifest_path: Path,
    gold_mask_dir: Path,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    result = items.copy()
    metric_rows: list[dict[str, Any]] = []
    missing_predicted = 0
    missing_gold = 0
    for _, row in result.iterrows():
        item_id = str(row["item_id"])
        predicted_path = resolve_manifest_path(row.get("mask_path", ""), manifest_path)
        gold_path = gold_mask_dir / f"{item_id}.png"
        if predicted_path is None or not predicted_path.exists():
            missing_predicted += 1
            continue
        if not gold_path.exists():
            missing_gold += 1
            continue
        metrics = binary_mask_metrics(predicted_path, gold_path)
        metric_rows.append({"item_id": item_id, **metrics})
    metrics_df = pd.DataFrame(metric_rows)
    if not metrics_df.empty:
        result = result.merge(metrics_df, on="item_id", how="left")
        summary = {
            "available": True,
            "n_scored_items": int(len(metrics_df)),
            "missing_predicted_masks": missing_predicted,
            "missing_gold_masks": missing_gold,
            "mean_iou": float(metrics_df["mask_iou"].mean()),
            "median_iou": float(metrics_df["mask_iou"].median()),
            "mean_dice": float(metrics_df["mask_dice"].mean()),
            "median_dice": float(metrics_df["mask_dice"].median()),
            "mean_precision": float(metrics_df["mask_precision"].mean()),
            "mean_recall": float(metrics_df["mask_recall"].mean()),
            "empty_mask_case_counts": metrics_df["empty_mask_case"].value_counts().to_dict(),
        }
    else:
        summary = {
            "available": False,
            "reason": "no_item_had_both_predicted_and_gold_mask",
            "missing_predicted_masks": missing_predicted,
            "missing_gold_masks": missing_gold,
        }
    return result, summary


def bootstrap_cluster_mean(
    frame: pd.DataFrame,
    value_column: str,
    cluster_column: str,
    n_resamples: int,
    seed: int,
) -> tuple[float, float] | None:
    clean = frame[[value_column, cluster_column]].dropna()
    clusters = clean[cluster_column].astype(str).unique().tolist()
    if not clusters:
        return None
    grouped = {cluster: clean[clean[cluster_column].astype(str) == cluster][value_column].to_numpy(float) for cluster in clusters}
    rng = np.random.default_rng(seed)
    estimates = np.empty(n_resamples, dtype=float)
    for idx in range(n_resamples):
        sampled = rng.choice(clusters, size=len(clusters), replace=True)
        values = np.concatenate([grouped[cluster] for cluster in sampled])
        estimates[idx] = float(np.mean(values))
    return float(np.quantile(estimates, 0.025)), float(np.quantile(estimates, 0.975))


def spearman_correlation(x: pd.Series, y: pd.Series) -> float | None:
    frame = pd.DataFrame({"x": pd.to_numeric(x, errors="coerce"), "y": pd.to_numeric(y, errors="coerce")}).dropna()
    if len(frame) < 3 or frame["x"].nunique() < 2 or frame["y"].nunique() < 2:
        return None
    x_rank = frame["x"].rank(method="average")
    y_rank = frame["y"].rank(method="average")
    return float(x_rank.corr(y_rank))


def prepare_effects(effects_path: Path) -> pd.DataFrame:
    effects = load_table(effects_path).copy()
    for column in effects.columns:
        effects[column] = effects[column].replace("", np.nan)
    if "segmentation_penalty_g" in effects.columns:
        effects["segmentation_penalty_g"] = pd.to_numeric(effects["segmentation_penalty_g"], errors="coerce")
    elif {"raw_abs_error_g", "segmented_abs_error_g"}.issubset(effects.columns):
        effects["raw_abs_error_g"] = pd.to_numeric(effects["raw_abs_error_g"], errors="coerce")
        effects["segmented_abs_error_g"] = pd.to_numeric(effects["segmented_abs_error_g"], errors="coerce")
        effects["segmentation_penalty_g"] = effects["segmented_abs_error_g"] - effects["raw_abs_error_g"]
    elif {"truth_g", "raw_prediction_g", "segmented_prediction_g"}.issubset(effects.columns):
        for column in ("truth_g", "raw_prediction_g", "segmented_prediction_g"):
            effects[column] = pd.to_numeric(effects[column], errors="coerce")
        effects["raw_abs_error_g"] = (effects["raw_prediction_g"] - effects["truth_g"]).abs()
        effects["segmented_abs_error_g"] = (effects["segmented_prediction_g"] - effects["truth_g"]).abs()
        effects["segmentation_penalty_g"] = effects["segmented_abs_error_g"] - effects["raw_abs_error_g"]
    else:
        raise ValueError(
            "Effects CSV needs segmentation_penalty_g; or raw_abs_error_g + segmented_abs_error_g; "
            "or truth_g + raw_prediction_g + segmented_prediction_g."
        )
    if "pair_id" not in effects.columns and "item_id" not in effects.columns:
        raise ValueError("Effects CSV must contain pair_id or item_id")
    return effects


def join_effects_with_quality(
    items: pd.DataFrame,
    effects: pd.DataFrame,
    quality_threshold: float,
    bootstrap_resamples: int,
    seed: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    audited = items[items["quality_index_mean"].notna()].copy()
    if audited.empty:
        return pd.DataFrame(), {"available": False, "reason": "no_human_ratings_to_join"}

    if "item_id" in effects.columns and effects["item_id"].notna().any():
        merged = effects.merge(
            audited[["item_id", "pair_id", "panel_role", "quality_index_mean", "major_or_fail_majority"]],
            on="item_id",
            how="inner",
            suffixes=("", "_audit"),
        )
        merged["audit_quality_index"] = merged["quality_index_mean"]
        merged["audit_major_or_fail"] = merged["major_or_fail_majority"].astype(bool)
    else:
        role_quality = audited.pivot_table(
            index="pair_id",
            columns="panel_role",
            values="quality_index_mean",
            aggfunc="mean",
        ).reset_index()
        role_major = audited.pivot_table(
            index="pair_id",
            columns="panel_role",
            values="major_or_fail_majority",
            aggfunc="max",
        ).reset_index()
        role_major = role_major.rename(
            columns={column: f"{column}_major" for column in role_major.columns if column != "pair_id"}
        )
        pair_quality = role_quality.merge(role_major, on="pair_id", how="outer")
        merged = effects.merge(pair_quality, on="pair_id", how="inner")

        def select_quality(row: pd.Series) -> float | None:
            view = str(row.get("view_setup", "")).lower()
            after = safe_float(row.get("after"))
            before = safe_float(row.get("before"))
            if any(token in view for token in ("post_only", "after_only", "afteronly", "postonly")):
                return after
            if any(token in view for token in ("pre_post", "before_after", "beforeafter", "prepost")):
                values = [value for value in (before, after) if value is not None]
                return min(values) if values else None
            values = [value for value in (before, after) if value is not None]
            return min(values) if values else None

        def _truthy_nonmissing(value: Any) -> bool:
            if value is None or (isinstance(value, float) and math.isnan(value)):
                return False
            if isinstance(value, str):
                return value.strip().lower() in {"1", "true", "yes", "y"}
            return bool(value)

        def select_major(row: pd.Series) -> bool:
            view = str(row.get("view_setup", "")).lower()
            after = _truthy_nonmissing(row.get("after_major", False))
            before = _truthy_nonmissing(row.get("before_major", False))
            if any(token in view for token in ("post_only", "after_only", "afteronly", "postonly")):
                return after
            if any(token in view for token in ("pre_post", "before_after", "beforeafter", "prepost")):
                return before or after
            return before or after

        merged["audit_quality_index"] = merged.apply(select_quality, axis=1)
        merged["audit_major_or_fail"] = merged.apply(select_major, axis=1)

    merged["segmentation_penalty_g"] = pd.to_numeric(merged["segmentation_penalty_g"], errors="coerce")
    merged = merged.dropna(subset=["segmentation_penalty_g", "audit_quality_index"]).copy()
    if merged.empty:
        return merged, {"available": False, "reason": "no_matched_effect_rows"}
    merged["audit_quality_group"] = np.where(
        (merged["audit_quality_index"] >= quality_threshold) & (~merged["audit_major_or_fail"]),
        "acceptable",
        "poor_or_major",
    )
    correlation = spearman_correlation(merged["audit_quality_index"], merged["segmentation_penalty_g"])
    group_summary: dict[str, Any] = {}
    cluster_column = "pair_id" if "pair_id" in merged.columns else "item_id"
    for group_name, group in merged.groupby("audit_quality_group"):
        ci = bootstrap_cluster_mean(
            group,
            "segmentation_penalty_g",
            cluster_column,
            n_resamples=bootstrap_resamples,
            seed=seed + (0 if group_name == "acceptable" else 1),
        )
        group_summary[group_name] = {
            "n_rows": int(len(group)),
            "n_clusters": int(group[cluster_column].nunique()),
            "mean_penalty_g": float(group["segmentation_penalty_g"].mean()),
            "median_penalty_g": float(group["segmentation_penalty_g"].median()),
            "bootstrap_95_ci_mean_penalty_g": list(ci) if ci else None,
        }

    model_summary: dict[str, Any] = {}
    if "model_id" in merged.columns:
        for model_id, group in merged.groupby("model_id"):
            model_summary[str(model_id)] = {
                "n_rows": int(len(group)),
                "mean_penalty_g": float(group["segmentation_penalty_g"].mean()),
                "spearman_quality_vs_penalty": spearman_correlation(
                    group["audit_quality_index"], group["segmentation_penalty_g"]
                ),
            }
    summary = {
        "available": True,
        "n_matched_rows": int(len(merged)),
        "n_matched_pairs": int(merged[cluster_column].nunique()),
        "quality_threshold": quality_threshold,
        "mean_segmentation_penalty_g": float(merged["segmentation_penalty_g"].mean()),
        "median_segmentation_penalty_g": float(merged["segmentation_penalty_g"].median()),
        "spearman_quality_vs_penalty": correlation,
        "quality_group_summary": group_summary,
        "model_summary": model_summary,
    }
    return merged, summary


def generate_plots(
    ratings: pd.DataFrame,
    item_metrics: pd.DataFrame,
    effects_join: pd.DataFrame,
    output_dir: Path,
) -> list[str]:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return []
    plot_paths: list[str] = []
    if not ratings.empty:
        status_counts = ratings["overall_status"].value_counts().reindex(["pass", "minor", "major", "fail"], fill_value=0)
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.bar(status_counts.index, status_counts.values)
        ax.set_title("Human segmentation-review outcomes")
        ax.set_ylabel("Number of reviews")
        fig.tight_layout()
        path = output_dir / "human_status_counts.png"
        fig.savefig(path, dpi=200)
        plt.close(fig)
        plot_paths.append(path.name)

        numeric = ratings.copy()
        for field in SCORE_FIELDS:
            numeric[field] = pd.to_numeric(numeric[field], errors="coerce")
        fig, ax = plt.subplots(figsize=(10, 5))
        data = [numeric[field].dropna().to_numpy() for field in SCORE_FIELDS]
        try:
            ax.boxplot(data, tick_labels=[SCORE_LABELS[field] for field in SCORE_FIELDS], showmeans=True)
        except TypeError:  # Matplotlib < 3.9
            ax.boxplot(data, labels=[SCORE_LABELS[field] for field in SCORE_FIELDS], showmeans=True)
        ax.set_ylim(-0.2, 4.2)
        ax.set_ylabel("Human score (0–4)")
        ax.tick_params(axis="x", rotation=20)
        ax.set_title("Human quality scores")
        fig.tight_layout()
        path = output_dir / "human_quality_scores.png"
        fig.savefig(path, dpi=200)
        plt.close(fig)
        plot_paths.append(path.name)

    if not item_metrics.empty and "render_reproduction_mae" in item_metrics.columns:
        values = pd.to_numeric(item_metrics["render_reproduction_mae"], errors="coerce").dropna()
        if not values.empty:
            fig, ax = plt.subplots(figsize=(7, 4.5))
            ax.hist(values, bins=min(12, max(4, int(math.sqrt(len(values)) + 1))), edgecolor="black")
            ax.set_xlabel("Mean absolute pixel-channel difference")
            ax.set_ylabel("Audit items")
            ax.set_title("Stored image vs documented muted-context rendering")
            fig.tight_layout()
            path = output_dir / "rendering_reproduction_error.png"
            fig.savefig(path, dpi=200)
            plt.close(fig)
            plot_paths.append(path.name)

    if not item_metrics.empty and "mask_dice" in item_metrics.columns:
        values = pd.to_numeric(item_metrics["mask_dice"], errors="coerce").dropna()
        if not values.empty:
            fig, ax = plt.subplots(figsize=(7, 4.5))
            ax.hist(values, bins=np.linspace(0, 1, 11), edgecolor="black")
            ax.set_xlim(0, 1)
            ax.set_xlabel("Binary Dice")
            ax.set_ylabel("Audit items")
            ax.set_title("Predicted mask vs human gold mask")
            fig.tight_layout()
            path = output_dir / "gold_mask_dice_distribution.png"
            fig.savefig(path, dpi=200)
            plt.close(fig)
            plot_paths.append(path.name)

    if not effects_join.empty:
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.scatter(effects_join["audit_quality_index"], effects_join["segmentation_penalty_g"], alpha=0.65)
        ax.axhline(0, linestyle="--", linewidth=1)
        ax.set_xlabel("Human audit quality index (0–1; higher is better)")
        ax.set_ylabel("Segmented − raw absolute error (g)")
        ax.set_title("Does poor segmentation explain the VLM penalty?")
        fig.tight_layout()
        path = output_dir / "quality_vs_segmentation_penalty.png"
        fig.savefig(path, dpi=200)
        plt.close(fig)
        plot_paths.append(path.name)
    return plot_paths


def format_float(value: Any, digits: int = 3) -> str:
    if value is None:
        return "not available"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(number):
        return "not available"
    return f"{number:.{digits}f}"


def build_markdown_report(summary: Mapping[str, Any], plot_paths: Sequence[str]) -> str:
    human = summary["human_review"]
    rendering = summary["rendering_reproduction"]
    masks = summary["gold_mask_evaluation"]
    effects = summary["vlm_effect_join"]
    lines = [
        "# LeFood Segmentation Audit Report",
        "",
        f"Generated: {summary['generated_at_utc']}",
        "",
        "## Scope",
        "",
        "This is a local, no-API audit of the frozen LeFood segmented/muted representation. "
        "Human reviewers were not shown protected mass truth or VLM outcomes during visual review. "
        "The report distinguishes four possible failure locations: implementation of the documented rendering, "
        "the predicted food mask, loss of useful context, and VLM sensitivity to an otherwise acceptable representation.",
        "",
        "## Human visual review",
        "",
        f"- Manifest items: {human.get('n_manifest_items', 0)}",
        f"- Human reviews: {human.get('n_reviews', 0)} from {human.get('n_reviewers', 0)} reviewer(s)",
        f"- Item coverage: {format_float(100 * human.get('item_review_coverage', 0), 1)}%",
        f"- Major/fail review rate: {format_float(100 * human.get('major_or_fail_review_rate', 0), 1)}%",
        f"- ‘Would not trust for mass’ rate: {format_float(100 * human.get('trust_no_review_rate', 0), 1)}%",
        f"- Mean quality index: {format_float(human.get('mean_quality_index'))} (0–1)",
        "",
        "Mean 0–4 scores:",
        "",
    ]
    for field in SCORE_FIELDS:
        lines.append(f"- {SCORE_LABELS[field]}: {format_float(human.get('mean_scores', {}).get(field))}")
    lines.extend(["", "Most frequent issue flags:", ""])
    issue_counts = human.get("issue_flag_counts", {})
    if issue_counts:
        for issue, count in list(issue_counts.items())[:10]:
            lines.append(f"- {issue}: {count}")
    else:
        lines.append("- No issue flags recorded.")

    lines.extend(["", "## Reproduction of the documented muted-context rendering", ""])
    if rendering.get("available"):
        lines.extend(
            [
                f"- Scored items: {rendering.get('n_scored_items')}",
                f"- Mean pixel-channel absolute difference from documented rendering: "
                f"{format_float(rendering.get('mean_reproduction_mae'))}",
                f"- Mean fraction of channels within ±3 intensity values: "
                f"{format_float(100 * rendering.get('mean_fraction_channels_within_3', 0), 1)}%",
                f"- Mean food-region difference: {format_float(rendering.get('mean_food_region_mae'))}",
                f"- Mean background-region difference: {format_float(rendering.get('mean_background_region_mae'))}",
            ]
        )
    else:
        lines.append(f"Not available: {rendering.get('reason', 'predicted masks were not supplied')}.")

    lines.extend(["", "## Human gold-mask evaluation", ""])
    if masks.get("available"):
        lines.extend(
            [
                f"- Scored items: {masks.get('n_scored_items')}",
                f"- Mean binary IoU: {format_float(masks.get('mean_iou'))}",
                f"- Mean binary Dice: {format_float(masks.get('mean_dice'))}",
                f"- Mean precision: {format_float(masks.get('mean_precision'))}",
                f"- Mean recall: {format_float(masks.get('mean_recall'))}",
                f"- Empty-mask cases: {json.dumps(masks.get('empty_mask_case_counts', {}), sort_keys=True)}",
            ]
        )
    else:
        lines.append(f"Not available: {masks.get('reason', 'gold masks were not supplied')}.")

    lines.extend(["", "## Join to the frozen VLM segmentation effect", ""])
    if effects.get("available"):
        lines.extend(
            [
                f"- Matched effect rows: {effects.get('n_matched_rows')}",
                f"- Matched meal pairs/items: {effects.get('n_matched_pairs')}",
                f"- Mean segmentation penalty: {format_float(effects.get('mean_segmentation_penalty_g'))} g",
                f"- Spearman correlation, audit quality vs segmentation penalty: "
                f"{format_float(effects.get('spearman_quality_vs_penalty'))}",
                "",
                "Quality-group results:",
                "",
            ]
        )
        for group, values in effects.get("quality_group_summary", {}).items():
            ci = values.get("bootstrap_95_ci_mean_penalty_g")
            ci_text = (
                f"[{format_float(ci[0])}, {format_float(ci[1])}]" if isinstance(ci, list) and len(ci) == 2 else "not available"
            )
            lines.append(
                f"- {group}: mean penalty {format_float(values.get('mean_penalty_g'))} g; "
                f"95% cluster-bootstrap CI {ci_text}; {values.get('n_clusters')} clusters"
            )
    else:
        lines.append(f"Not available: {effects.get('reason', 'no private effects CSV supplied')}.")

    lines.extend(
        [
            "",
            "## Interpretation rules",
            "",
            "1. **Pipeline/rendering implementation problem:** the saved segmented image cannot be reproduced "
            "from its raw image and predicted mask using the documented 22% context formula.",
            "2. **Actual segmentation-mask problem:** human masks show low IoU/Dice or reviewers repeatedly "
            "flag missed leftovers, sauce, crumbs, or plate/background leakage.",
            "3. **Rendering/context problem:** food preservation is good, but checkerboard, plate boundaries, "
            "shadows, or portion geometry are muted enough to reduce gram-estimation usability.",
            "4. **VLM/representation sensitivity:** the segmentation penalty remains positive among items rated "
            "acceptable and/or with good human-mask metrics. This does not prove the models are generally bad; "
            "it shows that the tested VLMs rely on natural contextual evidence or respond poorly to this rendering.",
            "5. **Mixed mechanism:** poor masks explain some items, while a residual penalty remains on good masks. "
            "This is a likely outcome and should be reported as such rather than forcing a single cause.",
            "",
            "The screening threshold used by this script is descriptive, not a universal scientific cutoff. "
            "Do not state that segmentation always helps or always hurts from this 20-pair validation audit.",
            "",
            "## Integrity",
            "",
            f"- Manifest SHA-256: `{summary['integrity'].get('manifest_sha256')}`",
            f"- Ratings SHA-256: `{summary['integrity'].get('ratings_sha256')}`",
            f"- Gold-mask directory hash: `{summary['integrity'].get('gold_masks_sha256')}`",
            f"- Effects CSV SHA-256: `{summary['integrity'].get('effects_csv_sha256')}`",
        ]
    )
    if plot_paths:
        lines.extend(["", "## Figures", ""])
        for path in plot_paths:
            lines.append(f"- `{path}`")
    return "\n".join(lines) + "\n"


def command_report(args: argparse.Namespace) -> int:
    manifest_path = Path(args.manifest).expanduser().resolve()
    ratings_path = Path(args.ratings).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = validate_manifest(load_table(manifest_path), manifest_path, verify_hashes=not args.skip_hash_check)
    ratings = load_ratings(ratings_path)
    items, human_summary = aggregate_human_ratings(ratings, manifest)
    items, rendering_summary = add_rendering_reproduction_metrics(
        items,
        manifest_path,
        context_retention=args.context_retention,
        background_rgb=args.background_rgb,
    )

    gold_summary: dict[str, Any] = {"available": False, "reason": "gold_mask_dir_not_supplied"}
    gold_dir: Path | None = None
    if args.gold_mask_dir:
        gold_dir = Path(args.gold_mask_dir).expanduser().resolve()
        items, gold_summary = add_gold_mask_metrics(items, manifest_path, gold_dir)

    effects_join = pd.DataFrame()
    effects_summary: dict[str, Any] = {"available": False, "reason": "effects_csv_not_supplied"}
    effects_path: Path | None = None
    if args.effects_csv:
        effects_path = Path(args.effects_csv).expanduser().resolve()
        effects = prepare_effects(effects_path)
        effects_join, effects_summary = join_effects_with_quality(
            items,
            effects,
            quality_threshold=args.quality_threshold,
            bootstrap_resamples=args.bootstrap_resamples,
            seed=args.seed,
        )

    item_output_columns = [
        column
        for column in items.columns
        if column
        not in {
            "raw_path",
            "segmented_path",
            "mask_path",
            "source_raw_composite",
            "source_segmented_composite",
            "source_mask_composite",
        }
    ]
    atomic_write_dataframe(items[item_output_columns], output_dir / "segmentation_audit_item_metrics.csv")
    if not effects_join.empty:
        safe_effect_columns = [
            column
            for column in effects_join.columns
            if column not in {"truth_g", "raw_prediction_g", "segmented_prediction_g"}
        ]
        atomic_write_dataframe(effects_join[safe_effect_columns], output_dir / "segmentation_audit_effect_join.csv")

    plot_paths = generate_plots(ratings, items, effects_join, output_dir)
    summary = {
        "schema_version": "lefood-segmentation-audit-report-1.0",
        "script_version": SCRIPT_VERSION,
        "generated_at_utc": utc_now(),
        "human_review": human_summary,
        "rendering_reproduction": rendering_summary,
        "gold_mask_evaluation": gold_summary,
        "vlm_effect_join": effects_summary,
        "screening_parameters": {
            "quality_threshold": args.quality_threshold,
            "bootstrap_resamples": args.bootstrap_resamples,
            "bootstrap_seed": args.seed,
        },
        "integrity": {
            "manifest_sha256": sha256_file(manifest_path),
            "ratings_sha256": sha256_file(ratings_path) if ratings_path.exists() else None,
            "gold_masks_sha256": combined_directory_hash(gold_dir, IMAGE_EXTENSIONS) if gold_dir else None,
            "effects_csv_sha256": sha256_file(effects_path) if effects_path else None,
        },
        "generated_files": [
            "segmentation_audit_item_metrics.csv",
            "segmentation_audit_summary.json",
            "segmentation_audit_report.md",
            *plot_paths,
        ],
    }
    atomic_write_json(summary, output_dir / "segmentation_audit_summary.json")
    report_text = build_markdown_report(summary, plot_paths)
    atomic_write_text(report_text, output_dir / "segmentation_audit_report.md")
    print(f"Report written to: {output_dir}")
    print(f"Human review coverage: {human_summary.get('item_review_coverage', 0):.1%}")
    if gold_summary.get("available"):
        print(f"Mean Dice: {gold_summary['mean_dice']:.3f}")
    if effects_summary.get("available"):
        print(f"Mean segmentation penalty: {effects_summary['mean_segmentation_penalty_g']:.3f} g")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Local LeFood segmentation audit; no API calls and no protected truth during review.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {SCRIPT_VERSION}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    make = subparsers.add_parser("make-manifest", help="Pair raw/segmented images and create audit items")
    make.add_argument("--raw-dir", required=True)
    make.add_argument("--segmented-dir", required=True)
    make.add_argument("--mask-dir", default=None, help="Optional predicted-mask folder")
    make.add_argument("--output-dir", required=True)
    make.add_argument("--include-regex", default=None, help="Only include paths matching this regex")
    make.add_argument(
        "--split-composites",
        action="store_true",
        help="Split each two-panel composite at the midpoint and infer before/after roles",
    )
    make.add_argument(
        "--keep-duplicates",
        action="store_true",
        help="Do not deduplicate identical raw panels across post-only and pre/post composites",
    )
    make.add_argument(
        "--allow-conflicts",
        action="store_true",
        help="Keep going if an identical raw panel has different segmented/mask pixels (not recommended)",
    )
    make.set_defaults(func=command_make_manifest)

    review = subparsers.add_parser("review", help="Open local side-by-side human review GUI")
    review.add_argument("--manifest", required=True)
    review.add_argument("--ratings", required=True)
    review.add_argument("--reviewer", required=True)
    review.add_argument("--seed", type=int, default=20260822)
    review.add_argument("--start-item", default=None)
    review.add_argument("--panel-role", choices=["all", "before", "after", "composite"], default="all")
    review.add_argument("--skip-hash-check", action="store_true")
    review.set_defaults(func=command_review)

    annotate = subparsers.add_parser("annotate", help="Create blinded human binary food masks")
    annotate.add_argument("--manifest", required=True)
    annotate.add_argument("--gold-mask-dir", required=True)
    annotate.add_argument("--reviewer", required=True)
    annotate.add_argument("--seed", type=int, default=20260822)
    annotate.add_argument("--start-item", default=None)
    annotate.add_argument("--panel-role", choices=["all", "before", "after", "composite"], default="all")
    annotate.add_argument("--max-canvas-width", type=int, default=1250)
    annotate.add_argument("--max-canvas-height", type=int, default=760)
    annotate.add_argument("--skip-hash-check", action="store_true")
    annotate.set_defaults(func=command_annotate)

    oracle = subparsers.add_parser(
        "render-oracle",
        help="Generate oracle-mask muted/cutout/overlay composites without calling any VLM",
    )
    oracle.add_argument("--manifest", required=True)
    oracle.add_argument("--gold-mask-dir", required=True)
    oracle.add_argument("--output-dir", required=True)
    oracle.add_argument(
        "--representations",
        default="oracle_muted,oracle_cutout,oracle_overlay",
        help="Comma-separated subset of oracle_muted,oracle_cutout,oracle_overlay",
    )
    oracle.add_argument("--context-retention", type=float, default=0.22)
    oracle.add_argument("--background-rgb", type=parse_rgb, default=(242, 242, 242))
    oracle.add_argument("--overlay-alpha", type=float, default=0.30)
    oracle.add_argument("--skip-hash-check", action="store_true")
    oracle.set_defaults(func=command_render_oracle)

    report = subparsers.add_parser("report", help="Aggregate ratings, optional masks, and optional VLM effects")
    report.add_argument("--manifest", required=True)
    report.add_argument("--ratings", required=True)
    report.add_argument("--gold-mask-dir", default=None)
    report.add_argument("--effects-csv", default=None)
    report.add_argument("--output-dir", required=True)
    report.add_argument("--quality-threshold", type=float, default=0.75)
    report.add_argument("--context-retention", type=float, default=0.22)
    report.add_argument("--background-rgb", type=parse_rgb, default=(242, 242, 242))
    report.add_argument("--bootstrap-resamples", type=int, default=2000)
    report.add_argument("--seed", type=int, default=20260822)
    report.add_argument("--skip-hash-check", action="store_true")
    report.set_defaults(func=command_report)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if hasattr(args, "reviewer") and not str(args.reviewer).strip():
        parser.error("--reviewer cannot be empty")
    if getattr(args, "quality_threshold", 0.75) < 0 or getattr(args, "quality_threshold", 0.75) > 1:
        parser.error("--quality-threshold must be between 0 and 1")
    if getattr(args, "context_retention", 0.22) < 0 or getattr(args, "context_retention", 0.22) > 1:
        parser.error("--context-retention must be between 0 and 1")
    if getattr(args, "overlay_alpha", 0.30) < 0 or getattr(args, "overlay_alpha", 0.30) > 1:
        parser.error("--overlay-alpha must be between 0 and 1")
    try:
        return int(args.func(args))
    except KeyboardInterrupt:
        print("Interrupted", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        if os.environ.get("LEFOOD_AUDIT_DEBUG") == "1":
            raise
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
