"""Extract per-object classification crops from the *full* nuImages v1.0 dataset.

This is the v2 policy driver, complementing :mod:`street_detection.scripts.crop`
(which handles v1.0-mini with a random log split). Differences:

- **Pools**: official ``v1.0-train`` annotations all become the ``train``
  split; official ``v1.0-val`` keyframes are split *by log* into ``val`` and
  ``test`` using ``--seed``/``--test-frac``. The official test metadata is
  **unannotated** (its object_ann table is empty by design) and is therefore
  never used; no mini data is included.
- **Memory**: train and val pools are loaded and processed sequentially; the
  train metadata tables are freed before the val tables are loaded.
- **Robust extraction**: ``--skip-existing`` keeps existing target JPEGs
  (they are still recorded in the manifest), ``--progress-every`` reports
  extraction progress over processed source images, and manifest /
  split-config JSON writes are atomic.

Because the val/test split is log-level, all frames from one log stay in the
same split and train logs are never mixed with val/test logs.

Entry point::

    python -m street_detection.scripts.crop_full
"""

from __future__ import annotations

import argparse
import json
import os
import random
from collections import Counter
from pathlib import Path
from typing import Any, Callable

from street_detection.scripts.crop import (
    CropRecord,
    apply_min_size,
    crop_and_save,
    group_by_sample_data,
    join_annotations,
    load_tables,
    build_index,
    validate_bbox,
    SCHEMA_VERSION,
)

TABLE_NAMES = ["object_ann", "sample_data", "sample", "log", "category"]

SPLIT_CONFIG_VERSION = 1


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m street_detection.scripts.crop_full",
        description=(
            "Extract object crops from full nuImages v1.0 (train pool plus "
            "official val pool split by log); official test is unannotated "
            "and unused."
        ),
    )
    parser.add_argument("--data-root", default="nuimages-v1.0-all-samples", type=Path)
    parser.add_argument(
        "--metadata-root", default="nuimages-v1.0-all-metadata", type=Path
    )
    parser.add_argument("--out-dir", default="crops-v2", type=Path)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--min-size", default=32, type=int)
    parser.add_argument(
        "--test-frac",
        default=0.5,
        type=float,
        help=(
            "Fraction of official val LOGS assigned to test; the remaining "
            "val logs stay val. Official train is always fully 'train'."
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow writing even if the output directory already has a manifest.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip the JPEG write when the target crop file already exists.",
    )
    parser.add_argument(
        "--progress-every",
        default=1000,
        type=int,
        help="Print progress every N processed source images (0 disables).",
    )
    return parser.parse_args(argv)


# ---------------------------------------------------------------------------
# Splitting (v2 policy)
# ---------------------------------------------------------------------------


def split_val_logs(
    log_tokens: list[str], seed: int, test_frac: float
) -> dict[str, str]:
    """Assign official-val logs to val/test by shuffled sorted unique log."""
    if not 0.0 <= test_frac <= 1.0:
        raise ValueError(f"test_frac must be within [0, 1], got {test_frac}")
    logs = sorted(set(log_tokens))
    rng = random.Random(seed)
    rng.shuffle(logs)
    n_test = round(len(logs) * test_frac)
    split_of: dict[str, str] = {}
    for log_token in logs[:n_test]:
        split_of[log_token] = "test"
    for log_token in logs[n_test:]:
        split_of[log_token] = "val"
    return split_of


def split_all_train(log_tokens: list[str]) -> dict[str, str]:
    """The official-train pool is entirely 'train'."""
    return {log_token: "train" for log_token in log_tokens}


# ---------------------------------------------------------------------------
# Crop extraction with progress / skip-existing
# ---------------------------------------------------------------------------


def crop_group_with_skip(
    groups_single: dict[str, list[CropRecord]],
    data_root: Path,
    out_dir: Path,
    split_of_log: dict[str, str],
    skip_existing: bool,
) -> tuple[list[dict[str, Any]], int]:
    """Crop a single source image's records, honouring ``--skip-existing``.

    Reuses :func:`crop.crop_and_save` unchanged: records whose target file
    already exists are filtered out before the call and become manifest
    entries built here (matching crop.py's record schema). Returns
    ``(manifest_entries, crops_actually_written)``.
    """
    token, recs = next(iter(groups_single.items()))
    todo: list[CropRecord] = []
    skipped_entries: list[dict[str, Any]] = []
    for rec in recs:
        split = split_of_log[rec.log_token]
        target = out_dir / split / rec.category_dir / f"{rec.annotation_token}.jpg"
        if skip_existing and target.is_file():
            skipped_entries.append(
                {
                    "crop_path": target.relative_to(out_dir).as_posix(),
                    "split": split,
                    "category": rec.category,
                    "category_dir": rec.category_dir,
                    "category_token": rec.category_token,
                    "annotation_token": rec.annotation_token,
                    "source_image": rec.source_image,
                    "sample_data_token": rec.sample_data_token,
                    "sample_token": rec.sample_token,
                    "log_token": rec.log_token,
                    "camera": rec.camera,
                    "bbox": list(rec.bbox),
                    "crop_width": rec.crop_width,
                    "crop_height": rec.crop_height,
                }
            )
        else:
            todo.append(rec)

    entries: list[dict[str, Any]] = []
    if todo:
        entries.extend(
            crop_and_save({token: todo}, data_root, out_dir, split_of_log)
        )
    entries.extend(skipped_entries)
    return entries, len(todo)


def process_pool(
    name: str,
    meta_dir: Path,
    data_root: Path,
    out_dir: Path,
    split_of_logs: Callable[[list[str]], dict[str, str]],
    min_size: int,
    skip_existing: bool,
    progress_every: int,
) -> tuple[list[dict[str, Any]], dict[str, str], dict[str, int], int, int, int]:
    """Load one pool, join, filter, crop, then free the metadata tables.

    Returns ``(manifest, log_split, discarded_by_category,
    total_annotations, total_images, crops_written)``.
    """
    print(f"[{name}] loading metadata from {meta_dir} ...", flush=True)
    tables = load_tables(meta_dir, TABLE_NAMES)
    total_annotations = len(tables["object_ann"])
    sample_data_by_token = build_index(tables["sample_data"], "token")

    # Full nuImages contains a few out-of-bounds boxes (mini did not).
    # Discard and report them instead of aborting the whole extraction.
    category_by_token = build_index(tables["category"], "token")
    valid_annotations: list[dict[str, Any]] = []
    invalid_bbox: Counter[str] = Counter()
    for ann in tables["object_ann"]:
        sample_data = sample_data_by_token.get(ann.get("sample_data_token"))
        try:
            if sample_data is None:
                raise KeyError("unresolved sample_data_token")
            validate_bbox(
                ann.get("bbox"),
                sample_data["width"],
                sample_data["height"],
                ann.get("token", "unknown"),
            )
        except ValueError:
            category = category_by_token.get(ann.get("category_token"), {})
            invalid_bbox[category.get("name", "unknown")] += 1
        else:
            valid_annotations.append(ann)
    tables["object_ann"] = valid_annotations
    if invalid_bbox:
        print(f"[{name}] invalid bboxes discarded: {sum(invalid_bbox.values())}", flush=True)

    records = join_annotations(tables, data_root, sample_data_by_token)
    tables.clear()
    del tables, sample_data_by_token, category_by_token, valid_annotations

    records, discarded = apply_min_size(records, min_size)
    discarded.update(invalid_bbox)
    log_split = split_of_logs([r.log_token for r in records])
    grouped = group_by_sample_data(records)
    total_images = len(grouped)
    print(
        f"[{name}] {total_annotations} annotations -> {len(records)} retained "
        f"on {total_images} source images",
        flush=True,
    )

    manifest: list[dict[str, Any]] = []
    crops_written = 0
    for i, (token, recs) in enumerate(sorted(grouped.items()), start=1):
        entries, written = crop_group_with_skip(
            {token: recs}, data_root, out_dir, log_split, skip_existing
        )
        manifest.extend(entries)
        crops_written += written
        if progress_every > 0 and (i % progress_every == 0 or i == total_images):
            print(
                f"[{name}] progress: {i}/{total_images} source images "
                f"processed, {crops_written} crops written",
                flush=True,
            )
    return (
        manifest,
        log_split,
        dict(discarded),
        total_annotations,
        total_images,
        crops_written,
    )


# ---------------------------------------------------------------------------
# Outputs
# ---------------------------------------------------------------------------


def write_json_atomic(path: Path, payload: Any) -> None:
    """Write JSON atomically (temporary file + ``os.replace``)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")
    os.replace(tmp, path)


def build_full_split_config(
    *,
    seed: int,
    test_frac: float,
    min_size: int,
    metadata_root: Path,
    split_of_log: dict[str, str],
    manifest: list[dict[str, Any]],
    discarded_by_category: dict[str, int],
    total_annotations: int,
) -> tuple[dict[str, Any], list[str]]:
    """Assemble the v2 split_config payload and zero-crop warnings.

    The general fields mirror :func:`crop.build_split_config`, adapted for the
    v2 mode where train comes from the official train pool and val/test are a
    log-level split of official val.
    """
    counts: Counter[tuple[str, str]] = Counter(
        (r["split"], r["category"]) for r in manifest
    )
    split_counts = Counter(r["split"] for r in manifest)
    n_total = sum(split_counts.values()) or 1
    categories = sorted({r["category"] for r in manifest})

    warnings: list[str] = []
    for c in categories:
        for split in ("val", "test"):
            if counts[(split, c)] == 0:
                warnings.append(f"category {c!r} has zero crops in split {split!r}")

    per_split_per_category = {
        split: {c: counts[(split, c)] for c in categories}
        for split in ("train", "val", "test")
    }
    logs_per_split = Counter(split_of_log.values())
    config = {
        "mode": "official-train-plus-val-log-split",
        "schema_version": SPLIT_CONFIG_VERSION,
        "seed": seed,
        "test_frac": test_frac,
        "min_size": min_size,
        "source_metadata_dirs": {
            "train": (metadata_root / "v1.0-train").as_posix(),
            "val": (metadata_root / "v1.0-val").as_posix(),
        },
        "official_test_used": False,
        "log_counts": {
            split: logs_per_split.get(split, 0)
            for split in ("train", "val", "test")
        },
        "actual_counts": dict(split_counts),
        "actual_fractions": {
            split: round(count / n_total, 6)
            for split, count in split_counts.items()
        },
        "per_split_per_category": per_split_per_category,
        "discarded_by_category": dict(sorted(discarded_by_category.items())),
        "total_annotations": total_annotations,
        "total_retained": len(manifest),
        "log_split": dict(sorted(split_of_log.items())),
        "warnings": warnings,
    }
    return config, warnings


def print_full_report(
    pool_stats: dict[str, tuple[int, int, int]],
    split_counts: dict[str, int],
    discarded_by_category: dict[str, int],
    warnings: list[str],
    out_dir: Path,
) -> None:
    """Concise totals per source pool plus final split counts."""
    print("=== nuImages v2 crop extraction report ===")
    for name, (total_annotations, n_images, n_crops) in pool_stats.items():
        print(
            f"[{name}] annotations={total_annotations} "
            f"source_images={n_images} crops_written={n_crops}"
        )
    print(f"discarded (< min-size): {sum(discarded_by_category.values())}")
    print(f"total retained      : {sum(split_counts.values())}")
    for split in ("train", "val", "test"):
        print(f"  {split:<6}: {split_counts.get(split, 0)}")
    if warnings:
        print("warnings:")
        for w in warnings:
            print(f"  - {w}")
    print(f"wrote crops and configs to {out_dir}")  # noqa: T201


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    data_root: Path = args.data_root
    metadata_root: Path = args.metadata_root
    out_dir: Path = args.out_dir

    if not data_root.is_dir():
        raise SystemExit(f"data root does not exist: {data_root}")
    if not metadata_root.is_dir():
        raise SystemExit(f"metadata root does not exist: {metadata_root}")
    if not args.overwrite and (out_dir / "manifest.json").exists():
        raise SystemExit(
            f"refusing to overwrite existing output ({out_dir}/manifest.json); "
            "pass --overwrite to proceed"
        )

    manifest: list[dict[str, Any]] = []
    split_of_log: dict[str, str] = {}
    discarded_by_category: dict[str, int] = Counter()
    total_annotations = 0
    pool_stats: dict[str, tuple[int, int, int]] = {}

    # Official train pool — every retained annotation is 'train'.
    (
        train_manifest,
        train_log_split,
        train_discarded,
        train_total,
        train_images,
        train_crops,
    ) = process_pool(
        "train",
        metadata_root / "v1.0-train",
        data_root,
        out_dir,
        split_of_logs=split_all_train,
        min_size=args.min_size,
        skip_existing=args.skip_existing,
        progress_every=args.progress_every,
    )
    manifest.extend(train_manifest)
    split_of_log.update(train_log_split)
    discarded_by_category.update(train_discarded)
    total_annotations += train_total
    pool_stats["train"] = (train_total, train_images, train_crops)

    # Official val pool — log-level split into val/test (test_frac).
    (
        val_manifest,
        val_log_split,
        val_discarded,
        val_total,
        val_images,
        val_crops,
    ) = process_pool(
        "val",
        metadata_root / "v1.0-val",
        data_root,
        out_dir,
        split_of_logs=lambda logs: split_val_logs(logs, args.seed, args.test_frac),
        min_size=args.min_size,
        skip_existing=args.skip_existing,
        progress_every=args.progress_every,
    )
    manifest.extend(val_manifest)
    split_of_log.update(val_log_split)
    discarded_by_category.update(val_discarded)
    total_annotations += val_total
    pool_stats["val"] = (val_total, val_images, val_crops)

    manifest.sort(
        key=lambda r: (r["split"], r["category"], r["annotation_token"])
    )
    write_json_atomic(
        out_dir / "manifest.json",
        {"schema_version": SCHEMA_VERSION, "crops": manifest},
    )

    config, warnings = build_full_split_config(
        seed=args.seed,
        test_frac=args.test_frac,
        min_size=args.min_size,
        metadata_root=metadata_root,
        split_of_log=split_of_log,
        manifest=manifest,
        discarded_by_category=dict(discarded_by_category),
        total_annotations=total_annotations,
    )
    write_json_atomic(out_dir / "split_config.json", config)

    print_full_report(
        pool_stats=pool_stats,
        split_counts=dict(Counter(r["split"] for r in manifest)),
        discarded_by_category=dict(discarded_by_category),
        warnings=warnings,
        out_dir=out_dir,
    )


if __name__ == "__main__":
    main()
