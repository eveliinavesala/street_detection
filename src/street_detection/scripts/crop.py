"""Extract per-object classification crops from the nuImages v1.0-mini dataset.

This script reads the nuImages v1.0-mini metadata tables (object_ann,
sample_data, sample, log, category), joins each object annotation to its
keyframe image and category, validates and filters bounding boxes, assigns
annotations to train/val/test splits by *log* id (so all frames from one log
stay in the same split), and writes cropped object images plus manifest /
split-configuration JSON files for later MobileNetV3-Small training.

Dataset notes
-------------
- nuImages bounding boxes are **amodal** boxes in absolute pixel coordinates,
  formatted as ``[x_min, y_min, x_max, y_max]``.
- Pillow's :meth:`PIL.Image.Image.crop` expects a ``(left, upper, right,
  lower)`` box where ``right`` and ``lower`` are *exclusive*, so the crop
  width is ``x_max - x_min`` and the height is ``y_max - y_min`` — the box can
  be passed through directly.
- The Keras MobileNetV3Small application model (used for training in
  notebooks/autonomous_car.ipynb) expects 224x224 RGB inputs and includes
  preprocessing inside the model (a Rescaling layer expecting [0, 255]
  inputs, include_preprocessing=True by default). Any resizing happens in
  the *training pipeline*, not here: crops are written at their native
  (amodal bbox) resolution.
- ``--min-size`` (default 32) is an **empirical data-quality filter**, not a
  framework requirement: tiny crops carry little signal and compress poorly.
  A floor of 64 may be a safer choice for training quality.

Entry point::

    python -m street_detection.scripts.crop
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image

# Documentation references:
#
# - nuImages dataset overview:
#   https://www.nuscenes.org/nuimages
#
# - nuImages schema (object_ann, sample_data, sample, log, category):
#   https://github.com/nutonomy/nuscenes-devkit/blob/master/docs/schema_nuimages.md
#
# - NuImages devkit reference implementation (data loading and rendering):
#   https://github.com/nutonomy/nuscenes-devkit/blob/master/python-sdk/nuimages/nuimages.py
#
# - Pillow crop (exclusive right/lower; width = x_max - x_min):
#   https://pillow.readthedocs.io/en/stable/reference/Image.html#PIL.Image.Image.crop
#   https://pillow.readthedocs.io/en/stable/handbook/tutorial.html#copying-a-subrectangle-from-an-image
#
# - Pillow lazy image loading (Image.open is lazy; pixel access forces load):
#   https://pillow.readthedocs.io/en/stable/reference/Image.html#PIL.Image.open
#
# - Downstream consumer of the crops (Keras MobileNetV3Small; built-in
#   preprocessing expects 224x224 RGB inputs in [0, 255], resizing applied
#   during training, not here):
#   https://keras.io/api/applications/mobilenet/mobilenet_models/#mobilenetv3small-function

SCHEMA_VERSION = 1

JSONTables = dict[str, list[dict[str, Any]]]
TokenIndex = dict[str, dict[str, Any]]


@dataclass
class CropRecord:
    """One retained annotation destined to become a crop."""

    annotation_token: str
    bbox: tuple[int, int, int, int]
    category: str
    category_token: str
    sample_data_token: str
    sample_token: str
    log_token: str
    camera: str
    source_image: str
    width: int
    height: int
    crop_width: int = field(init=False)
    crop_height: int = field(init=False)

    def __post_init__(self) -> None:
        x_min, y_min, x_max, y_max = self.bbox
        self.crop_width = x_max - x_min
        self.crop_height = y_max - y_min

    @property
    def category_dir(self) -> str:
        return sanitize_category(self.category)


@dataclass
class DiscardRecord:
    """One annotation skipped by the min-size filter."""

    category: str
    bbox: tuple[int, int, int, int]
    reason: str


# ---------------------------------------------------------------------------
# Loading and indexing
# ---------------------------------------------------------------------------


def load_tables(meta_dir: Path, names: list[str]) -> JSONTables:
    """Load the requested metadata JSON tables from *meta_dir*."""
    tables: JSONTables = {}
    for name in names:
        path = meta_dir / f"{name}.json"
        if not path.is_file():
            raise FileNotFoundError(f"missing metadata table: {path}")
        with path.open("r", encoding="utf-8") as f:
            tables[name] = json.load(f)
    return tables


def build_index(table: list[dict[str, Any]], key: str) -> TokenIndex:
    """Index rows of *table* by their *key* (usually 'token')."""
    index: TokenIndex = {}
    for row in table:
        token = row.get(key)
        if not isinstance(token, str):
            raise ValueError(f"row without valid {key!r} in table: {row!r}")
        if token in index:
            raise ValueError(f"duplicate {key} {token!r} in table")
        index[token] = row
    return index


# ---------------------------------------------------------------------------
# Joining and validation
# ---------------------------------------------------------------------------


def camera_from_filename(filename: str) -> str:
    """Parse the camera name from a sample_data ``filename``.

    e.g. ``"samples/CAM_FRONT/x.jpg" -> "CAM_FRONT"``.
    """
    parts = Path(filename).parts
    if len(parts) < 2 or not parts[0] == "samples":
        raise ValueError(f"unexpected sample_data filename: {filename!r}")
    return parts[1]


def join_annotations(
    tables: JSONTables, data_root: Path, sample_data_by_token: TokenIndex
) -> list[CropRecord]:
    """Join object_ann rows to sample_data/sample/log/category and validate.

    Returns one :class:`CropRecord` per annotation (no size filtering here —
    that is :func:`apply_min_size`'s job). Unresolved references, invalid
    bboxes or missing source images raise immediately with informative errors.
    """
    sample_by_token = build_index(tables["sample"], "token")
    log_by_token = build_index(tables["log"], "token")
    category_by_token = build_index(tables["category"], "token")

    retained: list[CropRecord] = []

    for i, ann in enumerate(tables["object_ann"]):
        where = f"object_ann[{i}] token={ann.get('token')!r}"
        sample_data_token = ann.get("sample_data_token")
        if sample_data_token not in sample_data_by_token:
            raise KeyError(f"{where}: unresolved sample_data_token {sample_data_token!r}")
        sample_data = sample_data_by_token[sample_data_token]
        if not sample_data.get("is_key_frame", False):
            raise ValueError(
                f"{where}: sample_data {sample_data_token!r} is not a key frame"
            )

        sample_token = sample_data.get("sample_token")
        if sample_token not in sample_by_token:
            raise KeyError(
                f"{where}: sample_data {sample_data_token!r} has unresolved "
                f"sample_token {sample_token!r}"
            )
        sample = sample_by_token[sample_token]
        log_token = sample.get("log_token")
        if log_token not in log_by_token:
            raise KeyError(
                f"{where}: sample {sample_token!r} has unresolved log_token {log_token!r}"
            )

        category_token = ann.get("category_token")
        if category_token not in category_by_token:
            raise KeyError(f"{where}: unresolved category_token {category_token!r}")
        category_name = category_by_token[category_token].get("name")
        if not isinstance(category_name, str):
            raise ValueError(f"{where}: category {category_token!r} has no name")

        bbox_raw = ann.get("bbox")
        width, height = sample_data["width"], sample_data["height"]
        bbox = validate_bbox(bbox_raw, width, height, where)

        filename = sample_data.get("filename")
        if not isinstance(filename, str) or not filename:
            raise ValueError(f"{where}: sample_data {sample_data_token!r} has no filename")
        source_path = data_root / filename
        if not source_path.is_file():
            raise FileNotFoundError(
                f"{where}: source image does not exist: {source_path}"
            )

        x_min, y_min, x_max, y_max = bbox

        retained.append(
            CropRecord(
                annotation_token=str(ann["token"]),
                bbox=bbox,
                category=category_name,
                category_token=str(category_token),
                sample_data_token=str(sample_data_token),
                sample_token=str(sample_token),
                log_token=str(log_token),
                camera=camera_from_filename(filename),
                source_image=filename,
                width=int(width),
                height=int(height),
            )
        )

    return retained


def validate_bbox(
    bbox_raw: Any, width: int, height: int, where: str
) -> tuple[int, int, int, int]:
    """Validate an amodal bbox against metadata image dimensions."""
    if not isinstance(bbox_raw, (list, tuple)) or len(bbox_raw) != 4:
        raise ValueError(f"{where}: bbox must be 4 values, got {bbox_raw!r}")
    if not all(isinstance(v, int) and not isinstance(v, bool) for v in bbox_raw):
        raise ValueError(f"{where}: bbox values must be integers, got {bbox_raw!r}")
    x_min, y_min, x_max, y_max = (int(v) for v in bbox_raw)
    if not 0 <= x_min < x_max <= width:
        raise ValueError(
            f"{where}: invalid x range ({x_min}, {x_max}) for width {width}"
        )
    if not 0 <= y_min < y_max <= height:
        raise ValueError(
            f"{where}: invalid y range ({y_min}, {y_max}) for height {height}"
        )
    return (x_min, y_min, x_max, y_max)


# ---------------------------------------------------------------------------
# Splitting
# ---------------------------------------------------------------------------


def compute_log_splits(
    log_tokens: list[str],
    val_frac: float,
    test_frac: float,
    seed: int = 42,
) -> dict[str, str]:
    """Assign each log (and transitively its annotations) to train/val/test."""
    if not 0.0 <= val_frac < 1.0 or not 0.0 <= test_frac < 1.0:
        raise ValueError("fractions must be within [0, 1)")
    if val_frac + test_frac >= 1.0:
        raise ValueError(f"val_frac + test_frac must be < 1, got {val_frac}+{test_frac}")

    logs = sorted(set(log_tokens))
    rng = random.Random(seed)
    rng.shuffle(logs)
    n_val = round(len(logs) * val_frac)
    n_test = round(len(logs) * test_frac)
    n_train = len(logs) - n_val - n_test

    split_of: dict[str, str] = {}
    for split, group in (
        ("train", logs[:n_train]),
        ("val", logs[n_train : n_train + n_val]),
        ("test", logs[n_train + n_val :]),
    ):
        for log_token in group:
            split_of[log_token] = split
    return split_of


def group_by_sample_data(records: list[CropRecord]) -> dict[str, list[CropRecord]]:
    """Group retained records by their shared source image (sample_data_token)."""
    groups: dict[str, list[CropRecord]] = defaultdict(list)
    for rec in records:
        groups[rec.sample_data_token].append(rec)
    return dict(groups)


def sanitize_category(name: str) -> str:
    """Turn a dotted category name into a filesystem-safe directory name."""
    return name.replace(".", "_")


# ---------------------------------------------------------------------------
# Cropping and outputs
# ---------------------------------------------------------------------------

JPEG_QUALITY = 95


def crop_and_save(
    groups: dict[str, list[CropRecord]],
    data_root: Path,
    out_dir: Path,
    split_of_log: dict[str, str],
) -> list[dict[str, Any]]:
    """Open each source image once and write all its crops.

    Every record must have its ``split`` attribute set before calling.
    Returns the manifest records.
    """
    manifest: list[dict[str, Any]] = []
    for sample_data_token, recs in sorted(groups.items()):
        source_path = data_root / recs[0].source_image
        with Image.open(source_path) as im:  # context manager guarantees close
            rgb = im.convert("RGB")
            try:
                for rec in recs:
                    split = split_of_log[rec.log_token]
                    x_min, y_min, x_max, y_max = rec.bbox
                    crop = rgb.crop(
                        (x_min, y_min, x_max, y_max)
                    )  # (left, upper, right, lower); right/lower exclusive
                    category_dir = rec.category_dir
                    dest_dir = out_dir / split / category_dir
                    dest_dir.mkdir(parents=True, exist_ok=True)
                    crop_path = dest_dir / f"{rec.annotation_token}.jpg"
                    crop.save(crop_path, format="JPEG", quality=JPEG_QUALITY)
                    manifest.append(
                        {
                            "crop_path": crop_path.relative_to(out_dir).as_posix(),
                            "split": split,
                            "category": rec.category,
                            "category_dir": category_dir,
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
            finally:
                rgb.close()
    manifest.sort(key=lambda r: (r["split"], r["category"], r["annotation_token"]))
    return manifest


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")


# ---------------------------------------------------------------------------
# CLI / report
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m street_detection.scripts.crop",
        description="Extract bounding-box object crops from nuImages v1.0-mini.",
    )
    parser.add_argument("--data-root", default="nuimages-v1.0-mini", type=Path)
    parser.add_argument(
        "--meta-dir",
        default=None,
        type=Path,
        help="Metadata directory (default: <data-root>/v1.0-mini).",
    )
    parser.add_argument("--out-dir", default="crops-mini", type=Path)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--min-size", default=32, type=int)
    parser.add_argument("--val-frac", default=0.15, type=float)
    parser.add_argument("--test-frac", default=0.15, type=float)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run joins/validation/split/stats but write nothing.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow writing even if the output directory already has a manifest.",
    )
    args = parser.parse_args(argv)
    if args.meta_dir is None:
        args.meta_dir = args.data_root / "v1.0-mini"
    return args


def apply_min_size(
    records: list[CropRecord], min_size: int
) -> tuple[list[CropRecord], dict[str, int]]:
    """Filter records whose crop is smaller than *min_size* on either side.

    Strict comparison: a crop with ``width == min_size`` (or height) is kept.
    """
    kept: list[CropRecord] = []
    discarded: Counter[str] = Counter()
    for rec in records:
        if rec.crop_width < min_size or rec.crop_height < min_size:
            discarded[rec.category] += 1
        else:
            kept.append(rec)
    return kept, dict(discarded)


def build_split_config(
    *,
    seed: int,
    val_frac: float,
    test_frac: float,
    min_size: int,
    split_of_log: dict[str, str],
    manifest: list[dict[str, Any]],
    discarded_by_category: dict[str, int],
    total_annotations: int,
) -> tuple[dict[str, Any], list[str]]:
    """Assemble the split_config payload and zero-crop warnings."""
    counts: Counter[tuple[str, str]] = Counter(
        (r["split"], r["category"]) for r in manifest
    )
    split_counts = Counter(r["split"] for r in manifest)
    n_total = sum(v for _, v in split_counts.items()) or 1

    categories = sorted({r["category"] for r in manifest})
    per_split_per_category = {
        split: {c: counts[(split, c)] for c in categories} for split in ("train", "val", "test")
    }

    warnings: list[str] = []
    for c in categories:
        for split in ("val", "test"):
            if counts[(split, c)] == 0:
                warnings.append(f"category {c!r} has zero crops in split {split!r}")

    config = {
        "seed": seed,
        "requested_fractions": {"val": val_frac, "test": test_frac},
        "actual_counts": dict(split_counts),
        "actual_fractions": {
            split: round(count / n_total, 6) for split, count in split_counts.items()
        },
        "min_size": min_size,
        "log_split": dict(sorted(split_of_log.items())),
        "per_split_per_category": per_split_per_category,
        "discarded_by_category": dict(sorted(discarded_by_category.items())),
        "total_annotations": total_annotations,
        "total_retained": len(manifest),
        "warnings": warnings,
    }
    return config, warnings


def print_report(
    total_annotations: int,
    discarded_by_category: dict[str, int],
    retained: int,
    split_counts: dict[str, int],
    warnings: list[str],
    dry_run: bool,
    out_dir: Path,
) -> None:
    print("=== nuImages crop extraction report ===")
    print(f"total annotations : {total_annotations}")
    print(f"discarded         : {sum(discarded_by_category.values())}")
    for cat, n in sorted(discarded_by_category.items()):
        print(f"    {cat:<40} {n}")
    print(f"retained          : {retained}")
    for split in ("train", "val", "test"):
        print(f"  {split:<6}: {split_counts.get(split, 0)}")
    if warnings:
        print("warnings:")
        for w in warnings:
            print(f"  - {w}")
    tag = "DRY RUN — nothing written" if dry_run else f"wrote crops to {out_dir}"
    print(tag)  # noqa: T201


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    data_root: Path = args.data_root
    out_dir: Path = args.out_dir

    if not data_root.is_dir():
        raise SystemExit(f"data root does not exist: {data_root}")
    if not args.overwrite and (out_dir / "manifest.json").exists():
        raise SystemExit(
            f"refusing to overwrite existing output ({out_dir}/manifest.json); "
            "pass --overwrite to proceed"
        )

    tables = load_tables(
        args.meta_dir, ["object_ann", "sample_data", "sample", "log", "category"]
    )
    sample_data_by_token = build_index(tables["sample_data"], "token")

    records = join_annotations(tables, data_root, sample_data_by_token)
    records, discarded_by_category = apply_min_size(records, args.min_size)

    grouped = group_by_sample_data(records)
    split_of_log = compute_log_splits(
        [r.log_token for r in records], args.val_frac, args.test_frac, seed=args.seed
    )

    if args.dry_run:
        manifest: list[dict[str, Any]] = []
        for rec in records:
            split = split_of_log[rec.log_token]
            manifest.append(
                {
                    "split": split,
                    "category": rec.category,
                    "annotation_token": rec.annotation_token,
                    "crop_width": rec.crop_width,
                    "crop_height": rec.crop_height,
                }
            )
    else:
        manifest = crop_and_save(grouped, data_root, out_dir, split_of_log)
        write_json(out_dir / "manifest.json", {"schema_version": SCHEMA_VERSION, "crops": manifest})

    config, warnings = build_split_config(
        seed=args.seed,
        val_frac=args.val_frac,
        test_frac=args.test_frac,
        min_size=args.min_size,
        split_of_log=split_of_log,
        manifest=manifest,
        discarded_by_category=dict(discarded_by_category),
        total_annotations=len(tables["object_ann"]),
    )
    if not args.dry_run:
        write_json(out_dir / "split_config.json", config)

    print_report(
        total_annotations=len(tables["object_ann"]),
        discarded_by_category=dict(discarded_by_category),
        retained=len(manifest),
        split_counts=dict(Counter(r["split"] for r in manifest)),
        warnings=warnings,
        dry_run=args.dry_run,
        out_dir=out_dir,
    )


if __name__ == "__main__":
    main()
