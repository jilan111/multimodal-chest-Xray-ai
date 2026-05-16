"""Stage a working subset of the Kaggle MIMIC-CXR dump into data/raw/.

After running ``kagglehub.dataset_download("simhadrisadaram/mimic-cxr-dataset")``
the data lives under ``~/.cache/kagglehub/.../mimic-cxr-dataset/<version>/``.
This script:

  * locates the CSV in the cache
  * normalises column names (record_id / image_path / text)
  * copies the first N rows + their referenced images into data/raw/
  * writes the normalised CSV at data/raw/mimic_cxr.csv

The result is exactly what ``src.data.dataset.load_reports`` expects.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pandas as pd

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.config import PATHS
from src.utils.logging_utils import get_logger

log = get_logger(__name__)


def _find_csv(root: Path) -> Path:
    candidates = list(root.rglob("*.csv"))
    if not candidates:
        raise FileNotFoundError(f"No CSV found under {root}")
    # Prefer the largest CSV (the manifest is usually the biggest one).
    candidates.sort(key=lambda p: p.stat().st_size, reverse=True)
    return candidates[0]


def _find_image_root(root: Path) -> Path | None:
    """Find a directory containing the image files referenced in the CSV."""
    for p in root.rglob("*"):
        if p.is_dir() and any(
            f.suffix.lower() in {".jpg", ".jpeg", ".png"} for f in p.iterdir() if f.is_file()
        ):
            return p
    return None


def _resolve_image(name: str, image_root: Path | None, dump_root: Path) -> Path | None:
    if not name:
        return None
    p = Path(name)
    if p.is_absolute() and p.exists():
        return p
    # Try the explicit image root first, then a broad search under the dump root.
    for base in [image_root, dump_root]:
        if base is None:
            continue
        cand = base / name
        if cand.exists():
            return cand
        # Last-resort: search by basename
        matches = list(base.rglob(p.name))
        if matches:
            return matches[0]
    return None


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--cache",
        type=Path,
        default=Path.home() / ".cache" / "kagglehub" / "datasets"
        / "simhadrisadaram" / "mimic-cxr-dataset",
    )
    p.add_argument("--limit", type=int, default=200, help="rows to keep")
    p.add_argument("--out-csv", type=Path, default=PATHS.data_raw / "mimic_cxr.csv")
    p.add_argument("--out-images", type=Path, default=PATHS.data_raw / "images")
    p.add_argument("--copy-images", action="store_true",
                   help="copy images into data/raw/images (otherwise leave references absolute)")
    args = p.parse_args()

    # The kagglehub layout is .cache/.../mimic-cxr-dataset/<version>/...
    if args.cache.exists() and any(args.cache.iterdir()):
        # Pick the most recent version directory
        versions = sorted(
            (d for d in args.cache.iterdir() if d.is_dir()),
            key=lambda d: d.stat().st_mtime,
            reverse=True,
        )
        if versions:
            root = versions[0]
        else:
            root = args.cache
    else:
        raise SystemExit(
            f"Kagglehub cache not found at {args.cache}. Run:\n"
            f"  python -c 'import kagglehub; "
            f"kagglehub.dataset_download(\"simhadrisadaram/mimic-cxr-dataset\")'"
        )
    log.info("Using dump root: %s", root)

    csv_path = _find_csv(root)
    log.info("Found CSV: %s", csv_path)
    df = pd.read_csv(csv_path)
    df.columns = [c.strip().lower() for c in df.columns]
    log.info("Loaded %d rows · columns: %s", len(df), list(df.columns))

    if "text" not in df.columns:
        raise SystemExit(
            f"Expected a 'text' column in {csv_path}. Got {list(df.columns)}."
        )

    if "image_path" not in df.columns:
        for cand in ("image", "path", "filename", "image_id", "img"):
            if cand in df.columns:
                df = df.rename(columns={cand: "image_path"})
                break
        else:
            df["image_path"] = ""

    if "record_id" not in df.columns:
        for cand in ("study_id", "id", "subject_id", "dicom_id"):
            if cand in df.columns:
                df = df.rename(columns={cand: "record_id"})
                break
        else:
            df["record_id"] = [f"r{i:07d}" for i in range(len(df))]

    df = df[df["text"].astype(str).str.strip().str.len() > 0].copy()
    df["record_id"] = df["record_id"].astype(str)
    df = df.head(args.limit).reset_index(drop=True)
    log.info("Selected first %d rows", len(df))

    image_root = _find_image_root(root)
    log.info("Image directory candidate: %s", image_root)

    # Resolve image paths
    resolved: list[str] = []
    args.out_images.mkdir(parents=True, exist_ok=True)
    for rec, name in zip(df["record_id"], df["image_path"]):
        src = _resolve_image(str(name), image_root, root)
        if src is None:
            resolved.append("")
            continue
        if args.copy_images:
            dst = args.out_images / f"{rec}{src.suffix}"
            if not dst.exists():
                shutil.copy2(src, dst)
            resolved.append(str(dst))
        else:
            resolved.append(str(src))
    df["image_path"] = resolved

    n_have_images = sum(1 for x in resolved if x)
    log.info("Resolved images for %d / %d rows", n_have_images, len(df))

    keep_cols = ["record_id", "image_path", "text"] + [
        c for c in df.columns if c not in {"record_id", "image_path", "text"}
    ]
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    df[keep_cols].to_csv(args.out_csv, index=False)
    log.info("Wrote subset CSV: %s", args.out_csv)


if __name__ == "__main__":
    main()
