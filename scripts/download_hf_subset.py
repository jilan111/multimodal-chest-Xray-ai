"""Download a small, real radiology dataset from HuggingFace as a Kaggle substitute.

Default: ``mdwiratathya/ROCO-radiology`` test split — radiology image + caption pairs.
The dataset's captions function as one-line reports. Filters to chest X-rays
(by keyword in the caption) and writes a CSV + images compatible with
``src.data.dataset.load_reports``.

Usage:
    python scripts/download_hf_subset.py --limit 300 --filter-chest
"""

from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.config import PATHS
from src.utils.logging_utils import get_logger

log = get_logger(__name__)


CHEST_KEYWORDS = [
    "chest", "thorax", "lung", "pulmonary", "pleural", "cardio",
    "pneumo", "rib", "mediastin", "bronch", "tracheal",
]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", default="mdwiratathya/ROCO-radiology")
    p.add_argument("--split", default="test")
    p.add_argument("--limit", type=int, default=300)
    p.add_argument("--filter-chest", action="store_true",
                   help="keep only rows whose caption mentions chest/thorax/lung etc.")
    p.add_argument("--out-csv", type=Path, default=PATHS.data_raw / "mimic_cxr.csv")
    p.add_argument("--out-images", type=Path, default=PATHS.data_raw / "images")
    args = p.parse_args()

    args.out_images.mkdir(parents=True, exist_ok=True)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)

    from datasets import load_dataset  # heavy import, do here

    log.info("Loading HF dataset: %s [%s]", args.dataset, args.split)
    ds = load_dataset(args.dataset, split=args.split, streaming=True)

    # ROCO-radiology fields: 'image' (PIL.Image), 'caption' (str), 'image_id', maybe 'modality'
    written = 0
    rows: list[dict] = []
    pbar = tqdm(total=args.limit, desc="Streaming + filtering")
    for i, ex in enumerate(ds):
        caption = (ex.get("caption") or ex.get("text") or "").strip()
        if not caption:
            continue
        if args.filter_chest and not any(k in caption.lower() for k in CHEST_KEYWORDS):
            continue
        img = ex.get("image")
        if img is None:
            continue
        # Some HF datasets give a dict-like {bytes, path}
        if isinstance(img, dict):
            img = Image.open(io.BytesIO(img["bytes"]))
        if not isinstance(img, Image.Image):
            continue
        rid = f"hf_{written:06d}"
        out_img = args.out_images / f"{rid}.jpg"
        img.convert("RGB").save(out_img, "JPEG", quality=85)
        rows.append({
            "record_id": rid,
            "image_path": str(out_img),
            "text": caption,
        })
        written += 1
        pbar.update(1)
        if written >= args.limit:
            break
    pbar.close()

    if not rows:
        raise SystemExit(
            "No rows matched. Try without --filter-chest or pick a different "
            "dataset (e.g., --dataset eltorio/ROCOv2-radiology)."
        )

    import pandas as pd

    df = pd.DataFrame(rows)
    df.to_csv(args.out_csv, index=False)
    log.info("Wrote %d rows → %s", len(df), args.out_csv)
    log.info("Images → %s", args.out_images)


if __name__ == "__main__":
    main()
