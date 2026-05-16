"""MIMIC-CXR dataset loader.

The Kaggle dump (https://www.kaggle.com/datasets/simhadrisadaram/mimic-cxr-dataset)
ships as a CSV with at least `image_path` and `text` columns where `text`
is the free-text radiology report. We normalise it into a Pandas DataFrame
the rest of the system consumes.

We support two on-disk layouts:
1. Pre-extracted: data/raw/mimic_cxr.csv + data/raw/images/<id>.jpg
2. Custom: pass any path containing the same columns to `load_reports()`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

import pandas as pd

from src.utils.config import PATHS
from src.utils.logging_utils import get_logger

log = get_logger(__name__)


# Map MIMIC-CXR free text into the same 15 CheXpert-style labels the
# MIMIC-CXR-VQA paper uses for question generation.
LABEL_PATTERNS: dict[str, list[str]] = {
    "Atelectasis": [r"atelecta"],
    "Cardiomegaly": [r"cardiomegal", r"enlarged cardiac silhouette"],
    "Consolidation": [r"consolidat"],
    "Edema": [r"\bedema\b", r"pulmonary edema"],
    "Enlarged Cardiomediastinum": [r"enlarged (cardio)?mediastin", r"widened mediastin"],
    "Fracture": [r"fractur"],
    "Lung Lesion": [r"lung (lesion|mass|nodule)", r"pulmonary (lesion|nodule|mass)"],
    "Lung Opacity": [r"opaciti", r"opacification"],
    "No Finding": [r"\bno (acute )?(findings?|abnormalit)"],
    "Pleural Effusion": [r"pleural effusion"],
    "Pleural Other": [r"pleural (thickening|scarring|plaque)"],
    "Pneumonia": [r"pneumoni"],
    "Pneumothorax": [r"pneumothora"],
    "Support Devices": [
        r"\b(et tube|endotracheal|tracheostomy)\b",
        r"\b(picc|central line|chest tube)\b",
        r"\bpacemaker\b",
    ],
    "Heart": [r"\bheart\b", r"cardiac silhouette"],
}


@dataclass
class Record:
    """One radiology study after normalisation."""

    record_id: str
    image_path: str
    report: str
    labels: dict[str, int]  # 1 positive, 0 explicit-negative, -1 missing

    def positive_labels(self) -> list[str]:
        return [k for k, v in self.labels.items() if v == 1]


def _label_one(text: str, patterns: list[str]) -> int:
    """1 if any pattern matches, -1 if not mentioned."""
    if not text:
        return -1
    lo = text.lower()
    for p in patterns:
        if re.search(p, lo):
            # Heuristic: if a negation cue precedes the match within 5 words,
            # treat as explicit negative.
            for m in re.finditer(p, lo):
                window = lo[max(0, m.start() - 40) : m.start()]
                if re.search(r"\b(no|without|free of|negative for)\b\s*$", window):
                    return 0
            return 1
    return -1


def derive_labels(report: str) -> dict[str, int]:
    return {label: _label_one(report, pats) for label, pats in LABEL_PATTERNS.items()}


def load_reports(
    csv_path: Path | str | None = None,
    *,
    image_root: Path | str | None = None,
    limit: int | None = None,
) -> pd.DataFrame:
    """Load reports CSV into a normalised DataFrame.

    Returned columns: ``record_id``, ``image_path``, ``report``, plus one
    column per CheXpert-like label.
    """
    csv_path = Path(csv_path) if csv_path else PATHS.data_raw / "mimic_cxr.csv"
    if not csv_path.exists():
        raise FileNotFoundError(
            f"MIMIC-CXR CSV not found at {csv_path}. Download from "
            "https://www.kaggle.com/datasets/simhadrisadaram/mimic-cxr-dataset "
            "and unzip into data/raw/."
        )

    log.info("Loading reports from %s", csv_path)
    df = pd.read_csv(csv_path)
    df.columns = [c.strip().lower() for c in df.columns]

    if "text" not in df.columns:
        raise ValueError(
            "Expected a 'text' column with the radiology report. "
            f"Got columns: {list(df.columns)}"
        )

    if "image_path" not in df.columns:
        # Some dumps store the filename in 'image' or 'path'
        for cand in ("image", "path", "filename"):
            if cand in df.columns:
                df = df.rename(columns={cand: "image_path"})
                break
        else:
            df["image_path"] = ""

    if "record_id" not in df.columns:
        df["record_id"] = [f"r{i:07d}" for i in range(len(df))]

    if image_root:
        root = Path(image_root)
        df["image_path"] = df["image_path"].apply(
            lambda p: str(root / p) if p and not Path(p).is_absolute() else p
        )

    df = df.rename(columns={"text": "report"})
    df["report"] = df["report"].fillna("").astype(str).str.strip()
    df = df[df["report"].str.len() > 0].reset_index(drop=True)

    if limit:
        df = df.head(limit).reset_index(drop=True)

    log.info("Loaded %d records", len(df))

    # Attach derived labels — done in one pass so downstream code can
    # filter by pathology cheaply.
    label_rows = df["report"].apply(derive_labels).tolist()
    label_df = pd.DataFrame(label_rows)
    df = pd.concat([df, label_df], axis=1)

    return df


def iter_records(df: pd.DataFrame) -> Iterator[Record]:
    label_cols = list(LABEL_PATTERNS.keys())
    for row in df.itertuples(index=False):
        labels = {c: int(getattr(row, c.replace(" ", "_"), -1)) for c in label_cols}
        yield Record(
            record_id=str(row.record_id),
            image_path=str(row.image_path),
            report=str(row.report),
            labels=labels,
        )


def train_val_test_split(
    df: pd.DataFrame, val_frac: float = 0.05, test_frac: float = 0.05, seed: int = 13
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Deterministic shuffle + split by record_id."""
    shuffled = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    n = len(shuffled)
    n_val = int(n * val_frac)
    n_test = int(n * test_frac)
    test = shuffled.iloc[:n_test].reset_index(drop=True)
    val = shuffled.iloc[n_test : n_test + n_val].reset_index(drop=True)
    train = shuffled.iloc[n_test + n_val :].reset_index(drop=True)
    return train, val, test
