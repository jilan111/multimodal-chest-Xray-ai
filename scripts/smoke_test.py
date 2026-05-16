"""End-to-end smoke test using stub models.

Builds a tiny synthetic dataset, runs the full QA + report-generation
pipeline against it, and verifies every component end-to-end without
needing GPU, MedGemma, ColPali, or the Kaggle download. Use this to
validate the system before plugging in real models.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
from PIL import Image

from src.data.dataset import derive_labels
from src.data.qa_builder import build_qa_pairs, write_jsonl
from src.evaluation.metrics import evaluate_pairs
from src.models.registry import get_retriever, get_vlm
from src.qa.index import build_sentence_index
from src.qa.pipeline import QAPipeline
from src.report_generation.generator import ReportGenerator
from src.utils.config import PATHS
from src.utils.logging_utils import get_logger

log = get_logger(__name__)


SYNTH_REPORTS = [
    ("rec_001", "Small left pleural effusion is observed. The lungs are otherwise clear. "
                "No pneumothorax. Cardiac silhouette is within normal limits."),
    ("rec_002", "Moderate cardiomegaly noted. Pulmonary vascular congestion. No focal "
                "consolidation. No pleural effusion."),
    ("rec_003", "Right lower lobe consolidation consistent with pneumonia. No pneumothorax. "
                "Heart size is normal."),
    ("rec_004", "Endotracheal tube tip is 3 cm above the carina. Right internal jugular "
                "central venous catheter terminates in the SVC."),
    ("rec_005", "No acute cardiopulmonary findings. Lungs are clear. Heart size normal. "
                "No pleural effusion or pneumothorax."),
    ("rec_006", "Bibasilar atelectasis. Small bilateral pleural effusions. Mild "
                "pulmonary edema. Cardiomegaly noted."),
    ("rec_007", "Left apical pneumothorax. No mediastinal shift. Lung volumes are "
                "preserved on the right."),
    ("rec_008", "Diffuse interstitial opacities consistent with pulmonary edema. "
                "Moderate cardiomegaly. Bilateral pleural effusions."),
]


def _make_synthetic_image(path: Path, seed: int) -> None:
    """Create a tiny gradient PNG so PIL can open it."""
    import numpy as np

    rng = np.random.default_rng(seed)
    arr = (rng.integers(80, 200, size=(64, 64, 3))).astype("uint8")
    Image.fromarray(arr, "RGB").save(path)


def main() -> None:
    out_root = PATHS.data_processed / "smoke_test"
    out_root.mkdir(parents=True, exist_ok=True)
    img_dir = out_root / "images"
    img_dir.mkdir(exist_ok=True)

    rows: list[dict] = []
    for i, (rid, report) in enumerate(SYNTH_REPORTS):
        img_path = img_dir / f"{rid}.png"
        _make_synthetic_image(img_path, seed=i)
        rows.append(
            {
                "record_id": rid,
                "image_path": str(img_path),
                "report": report,
                **derive_labels(report),
            }
        )

    df = pd.DataFrame(rows)
    log.info("Synthetic corpus: %d records · %d label columns", len(df), len(df.columns) - 3)

    # 1. QA builder ---------------------------------------------------------
    pairs = build_qa_pairs(df, questions_per_category=1, progress=False)
    qa_path = out_root / "qa.jsonl"
    write_jsonl(pairs, qa_path)
    log.info("QA pairs generated: %d", len(pairs))

    # 2. Index --------------------------------------------------------------
    retriever = get_retriever("stub")
    index = build_sentence_index(df, retriever)
    log.info("Sentence index: %d vectors · dim=%d", len(index.metadata), index.dim)

    # 3. Report generation --------------------------------------------------
    vlm = get_vlm("stub")
    gen = ReportGenerator(vlm, retriever=retriever, index=index, top_k=3)

    direct = gen.generate(df.iloc[0]["image_path"], mode="direct")
    rag = gen.generate(df.iloc[0]["image_path"], mode="rag")
    log.info("Direct report: %s", direct.text.replace("\n", " · ")[:140])
    log.info("RAG report:    %s", rag.text.replace("\n", " · ")[:140])
    log.info("RAG retrieved %d excerpts", len(rag.retrieved))

    # 4. QA pipeline --------------------------------------------------------
    qa = QAPipeline(vlm, retriever, index, top_k=3)
    ans = qa.answer(df.iloc[0]["image_path"], "Is there evidence of pleural effusion?")
    log.info("QA answer: %s", ans.answer)
    log.info("QA retrieved %d excerpts (first: %s)",
             len(ans.retrieved),
             ans.retrieved[0].text[:80] if ans.retrieved else "(none)")

    # 5. Metrics ------------------------------------------------------------
    preds = [rag.text]
    refs = [df.iloc[0]["report"]]
    metrics = evaluate_pairs(preds, refs, compute_bertscore=False)
    log.info("Metrics (single sample): %s", metrics.to_dict())

    # 6. Persist for the UI -------------------------------------------------
    summary = {
        "n_records": len(df),
        "n_qa_pairs": len(pairs),
        "index_size": len(index.metadata),
        "sample_report_direct": direct.text,
        "sample_report_rag": rag.text,
        "sample_qa": ans.to_dict(),
        "metrics": metrics.to_dict(),
    }
    (out_root / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    log.info("✅ Smoke test complete · output at %s", out_root)


if __name__ == "__main__":
    main()
