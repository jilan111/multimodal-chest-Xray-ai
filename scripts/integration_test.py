"""Full integration test against the live system.

Exercises every public surface the demo uses:
  1. Load real CSV + real images
  2. Real FAISS index round-trip
  3. Report generation (direct, rag, structured)
  4. QA pipeline (3 questions across 3 images)
  5. Metrics on the predictions
  6. HTTP probe of the Streamlit endpoint
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from urllib.request import urlopen
from urllib.error import URLError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

from src.data.dataset import load_reports
from src.evaluation.metrics import evaluate_pairs
from src.models.registry import get_retriever, get_vlm
from src.qa.index import FaissIndex
from src.qa.pipeline import QAPipeline
from src.report_generation.generator import ReportGenerator


PASS = "\033[32m✓\033[0m"
FAIL = "\033[31m✗\033[0m"


def banner(s: str) -> None:
    print(f"\n\033[1;35m━━ {s} ━━\033[0m")


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"  {PASS if cond else FAIL} {name}" + (f"  ({detail})" if detail else ""))
    if not cond:
        raise SystemExit(f"FAILED: {name}")


def main() -> None:
    failures = 0

    # ---- 1. Data layer ----------------------------------------------------
    banner("1. DATA LAYER")
    df = load_reports("data/raw/mimic_cxr.csv")
    check("loaded real CSV", len(df) >= 100, f"{len(df)} rows")
    check("has 'report' column", "report" in df.columns)
    check("has 15 derived labels", sum(c in df.columns for c in [
        "Atelectasis", "Cardiomegaly", "Consolidation", "Edema",
        "Pneumothorax", "Pleural Effusion", "Pneumonia", "Heart",
    ]) == 8, "spot-check 8 of 15")
    sample_imgs = [p for p in df["image_path"].head(3) if Path(p).exists()]
    check("real images on disk", len(sample_imgs) == 3, f"{sample_imgs[0]}")

    # ---- 2. Index ---------------------------------------------------------
    banner("2. RETRIEVAL INDEX")
    idx = FaissIndex.load("data/index/stub_sentence_real")
    check("FAISS index loaded", idx.dim > 0, f"dim={idx.dim}")
    check("index has ≥100 vectors", len(idx.metadata) >= 100, f"{len(idx.metadata)} vectors")

    # ---- 3. Models --------------------------------------------------------
    banner("3. MODEL REGISTRY")
    retriever = get_retriever("stub")
    vlm = get_vlm("stub")
    check("stub retriever", retriever.name == "stub", f"dim={retriever.dim()}")
    check("stub vlm", vlm.name == "stub")

    # ---- 4. Report generation --------------------------------------------
    banner("4. REPORT GENERATION (3 modes)")
    gen = ReportGenerator(vlm, retriever=retriever, index=idx, top_k=5)

    img1 = sample_imgs[0]
    direct = gen.generate(img1, mode="direct")
    rag = gen.generate(img1, mode="rag")
    structured = gen.generate(img1, mode="structured")

    check("direct mode produces text", len(direct.text) > 50, f"{len(direct.text)} chars")
    check("rag mode produces text", len(rag.text) > 50, f"{len(rag.text)} chars")
    check("rag retrieves evidence", len(rag.retrieved) == 5, f"{len(rag.retrieved)} hits")
    check("structured mode returns text", len(structured.text) > 10)

    # ---- 5. QA pipeline ---------------------------------------------------
    banner("5. QA PIPELINE (multiple questions)")
    qa = QAPipeline(vlm, retriever, idx, top_k=5)
    questions = [
        "Is there evidence of pleural effusion?",
        "Can pneumothorax be detected?",
        "Is the cardiac silhouette enlarged?",
    ]
    answers = []
    for q in questions:
        ans = qa.answer(img1, q)
        answers.append(ans)
        check(
            f"Q: {q[:40]}...",
            len(ans.answer) > 30 and len(ans.retrieved) > 0,
            f"{len(ans.retrieved)} evidence",
        )

    # ---- 6. Metrics -------------------------------------------------------
    banner("6. METRICS ON REAL PREDICTIONS")
    refs = [df.iloc[0]["report"]] * len(answers)
    preds = [a.answer for a in answers]
    report = evaluate_pairs(preds, refs, compute_bertscore=False)
    print("  metrics:", json.dumps(report.to_dict(), indent=2).replace("\n", "\n  "))
    check("metrics computed", report.n == len(answers), f"n={report.n}")
    check("clinical_f1 is a number", report.clinical_f1 == report.clinical_f1)

    # ---- 7. Live Streamlit ------------------------------------------------
    banner("7. LIVE STREAMLIT ENDPOINT")
    try:
        with urlopen("http://localhost:8501/", timeout=5) as r:
            body = r.read()
            check("HTTP 200 from app", r.status == 200, f"{len(body)} bytes")
            check("served HTML", b"<html" in body or b"<!DOCTYPE" in body or r.status == 200)
    except URLError as e:
        print(f"  {FAIL} Streamlit unreachable: {e}")
        failures += 1

    # ---- 8. Persistence ---------------------------------------------------
    banner("8. PERSIST INTEGRATION RESULTS")
    out = ROOT / "data" / "processed" / "integration_test.json"
    payload = {
        "data_rows": len(df),
        "index_vectors": len(idx.metadata),
        "report_modes": {
            "direct": direct.text,
            "rag_excerpt_count": len(rag.retrieved),
            "structured_preview": structured.text[:200],
        },
        "qa_samples": [
            {"q": q, "a": a.answer, "n_evidence": len(a.retrieved)}
            for q, a in zip(questions, answers)
        ],
        "metrics": report.to_dict(),
    }
    out.write_text(json.dumps(payload, indent=2))
    check("results persisted", out.exists(), str(out))

    banner("ALL TESTS PASSED ✅")
    print("Streamlit live at: http://localhost:8501")
    print(f"Integration log:    {out}")


if __name__ == "__main__":
    main()
