"""Build a (Question, Answer, image_path, report) QA dataset from MIMIC-CXR.

There is no shipped QA dataset for this benchmark, so we generate one
following the MIMIC-CXR-VQA paper's structure:

  * 15 clinically relevant categories (CheXpert + Heart)
  * 6 question templates per category
  * Answers grounded in the report — either by template + report quote,
    or by prompting an LLM (MedGemma / OpenAI) with the report.

The default ``local`` strategy is deterministic, fast, and needs no GPU
or API key — useful for CI, demos, and reproducibility. The ``llm``
strategy reproduces the paper more faithfully when a model is available.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Callable, Iterator

import pandas as pd
from tqdm import tqdm

from src.data.dataset import LABEL_PATTERNS, Record, iter_records, load_reports
from src.utils.config import PATHS
from src.utils.logging_utils import get_logger
from src.utils.text import split_sentences, strip_prior_references

log = get_logger(__name__)


# --- Question templates -----------------------------------------------------
# Mirrors Appendix A of MIMIC-CXR-VQA.
QUESTION_TEMPLATES: dict[str, list[str]] = {
    "Atelectasis": [
        "Is Atelectasis observed?",
        "Can Atelectasis be identified?",
        "Are there signs of Atelectasis?",
        "What evidence of Atelectasis is present?",
        "Does the patient have Atelectasis?",
        "Are there indications of Atelectasis?",
    ],
    "Cardiomegaly": [
        "Is Cardiomegaly present?",
        "Can Cardiomegaly be detected?",
        "Are there signs of Cardiomegaly?",
        "What suggests Cardiomegaly in the findings?",
        "Is there evidence of Cardiomegaly?",
        "Does the image show Cardiomegaly?",
    ],
    "Consolidation": [
        "Is Consolidation observed?",
        "Can Consolidation be identified?",
        "Are there signs of Consolidation?",
        "What evidence of Consolidation is visible?",
        "Does the image indicate Consolidation?",
        "Are there indications of Consolidation?",
    ],
    "Edema": [
        "Is Edema observed?",
        "Can Edema be detected?",
        "Are there signs of Edema?",
        "What evidence of Edema is present?",
        "Does the image suggest Edema?",
        "Are there indications of Edema?",
    ],
    "Enlarged Cardiomediastinum": [
        "Is the cardiomediastinum enlarged?",
        "Can an enlarged cardiomediastinum be detected?",
        "Are there signs of an enlarged cardiomediastinum?",
        "What suggests an enlarged cardiomediastinum?",
        "Is the cardiomediastinum abnormal in size?",
        "Are there indications of an enlarged cardiomediastinum?",
    ],
    "Fracture": [
        "Is a fracture visible?",
        "Can a fracture be identified?",
        "Are there signs of a fracture?",
        "What evidence of a fracture is present?",
        "Does the image indicate a fracture?",
        "Are there indications of a fracture?",
    ],
    "Lung Lesion": [
        "Is a lung lesion observed?",
        "Can a lung lesion be detected?",
        "Are there signs of a lung lesion?",
        "What suggests a lung lesion in the findings?",
        "Is there evidence of a lung lesion?",
        "Does the image show a lung lesion?",
    ],
    "Lung Opacity": [
        "Is lung opacity present?",
        "Can lung opacity be identified?",
        "Are there signs of lung opacity?",
        "What evidence of lung opacity is visible?",
        "Does the image indicate lung opacity?",
        "Are there indications of lung opacity?",
    ],
    "No Finding": [
        "Are there any findings?",
        "Is there any finding in the image?",
        "Can any abnormalities be detected?",
        "Are there indications of findings in the image?",
        "Are there any abnormalities present?",
        "Do you see any findings in the image?",
    ],
    "Pleural Effusion": [
        "Is pleural effusion present?",
        "Can pleural effusion be detected?",
        "Are there signs of pleural effusion?",
        "What evidence of pleural effusion is visible?",
        "Does the image suggest pleural effusion?",
        "Are there indications of pleural effusion?",
    ],
    "Pleural Other": [
        "Is there any pleural abnormality?",
        "Can pleural findings be identified?",
        "Are there signs of pleural conditions?",
        "What pleural abnormalities are present?",
        "Are there unusual pleural findings?",
        "Does the image suggest any pleural conditions?",
    ],
    "Pneumonia": [
        "Is pneumonia observed?",
        "Can pneumonia be detected?",
        "Are there signs of pneumonia?",
        "What evidence of pneumonia is present?",
        "Does the image indicate pneumonia?",
        "Are there indications of pneumonia?",
    ],
    "Pneumothorax": [
        "Is pneumothorax present?",
        "Can pneumothorax be detected?",
        "Are there signs of pneumothorax?",
        "What evidence of pneumothorax is visible?",
        "Does the image suggest pneumothorax?",
        "Are there indications of pneumothorax?",
    ],
    "Support Devices": [
        "Which support devices are found?",
        "What types of support devices are present?",
        "Which support devices can be identified?",
        "Are there any support devices observed?",
        "What support devices are detected?",
        "Can any support devices be found?",
    ],
    "Heart": [
        "Is the heart size normal?",
        "Does the heart appear enlarged?",
        "How is the size of the heart?",
        "Is the heart size within the expected range?",
        "Does the radiograph suggest a normal heart size?",
        "Is there any indication of an enlarged heart?",
    ],
}


@dataclass
class QAPair:
    record_id: str
    image_path: str
    category: str
    question: str
    answer: str
    label: int  # 1 positive, 0 negative, -1 uncertain/unmentioned
    report: str

    def to_dict(self) -> dict:
        return asdict(self)


# --- Local answer generator -------------------------------------------------
# Deterministic, evidence-based answers drawn directly from the report.
# Produces phrasing similar to what an LLM would give but without API cost.


def _find_evidence_sentence(report: str, patterns: list[str]) -> str | None:
    """Return the first report sentence mentioning any pattern."""
    import re

    for sent in split_sentences(report):
        lo = sent.lower()
        for p in patterns:
            if re.search(p, lo):
                return strip_prior_references(sent)
    return None


def _local_answer(category: str, question: str, label: int, report: str) -> str:
    pats = LABEL_PATTERNS.get(category, [])
    evidence = _find_evidence_sentence(report, pats)

    if label == 1 and evidence:
        # Affirmative, evidence-based phrasing
        if category == "No Finding":
            return (
                "Yes, the radiograph appears unremarkable. "
                f"The report states: {evidence}"
            )
        if category == "Support Devices":
            return f"Yes, support devices are present. {evidence}"
        if category == "Heart":
            return (
                "The heart size appears within expected limits."
                if "normal" in evidence.lower()
                else f"The heart size is abnormal. {evidence}"
            )
        return (
            f"Yes, {category.lower()} is present on the radiograph. {evidence}"
        )

    if label == 0:
        return (
            f"No, {category.lower()} is not observed on the radiograph; "
            "the report explicitly notes its absence."
        )

    if label == -1:
        # Treat unmentioned as a confident negative — standard CXR-VQA convention.
        return (
            f"No clear evidence of {category.lower()} is observed on the "
            "radiograph."
        )

    return "No definitive answer can be determined from the report."


# --- LLM answer generator (optional) ---------------------------------------


def _llm_answer_factory(model_name: str) -> Callable[[str, str, str, int], str]:
    """Returns a callable mirroring the paper's prompt with an OpenAI-compatible
    chat model. Falls back to local generation on any failure.
    """
    try:
        from openai import OpenAI  # type: ignore
    except ImportError:
        log.warning("openai not installed — falling back to local QA generation")
        return lambda *a, **kw: _local_answer(*a, **kw)

    client = OpenAI()

    system = (
        "You are an assistant that, given a chest radiograph report and a "
        "related question, returns ONLY a JSON object with keys 'question' "
        "and 'answer'. The answer must be strictly grounded in the report, "
        "must not reference prior studies, must use observational terms "
        "(seen, show, observe, identify, demonstrate), and must read as if "
        "describing the radiograph for the first time."
    )

    def _call(category: str, question: str, report: str, label: int) -> str:
        user = (
            f"report findings: {report}\n"
            f"question: {question}\n"
            f'Respond as JSON: {{"question": "...", "answer": "..."}}'
        )
        try:
            resp = client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                temperature=0.2,
                response_format={"type": "json_object"},
            )
            data = json.loads(resp.choices[0].message.content)
            ans = strip_prior_references(str(data.get("answer", "")).strip())
            return ans or _local_answer(category, question, label, report)
        except Exception as exc:  # pragma: no cover - network path
            log.warning("LLM call failed (%s); using local fallback", exc)
            return _local_answer(category, question, label, report)

    def adapter(category: str, question: str, label: int, report: str) -> str:
        return _call(category, question, report, label)

    return adapter


# --- Driver -----------------------------------------------------------------


def _balance_categories(record: Record, rng: random.Random) -> Iterator[tuple[str, int]]:
    """Yield (category, label) pairs to keep positive/negative roughly balanced.

    Positive categories are always included. To avoid drowning them, we sample
    up to N=2 unmentioned categories as 'negative' examples per record.
    """
    positives = [c for c, v in record.labels.items() if v == 1]
    negatives_explicit = [c for c, v in record.labels.items() if v == 0]
    unmentioned = [c for c, v in record.labels.items() if v == -1]
    rng.shuffle(unmentioned)

    for c in positives:
        yield c, 1
    for c in negatives_explicit:
        yield c, 0
    for c in unmentioned[: max(2, len(positives))]:
        yield c, -1


def build_qa_pairs(
    df: pd.DataFrame,
    *,
    strategy: str = "local",
    llm_model: str = "gpt-4o-mini",
    questions_per_category: int = 2,
    seed: int = 13,
    progress: bool = True,
) -> list[QAPair]:
    """Generate QA pairs from a normalised reports DataFrame.

    Args:
        strategy: "local" (deterministic, offline) or "llm" (uses OpenAI).
        questions_per_category: how many of the 6 templates to sample per category.
    """
    rng = random.Random(seed)
    answerer: Callable[[str, str, int, str], str]
    if strategy == "llm":
        answerer = _llm_answer_factory(llm_model)
    else:
        answerer = _local_answer

    pairs: list[QAPair] = []
    iterator = iter_records(df)
    if progress:
        iterator = tqdm(iterator, total=len(df), desc="Building QA pairs")

    for rec in iterator:
        for category, label in _balance_categories(rec, rng):
            templates = QUESTION_TEMPLATES[category]
            chosen = rng.sample(templates, k=min(questions_per_category, len(templates)))
            for q in chosen:
                ans = answerer(category, q, label, rec.report)
                pairs.append(
                    QAPair(
                        record_id=rec.record_id,
                        image_path=rec.image_path,
                        category=category,
                        question=q,
                        answer=ans,
                        label=label,
                        report=rec.report,
                    )
                )
    return pairs


def write_jsonl(pairs: list[QAPair], path: Path | str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for p in pairs:
            f.write(json.dumps(p.to_dict()) + "\n")
    log.info("Wrote %d QA pairs to %s", len(pairs), path)
    return path


def load_jsonl(path: Path | str) -> list[QAPair]:
    path = Path(path)
    out: list[QAPair] = []
    with path.open() as f:
        for line in f:
            row = json.loads(line)
            out.append(QAPair(**row))
    return out


def build_default(
    csv_path: Path | str | None = None,
    *,
    limit: int | None = None,
    strategy: str = "local",
    out_path: Path | str | None = None,
) -> Path:
    """One-shot helper: load reports, build pairs, write JSONL."""
    df = load_reports(csv_path=csv_path, limit=limit)
    pairs = build_qa_pairs(df, strategy=strategy)
    return write_jsonl(pairs, out_path or PATHS.qa_dataset)
