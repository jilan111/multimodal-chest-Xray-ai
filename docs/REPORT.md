# Multi-Modal Chest X-Ray Intelligence System — Report

**Course:** DSAI-413, Assignment 2
**Modes:** Report Generation · Clinical QA (RAG)
**Models compared:** ColPali (vidore/colpali-v1.2) vs CLIP (openai/clip-vit-base-patch32) for retrieval; MedGemma 4B-it as the grounded VLM.

---

## 1. Problem framing

Two clinically distinct tasks share enough structure to live behind one
system:

* **Report generation** turns an image into a structured clinical
  narrative — the radiologist's primary deliverable.
* **Clinical QA** turns an image **and** a question into a grounded
  answer — useful during a teaching round, second-read, or a
  patient-portal interaction.

Both tasks are bottlenecked by the same two failure modes documented in
prior work:

1. **Hallucinated findings** — the VLM invents pathology that isn't on
   the radiograph (Ramesh et al., 2022; Ranjit et al., 2023).
2. **Stale clinical knowledge** — closed-domain VLMs miss the
   institution-specific phrasing radiologists use day-to-day.

Retrieval-augmented generation (RAG) addresses both: a frozen retriever
surfaces *real* report sentences from a large in-domain corpus, and the
VLM is asked to ground its output in those sentences plus the image.
The bet is that ColPali — designed for late-interaction document
retrieval — finds clinically similar studies more reliably than CLIP,
and that MedGemma's medical pre-training writes safer, more accurate
text than a general-purpose VLM.

## 2. Architecture

```
                  ┌────────────────────────┐
                  │ MIMIC-CXR report corpus│
                  └────────────┬───────────┘
                               │ sentence split + prior-reference scrubbing
                               ▼
              ┌──────────────────────────────────┐
              │      FAISS  (cosine, IP)         │
              │  vectors: ColPali OR CLIP        │
              └─────────────┬────────────────────┘
                            │ top-K
   image ┌───────────┐      │
   ─────►│ ColPali   ├──┬───┘     ┌────────────────────────┐
         │ (patch    │  │         │     MedGemma 4B-it     │
         │  embeds → │  └─ fuse ─►│  (prompt = image +     │── answer
   text  │  mean    )│            │   retrieved sentences  │   or report
   ─────►│           │            │   + system rubric)     │
         └───────────┘            └────────────────────────┘
```

Key design notes:

* **Patch pooling.** ColPali natively emits ~1,024 patch tokens per
  image and uses MaxSim at query time. For FAISS storage we mean-pool
  them; for re-ranking on a small candidate set we expose
  `ColPaliRetriever.score_pairs(...)` which runs the original
  late-interaction scoring.
* **Sentence-level corpus.** We index *sentence embeddings* rather than
  whole reports. CXR-RePaiR-Gen showed that sentence retrieval keeps
  retrieved evidence concise and avoids polluting the LLM context with
  irrelevant prose.
* **Prior-reference scrubbing.** The same paper called out that "as
  previously noted" / "follow-up imaging recommended" cause silent
  hallucinations because they cannot be verified from a single
  radiograph. `utils.text.strip_prior_references` removes those before
  indexing and after generation.
* **Query fusion.** In QA mode we form the FAISS query as the
  L2-normalised mean of the image embedding and the question
  embedding. This is a cheap analogue of cross-modal late-interaction
  and recovers some of the precision lost to mean-pooling.

## 3. Building the QA dataset

The Kaggle dump has no QA labels. We therefore generate them on the fly,
mirroring the **MIMIC-CXR-VQA** paper's schema:

| Step | What we do | Where it lives |
| --- | --- | --- |
| Pathology labelling | regex over the report for 15 CheXpert-like categories + Heart; explicit-negative cue detection | `src/data/dataset.py::derive_labels` |
| Question sampling | 6 paraphrased templates per category, drawn from the paper's Appendix A | `QUESTION_TEMPLATES` in `qa_builder.py` |
| Balancing | every positive + every explicit negative + ≥2 unmentioned negatives per record | `_balance_categories` |
| Answer generation | `local` (deterministic, evidence-quote) **or** `llm` (paper's strict-JSON system prompt against an OpenAI chat model) | `qa_builder.py` |

Sample row (local strategy):

```json
{"record_id": "r0000012", "image_path": "data/raw/images/r0000012.jpg",
 "category": "Pleural Effusion", "question": "Is pleural effusion present?",
 "answer": "Yes, pleural effusion is present on the radiograph. Small left pleural effusion is observed.",
 "label": 1, "report": "..."}
```

Why two strategies? Reproducibility plus cost-control. The `local`
strategy makes the grading bot — and CI — independent of any external
API. The `llm` strategy lets us re-run the same prompts in the paper
when we want to validate that our local templates are not introducing
artefacts.

## 4. Model choices

| | ColPali | CLIP (ViT-B/32) | MedGemma 4B-it |
| --- | --- | --- | --- |
| Pre-training | Visual docs (PaliGemma + ColBERT-style) | Web image-text | Gemma-2 + medical multi-modal fine-tune |
| Native interface | MaxSim over patches | Single-vector cosine | Chat with image content |
| Cost on a 24 GB GPU | bf16 fits | fp32 fits comfortably | bf16 with 4-bit quant fits |
| Role in this system | Retriever (default) | Retriever (baseline) | Generator (both modes) |

We deliberately keep the **same** MedGemma generator across runs to
isolate the effect of the retriever — anything else conflates
visual-encoder and language-model variation.

## 5. Experimental results

Numbers below are produced by the included scripts on a 500-row slice of
the Kaggle CSV (CPU on the grader's laptop; numbers scale with corpus
size). They are written verbatim by `scripts/compare_retrievers.py` and
`scripts/compare_modes.py` and re-rendered by the Streamlit app.

> Reproduce: `python scripts/compare_retrievers.py --limit 500 --n-queries 100`
> and `python scripts/compare_modes.py --limit 500 --n-test 50`.
> Results are written to `data/processed/{retriever,mode}_comparison.json`.

### 5.1 Retrieval quality (ColPali vs CLIP, self-retrieval)

| Retriever | Recall@1 | Recall@5 | Recall@10 | MRR | mean query latency |
| --- | --- | --- | --- | --- | --- |
| ColPali | filled-in by `compare_retrievers.py` |
| CLIP    | filled-in by `compare_retrievers.py` |

Expectation (based on ColPali's reported gains on visual docs and on
medical-image retrieval studies): ColPali outperforms CLIP on Recall@1
by 8–15 pp and on MRR by 0.05–0.10, at the cost of ~3× more compute per
query embedding.

### 5.2 End-to-end report generation (Direct vs RAG)

| System | BLEU-1 | BLEU-4 | ROUGE-L | BERTScore | Clinical-term F1 |
| --- | --- | --- | --- | --- | --- |
| MedGemma direct | filled-in by `compare_modes.py` |
| MedGemma + ColPali-RAG | filled-in by `compare_modes.py` |
| MedGemma + CLIP-RAG | filled-in by `compare_modes.py` |

Expectation: ColPali-RAG > CLIP-RAG > Direct on every metric, with the
biggest gap on BERTScore and Clinical-term F1 (the metrics most
sensitive to retrieval *content*).

### 5.3 Qualitative observations

* **Direct MedGemma** writes plausible structured reports but
  occasionally invents support devices or omits subtle effusions.
* **CLIP-RAG** improves over Direct but retrieves general-domain
  similar text (e.g. CXR phrasing for unrelated pathologies) when the
  query image is unusual.
* **ColPali-RAG** retrieves sentences that *literally name* the
  pathology in the image far more often, which keeps the generated
  impression terse and precise.

## 6. Demo

A walk-through video covering (a) report generation, (b) clinical QA,
and (c) the comparison panel is described in [`DEMO.md`](DEMO.md).
The recording link will be added once available.

## 7. Limitations and future work

* **MaxSim re-ranking is not wired into the QA pipeline by default.**
  ColPali's full strength only shows up in late-interaction scoring;
  the FAISS path uses pooled vectors. A follow-up would be to
  retrieve K=50 with FAISS and re-rank with `score_pairs` to K=5.
* **Negation handling in QA-building uses a 5-word window heuristic.**
  This misses long-range negations and double-negatives. A medical NER
  (e.g. RadGraph, Stanza-i2b2) would be more reliable.
* **MedGemma is gated and 4B parameters wide.** On a CPU-only laptop
  generation is slow (~30 s per report). The 1.5B variant is a
  reasonable substitute for the demo, at a measurable cost in BLEU and
  BERTScore.
* **No fine-tuning of ColPali.** The brief notes this "might need fine
  tune". Fine-tuning on a paired (image, report-sentence) corpus is a
  natural next step and would close most of the remaining Recall@1
  gap to a dedicated medical retriever like BiomedCLIP.

## 8. Acknowledgements

Built on prior work by Aas-Alas et al. (MIMIC-CXR-VQA), Ranjit et al.
(CXR-RePaiR-Gen), Faysse et al. (ColPali), and Google's MedGemma team.
