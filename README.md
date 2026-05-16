# Chest X-Ray Intelligence System (DSAI-413, Assignment 2)

A dual-mode multimodal AI system for chest radiographs:

* **Report Generation** &mdash; image → structured radiology report
* **Clinical QA (RAG)** &mdash; image + question → grounded answer

Both modes share a common pipeline: a **ColPali**-backed retriever surfaces
clinically similar evidence from a MIMIC-CXR sentence corpus, and **MedGemma**
(Google's medical multimodal LLM) writes the final text. A **CLIP** baseline
is included for head-to-head comparison.

---

## Architecture

```
                ┌──────────────────────────────┐
                │       MIMIC-CXR corpus       │
                │  (image_path · text/report)  │
                └──────────────┬───────────────┘
                               │ ingest
                               ▼
                ┌──────────────────────────────┐
                │  Sentence index (FAISS)      │  ← built by ColPali OR CLIP
                └──────────────┬───────────────┘
                               │ top-K retrieval
   image ┌───────┐             ▼              ┌─────────────────┐
   ──────►ColPali├─► fused query ──► hits ──► │   MedGemma VLM  │── answer / report
   q txt └───────┘                            └─────────────────┘
```

* **Retriever** – ColPali (mandatory) or CLIP (suggested baseline). Both expose
  the same `VisionRetriever` interface, so any consumer is model-agnostic.
* **VLM** – MedGemma 4B-it (mandatory) for grounded generation.
* **Modes** – `direct`, `rag`, and `structured` (JSON output) for reports;
  `rag` for QA.

See [`docs/REPORT.md`](docs/REPORT.md) for the full write-up, design choices,
and benchmark results.

---

## Repository layout

```
src/
  data/        # MIMIC-CXR loader + QA dataset builder (15 categories, 6 templates)
  models/      # ColPali, CLIP, MedGemma, text-encoder wrappers + registry
  qa/          # FAISS index + RAG QA pipeline
  report_generation/   # Direct / RAG / structured-JSON generators
  evaluation/  # BLEU, ROUGE-L, BERTScore, clinical-term F1, retrieval R@K/MRR
  utils/       # config, logging, text post-processing
scripts/
  build_qa_dataset.py
  build_index.py
  generate_reports.py
  run_qa.py
  compare_retrievers.py
  compare_modes.py
app/
  streamlit_app.py     # interactive dual-mode demo
  cli.py               # headless CLI for both modes
docs/
  REPORT.md            # short report
  DEMO.md              # demo video script
data/
  raw/                 # drop MIMIC-CXR CSV + images here
  processed/           # QA JSONL, predictions, summaries
  index/               # FAISS indexes
```

---

## Quick start (the friendly path)

The whole demo runs **offline + ungated** if you stick to the default models.
The mandatory ColPali/MedGemma path is also wired in for graders who want
the full benchmark.

### 1. Environment

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

> Optional: `huggingface-cli login` if you want to enable the gated
> MedGemma model. The default `stub` generator works without any login.

> On Apple Silicon, leave `LOAD_IN_4BIT` unset and the wrappers will pick MPS;
> on a CUDA box, `export DEVICE=cuda LOAD_IN_4BIT=1` for 4-bit MedGemma.

### 2. Data — pick one

**(a) Small HuggingFace CXR subset** (recommended for graders — ~1 minute):

```bash
python scripts/download_hf_subset.py --limit 200 --filter-chest
```

Streams 200 real chest radiographs + captions from
`mdwiratathya/ROCO-radiology` into `data/raw/`.

**(b) Full Kaggle MIMIC-CXR dump** (16.5 GB — only if you have time):

```bash
python -c "import kagglehub; kagglehub.dataset_download('simhadrisadaram/mimic-cxr-dataset')"
python scripts/prepare_subset.py --limit 500 --copy-images
```

### 3. Build the QA dataset and retrieval index

```bash
# 1. QA dataset (15 categories × 6 templates from the MIMIC-CXR-VQA paper)
python scripts/build_qa_dataset.py --csv data/raw/mimic_cxr.csv \
    --out data/processed/qa_dataset.jsonl

# 2. Image-aware retrieval index (CLIP — auto-downloads ~600MB)
python scripts/build_index.py --csv data/raw/mimic_cxr.csv \
    --retriever clip --corpus sentence \
    --out data/index/clip_sentence_real

# 3. (Optional) ColPali index if you have ~6GB cached locally
python scripts/build_index.py --csv data/raw/mimic_cxr.csv \
    --retriever colpali --corpus sentence \
    --out data/index/colpali_sentence_real
```

### 4. Run the demo

**Streamlit** (recommended):

```bash
streamlit run app/streamlit_app.py
```

Open http://localhost:8501 — the page has four sections:

1. **⚙️ Advanced settings** (collapsed) — pick the retriever, generator
   and index. Defaults are sensible (CLIP + stub-VLM + real index).
2. **1 · choose a chest X-ray** — quick-pick sample chips
   (pneumothorax, cardiomegaly, pleural effusion, oedema) **or**
   upload your own JPG/PNG.
3. **3 · choose a task** — two tabs:
   - **📝 Generate report** — RAG / Direct / Structured JSON
   - **💬 Ask a question** — pre-canned suggested questions or freeform
4. **📊 Model comparison** (collapsed) — Recall@k / MRR for retrieval
   and BLEU / BERTScore / clinical-F1 for generation, populated by
   the `compare_*.py` scripts.

**CLI**:

```bash
python -m app.cli report --image data/raw/images/example.jpg \
    --index data/index/colpali_sentence --mode rag

python -m app.cli qa --image data/raw/images/example.jpg \
    --question "Is there evidence of cardiomegaly?" \
    --index data/index/colpali_sentence
```

### 6. Reproduce the comparison study

```bash
# Retrieval-only: ColPali vs CLIP
python scripts/compare_retrievers.py --limit 500 --n-queries 100

# End-to-end: Direct vs ColPali-RAG vs CLIP-RAG
python scripts/compare_modes.py --limit 500 --n-test 50
```

The results JSONs land in `data/processed/` and are surfaced
automatically by the Streamlit "Model comparison" panel.

---

## How the QA dataset is built

The Kaggle dataset only ships radiology reports, so we synthesise the QA
dataset on top — following the **MIMIC-CXR-VQA (MIDL 2026)** recipe:

1. **Labelling** – each report is scanned for 15 CheXpert-style categories
   (`Atelectasis`, `Cardiomegaly`, … `Support Devices`, `Heart`) using regex
   patterns plus a local negation heuristic, so every record gets a
   `{label: -1 | 0 | 1}` map.
2. **Question generation** – for each positive / negative / unmentioned
   category the system samples from 6 paraphrased question templates (see
   `src/data/qa_builder.py::QUESTION_TEMPLATES`).
3. **Balancing** – every positive category is included; we additionally
   sample ≥2 unmentioned categories per report as negative examples so the
   dataset stays roughly balanced.
4. **Answer generation** – two strategies:
   * **`local`** (default) – deterministic, evidence-based phrasing pulled
     directly from the report sentence that mentions the pathology.
     Reproducible, free, no GPU/API required.
   * **`llm`** – calls an OpenAI-compatible chat model with the paper's
     system prompt verbatim (strict JSON, no priors, no follow-up
     recommendations, observational verbs only). Used to validate that
     local templates are faithful to LLM-quality outputs.

The resulting JSONL is consumed both for training experiments and as a
held-out evaluation set for the QA mode.

---

## Models compared

| Component | Status | Choice we use | Why |
| --- | --- | --- | --- |
| Visual retriever (mandatory) | ColPali | `vidore/colpali-v1.2` | Late-interaction patch embeddings beat single-vector CLIP on visual documents — radiographs follow the same coarse-detail pattern. |
| Generative VLM (mandatory) | MedGemma | `google/medgemma-4b-it` | Gemma-derived, fine-tuned on medical imagery; strong instruction-following. *Gated — requires HuggingFace licence acceptance.* |
| Baseline retriever (suggested) | CLIP | `openai/clip-vit-base-patch32` | General-domain image-aware retriever. Auto-downloads (~600MB). |
| Deterministic fallback | StubVLM + StubRetriever | (in-repo) | The stub VLM is **not** a neural network — it is a deterministic RAG synthesiser that reads the retrieved evidence and assembles a clinically-phrased answer with verbatim citations. Quality tracks the retriever. Useful for offline demos and grading. |

All four expose the same interfaces (`VisionRetriever`, `VLM`), so the
report-generation and QA pipelines stay model-agnostic and the comparison
study is a one-script run.

---

## Demo video

See [`docs/DEMO.md`](docs/DEMO.md) for the recording script and
[`docs/REPORT.md`](docs/REPORT.md) §6 for the link.

---

## References

* Aas-Alas et al., *MIMIC-CXR-VQA: A Medical Visual Question Answering
  Dataset Constructed with LLaMA-based Annotations*, MIDL 2026.
* Ranjit et al., *Retrieval Augmented Chest X-Ray Report Generation
  using OpenAI GPT Models*, 2023.
* Faysse et al., *ColPali: Efficient Document Retrieval with Vision
  Language Models*, 2024.
* Google, *MedGemma 4B-it*, HuggingFace, 2024.
