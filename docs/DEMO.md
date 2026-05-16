# Demo video script (5–10 min)

This is the shot list for the mandatory demo recording. Keep audio short and
let the screen do the talking.

## 0. Setup (off-camera)

```bash
source .venv/bin/activate
export DEVICE=cuda LOAD_IN_4BIT=1   # or leave unset for MPS/CPU
python scripts/build_qa_dataset.py --limit 2000 --split
python scripts/build_index.py --retriever colpali --corpus sentence \
    --out data/index/colpali_sentence --limit 2000
python scripts/build_index.py --retriever clip --corpus sentence \
    --out data/index/clip_sentence --limit 2000
python scripts/compare_retrievers.py --limit 500 --n-queries 100
python scripts/compare_modes.py --limit 500 --n-test 50
streamlit run app/streamlit_app.py
```

## 1. Intro (~30 s)

* Two-sentence overview of the problem (radiology workload, hallucinations).
* Mention ColPali (mandatory), MedGemma (mandatory), CLIP (baseline).

## 2. Report-generation mode (~2 min)

1. Upload a sample frontal chest X-ray.
2. **Direct (MedGemma only)** — generate, point out that the VLM does
   not know which similar cases the corpus contains.
3. **RAG (ColPali + MedGemma)** — generate again. Expand the
   "Retrieved evidence" panel: each sentence is a real radiology
   excerpt grounding the report.
4. **Structured JSON** — flip the strategy; show the structured
   pathology list with location / severity / evidence.

## 3. Clinical QA mode (~2 min)

1. Same image. Ask three increasingly specific questions:
   * "Is there any acute finding?"
   * "Is pleural effusion present?"
   * "Where is the endotracheal tube tip?"
2. Show the retrieved evidence shifts with the question (query fusion).
3. Ask one out-of-image question (e.g. "Is there bowel obstruction?")
   and show the model refusing because there is no supporting evidence.

## 4. Comparison panel (~1 min)

1. Scroll to the bottom of the Streamlit page.
2. Read the retrieval results table: ColPali R@1, R@5, MRR vs CLIP.
3. Read the report-generation comparison: Direct vs ColPali-RAG vs CLIP-RAG.
4. Comment on the BERTScore and Clinical-term F1 deltas.

## 5. Wrap-up (~30 s)

* Recap the two strongest results.
* Mention the limitations slide from `REPORT.md` §7.
* Link to the GitHub repo.

## Recording tips

* 1080p screen capture, OBS or QuickTime; mic gain low.
* Pre-stage three sample radiographs in `data/raw/images/` so demos
  start instantly.
* Pause the cursor for 1 s on every metric so reviewers can read.
