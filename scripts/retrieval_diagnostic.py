"""Prove (or disprove) the "same case retrieved for every image" theory.

Loads the CLIP retriever + index, samples N distinct chest X-rays from
the corpus, and reports:

  * the top-K record_ids returned for each query image,
  * whether the same record_id is returned across DIFFERENT input images
    (the symptom in the bug report),
  * a hash of each input image so we can confirm the inputs really differ.

Run:

    python scripts/retrieval_diagnostic.py --n 10 --retriever clip \
        --index data/index/clip_sentence_real
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PIL import Image

from src.models.registry import get_retriever
from src.qa.index import FaissIndex


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n", type=int, default=10)
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--retriever", default="clip", choices=["clip", "stub"])
    p.add_argument("--index", type=Path,
                   default=ROOT / "data" / "index" / "clip_sentence_real")
    p.add_argument("--images-dir", type=Path,
                   default=ROOT / "data" / "raw" / "images")
    args = p.parse_args()

    images = sorted(args.images_dir.glob("hf_*.jpg"))[: args.n]
    if not images:
        raise SystemExit(f"No images under {args.images_dir}")

    print(f"Loading retriever={args.retriever}, index={args.index}…")
    retriever = get_retriever(args.retriever)
    idx = FaissIndex.load(args.index)
    print(f"Index size: {len(idx.metadata)} vectors\n")

    rows = []
    top1_counter: Counter[str] = Counter()
    for p_img in images:
        raw = p_img.read_bytes()
        h = hashlib.sha1(raw).hexdigest()[:12]
        img = Image.open(p_img).convert("RGB")
        emb = retriever.encode_image([img])[0]
        hits = idx.search(emb, k=args.top_k)
        top_ids = [hit.record_id for hit in hits]
        top1_counter[top_ids[0]] += 1
        rows.append((p_img.name, h, top_ids, hits[0].score))

    print(f"{'image':<22} {'sha1[:12]':<14} {'score':<7} {'top-' + str(args.top_k) + ' record_ids'}")
    print("-" * 88)
    for name, h, top, score in rows:
        print(f"{name:<22} {h:<14} {score:.3f}   {top}")

    print()
    distinct_top1 = len({tuple(r[2][:1]) for r in rows})
    distinct_topk = len({tuple(r[2]) for r in rows})
    print(f"Distinct top-1 across {len(rows)} images: {distinct_top1}")
    print(f"Distinct top-{args.top_k} sequences across {len(rows)} images: {distinct_topk}")

    print("\nMost-returned top-1 records (concentration test):")
    for rid, cnt in top1_counter.most_common(5):
        print(f"  {rid}  → top-1 for {cnt}/{len(rows)} images")

    if distinct_top1 == 1:
        print("\n⚠️  ALL inputs returned the same top-1. Retrieval is broken OR "
              "CLIP cannot tell these images apart.")
    elif distinct_top1 < len(rows) // 2:
        print("\n⚠️  Retrieval is highly concentrated — CLIP is not discriminative "
              "enough for this corpus. Switch to ColPali or a medical CLIP "
              "(BiomedCLIP) for stronger differentiation.")
    else:
        print("\n✅ Retrieval differentiates between input images.")


if __name__ == "__main__":
    main()
