"""Prompt templates for the RAG-QA mode."""

from __future__ import annotations

QA_SYSTEM = (
    "You are a senior radiologist answering a clinical question about a "
    "chest radiograph. Answer using ONLY the supplied image and the "
    "retrieved supporting context. If the evidence is insufficient, "
    "explicitly say so. Do not reference prior studies or follow-ups."
)

QA_PROMPT = """Use the chest radiograph above together with the retrieved reference excerpts to answer the user's question.

RETRIEVED CONTEXT (each line is from a clinically similar study):
{context}

QUESTION: {question}

Rules:
- Ground your answer in the image first; the context is supporting evidence.
- Be concise (1-3 sentences) and unambiguous.
- If the context conflicts with what the image shows, prefer the image.
- Do not mention prior studies, follow-up actions, or patient identifiers."""

# Re-ranker prompt used when ColPali's late-interaction scoring is enabled.
RERANK_PROMPT = "Find the chest radiograph evidence relevant to: {query}"
