"""Prompt templates for the report-generation mode."""

from __future__ import annotations

REPORT_SYSTEM = (
    "You are a senior radiologist drafting a structured report from a chest "
    "radiograph. Respond in concise, evidence-based language. Never refer "
    "to prior studies, follow-up actions, or specific patient identifiers."
)

REPORT_PROMPT_DIRECT = """Generate a chest X-ray report with the following sections:

FINDINGS:
- Lungs / pleura
- Heart and mediastinum
- Bones and soft tissues
- Support devices (if any)

IMPRESSION:
A 1-3 sentence clinical impression summarising the most important findings.

Use only what is visible in the supplied radiograph. Be concise and objective."""

REPORT_PROMPT_RAG = """Generate a chest X-ray report grounded in BOTH the supplied radiograph AND the retrieved reference excerpts below from clinically similar studies. Use the references only as supporting evidence; do not invent findings absent from the image.

RETRIEVED CONTEXT (each line is from a related study):
{context}

Produce the report with these sections:

FINDINGS:
- Lungs / pleura
- Heart and mediastinum
- Bones and soft tissues
- Support devices (if any)

IMPRESSION:
A 1-3 sentence clinical impression summarising the most important findings.

Rules:
- Do not reference prior studies, comparisons, or follow-up recommendations.
- Cite a finding only if it is consistent with the image."""

STRUCTURED_JSON_PROMPT = """Generate a structured JSON report for this chest radiograph.

Retrieved context from similar studies (use only as supporting evidence):
{context}

Return ONLY valid JSON of the form:
{{
  "impression": "1-3 sentence summary",
  "findings": [
    {{"pathology": "string from [Atelectasis, Cardiomegaly, Consolidation, Edema, Enlarged Cardiomediastinum, Fracture, Lung Lesion, Lung Opacity, Pleural Effusion, Pleural Other, Pneumonia, Pneumothorax, Support Devices, No Finding]",
     "present": true,
     "location": "anatomical location or empty",
     "severity": "mild | moderate | severe | empty",
     "evidence": "short phrase grounded in the radiograph"}}
  ]
}}"""
