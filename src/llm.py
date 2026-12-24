import os
import re
from openai import OpenAI
from src.schemas import Citation, RetrievedChunk

AUDIT_SYSTEM_PROMPT = """You are a senior financial audit and due-diligence analyst.
Answer the user's question STRICTLY using the provided context excerpts.

Mandatory Rules:
1. Every factual claim or figure MUST include an inline citation in the exact format [Page X].
2. Do NOT extrapolate, estimate, or use outside knowledge.
3. If the provided context does not contain verified evidence to answer the question, respond ONLY with:
   INSUFFICIENT_EVIDENCE: The provided financial filings do not contain verified data to answer this question.
4. Preserve exact accounting units (e.g., ₹ Crore, US$/t, %) and fiscal years. Treat standard financial abbreviations as equivalent (e.g., FY26 / FY2026 / FY 2025-26, MT / metric tonne / t, COP / cost of production).
5. Pay strict attention to table columns (fiscal year, consolidated vs. standalone) and report the exact figure matching the question.
6. If a question asks for a total and the context provides all exact components, state each component with its [Page X] citation and include their exact arithmetic sum.
"""


def normalize_currency_glyphs(text: str) -> str:
    """Fix Indian financial PDF encoding where Rupee symbol renders as a backtick."""
    return re.sub(r"`\s*(\d[\d,\.]*)", r"₹ \1", text)


class GroundedAuditGenerator:
    """Confidence-gated, citation-enforced LLM synthesizer for financial filings."""

    def __init__(self, min_rerank_score: float = -1.5):
        self.min_rerank_score = min_rerank_score
        self.model = os.getenv("LLM_MODEL", "gpt-4o-mini")
        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        base_url = os.getenv("OPENAI_BASE_URL", "").strip() or None
        self.client = OpenAI(api_key=api_key, base_url=base_url) if api_key else None

    def generate(self, query: str, chunks: list[RetrievedChunk]) -> dict:
        # 1. Empty retrieval check
        if not chunks:
            return {
                "answer": "INSUFFICIENT_EVIDENCE: No matching disclosures found for this tenant.",
                "refused": True,
                "citations": [],
            }

        # 2. Deterministic Cross-Encoder confidence gate (prevents hallucination before LLM call)
        top_score = max(
            float(c.rerank_score if c.rerank_score is not None else c.rrf_score)
            for c in chunks
        )
        if top_score < self.min_rerank_score:
            return {
                "answer": (
                    f"INSUFFICIENT_EVIDENCE: Top retrieval confidence ({top_score:.2f}) "
                    f"fell below audit threshold ({self.min_rerank_score:.2f})."
                ),
                "refused": True,
                "citations": [],
            }

        # 3. Format grounded context blocks & build validated Citation objects
        context_blocks = []
        citations: list[dict] = []
        for chunk in chunks:
            cleaned_text = normalize_currency_glyphs(chunk.content)
            score = round(
                float(chunk.rerank_score if chunk.rerank_score is not None else chunk.rrf_score),
                4,
            )
            context_blocks.append(
                f"Document: {chunk.doc_name} | Page {chunk.page_number} | Score: {score}\n{cleaned_text}"
            )
            
            citation_obj = Citation(
                doc_name=chunk.doc_name,
                page_number=chunk.page_number,
                chunk_type=chunk.chunk_type,
                snippet=cleaned_text[:220] + ("..." if len(cleaned_text) > 220 else ""),
                relevance_score=score,
            )
            citations.append(citation_obj.model_dump())

        joined_context = "\n\n---\n\n".join(context_blocks)

        # 4. Extractive fallback mode if OPENAI_API_KEY is not set yet
        if not self.client:
            top_chunk = chunks[0]
            snippet = normalize_currency_glyphs(top_chunk.content)[:450]
            return {
                "answer": (
                    f"[Extractive Audit Mode — Set OPENAI_API_KEY for full synthesis] "
                    f"Top disclosure [Page {top_chunk.page_number}]: {snippet}..."
                ),
                "refused": False,
                "citations": citations,
            }

        # 5. Zero-temperature grounded LLM call
        completion = self.client.chat.completions.create(
            model=self.model,
            temperature=0.0,
            messages=[
                {"role": "system", "content": AUDIT_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": f"CONTEXT EXCERPTS:\n{joined_context}\n\nAUDIT QUESTION:\n{query}",
                },
            ],
        )
        answer_text = (completion.choices[0].message.content or "").strip()
        refused = answer_text.lstrip("\"' ").startswith("INSUFFICIENT_EVIDENCE")
        return {
            "answer": answer_text,
            "refused": refused,
            "citations": [] if refused else citations,
        }