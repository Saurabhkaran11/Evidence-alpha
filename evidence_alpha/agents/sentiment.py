import re
from asyncio import to_thread
from datetime import datetime
from typing import Any, Literal

from evidence_alpha.agents.base import BaseAgent
from evidence_alpha.models import AgentResult, EvidenceItem

Sentiment = Literal["positive", "negative", "neutral"]

POSITIVE_TERMS = {
    "approval": 1.0,
    "beat": 1.0,
    "growth": 0.8,
    "improved": 0.8,
    "increase": 0.7,
    "launch": 0.6,
    "profit": 0.9,
    "record": 0.7,
    "raised": 0.7,
    "strong": 0.8,
    "surge": 1.0,
}
NEGATIVE_TERMS = {
    "breach": 1.0,
    "cut": 0.6,
    "decline": 0.8,
    "delay": 0.6,
    "fell": 0.8,
    "investigation": 0.9,
    "lawsuit": 1.0,
    "loss": 0.9,
    "miss": 0.9,
    "recall": 1.0,
    "shortage": 0.8,
    "weak": 0.8,
}
NEGATIONS = {"no", "not", "never", "without"}
DIMENSION_TERMS = {
    "revenue": {"revenue", "sales", "earnings"},
    "margin": {"margin", "cost", "profitability"},
    "regulation": {"regulation", "regulator", "approval", "compliance"},
    "product": {"product", "launch", "device", "chip", "software"},
    "leadership": {"ceo", "cfo", "executive", "leadership", "resigned"},
    "legal": {"lawsuit", "legal", "court", "investigation", "settlement"},
    "supply_chain": {"supply", "shortage", "inventory", "shipment", "supplier"},
    "demand": {"demand", "orders", "bookings", "customers"},
    "financing": {"debt", "financing", "offering", "capital", "dividend"},
}
TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
ELIGIBLE_SOURCE_MARKERS = ("news", "filing", "sec")


class SentimentAgent(BaseAgent):
    agent_name = "SentimentAgent"
    source_name = "Deterministic Lexical Sentiment"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._pipeline: Any = None

    async def _run(
        self,
        ticker: str,
        context: dict[str, Any],
        started_at: datetime,
        started_ns: int,
    ) -> AgentResult:
        del ticker
        evidence = self._context_evidence(context)
        warnings: list[str] = []
        status = "healthy"
        backend = self.settings.sentiment_backend
        used_backend = backend

        if backend == "huggingface" and evidence:
            try:
                sentiments = await to_thread(self._huggingface_records, evidence)
                self.source_name = "Hugging Face Financial Sentiment"
            except Exception:
                sentiments = [self._lexical_record(item) for item in evidence]
                self.source_name = "Deterministic Lexical Sentiment"
                status = "degraded"
                used_backend = "lexical"
                warnings.append(
                    "Optional Hugging Face sentiment was unavailable; "
                    "deterministic lexical fallback was used."
                )
        else:
            sentiments = [self._lexical_record(item) for item in evidence]
            self.source_name = "Deterministic Lexical Sentiment"

        return AgentResult(
            agent_name=self.agent_name,
            source_name=self.source_name,
            status=status,
            started_at=started_at,
            completed_at=self.utc_now(),
            latency_ms=self.latency_ms(started_ns),
            data={"backend": used_backend, "sentiments": sentiments},
            warnings=warnings,
        )

    @staticmethod
    def _context_evidence(context: dict[str, Any]) -> list[EvidenceItem]:
        raw_evidence = context.get("evidence", [])
        if not isinstance(raw_evidence, list):
            return []
        return [
            item
            for item in raw_evidence
            if isinstance(item, EvidenceItem)
            and any(
                marker in item.source_type.lower() for marker in ELIGIBLE_SOURCE_MARKERS
            )
        ]

    @classmethod
    def _lexical_record(cls, evidence: EvidenceItem) -> dict[str, Any]:
        text = " ".join(part for part in (evidence.title, evidence.summary) if part)
        tokens = TOKEN_PATTERN.findall(text.lower())
        positive, negative, matched = cls._term_scores(tokens)
        raw_score = positive - negative
        score = max(-1.0, min(1.0, raw_score / max(1.0, positive + negative)))
        sentiment = cls._sentiment_label(score)
        if not matched:
            confidence = 0.15
            reason = "No clear terms from the transparent financial dictionary."
        elif sentiment == "neutral":
            confidence = 0.25
            reason = (
                "Positive and negative dictionary terms were balanced or ambiguous."
            )
        else:
            confidence = min(0.95, 0.45 + 0.1 * len(matched) + 0.2 * abs(score))
            reason = f"Matched financial terms: {', '.join(sorted(matched))}."
        return {
            "evidence_id": evidence.evidence_id,
            "sentiment": sentiment,
            "score": round(score, 4),
            "confidence": round(confidence, 4),
            "affected_dimension": cls._dimension(tokens),
            "reason": reason,
        }

    @staticmethod
    def _term_scores(tokens: list[str]) -> tuple[float, float, set[str]]:
        positive = 0.0
        negative = 0.0
        matched: set[str] = set()
        for index, token in enumerate(tokens):
            if any(word in NEGATIONS for word in tokens[max(0, index - 2) : index]):
                continue
            if token in POSITIVE_TERMS:
                positive += POSITIVE_TERMS[token]
                matched.add(token)
            if token in NEGATIVE_TERMS:
                negative += NEGATIVE_TERMS[token]
                matched.add(token)
        return positive, negative, matched

    @staticmethod
    def _sentiment_label(score: float) -> Sentiment:
        if score >= 0.15:
            return "positive"
        if score <= -0.15:
            return "negative"
        return "neutral"

    @staticmethod
    def _dimension(tokens: list[str]) -> str:
        token_set = set(tokens)
        scores = {
            dimension: len(token_set & terms)
            for dimension, terms in DIMENSION_TERMS.items()
        }
        best = max(scores, key=scores.get)
        return best if scores[best] else "general"

    def _huggingface_records(
        self, evidence: list[EvidenceItem]
    ) -> list[dict[str, Any]]:
        if self._pipeline is None:
            from transformers import pipeline

            token = (
                self.settings.huggingface_token.get_secret_value()
                if self.settings.huggingface_token
                else None
            )
            self._pipeline = pipeline(
                "sentiment-analysis",
                model=self.settings.huggingface_model_id,
                tokenizer=self.settings.huggingface_model_id,
                token=token,
            )
        texts = [f"{item.title} {item.summary}".strip()[:2000] for item in evidence]
        outputs = self._pipeline(
            texts,
            truncation=True,
            max_length=256,
            batch_size=8,
        )
        if not isinstance(outputs, list) or len(outputs) != len(evidence):
            raise ValueError("Unexpected Hugging Face sentiment output")
        return [
            self._huggingface_record(item, output)
            for item, output in zip(evidence, outputs, strict=True)
        ]

    @classmethod
    def _huggingface_record(cls, evidence: EvidenceItem, output: Any) -> dict[str, Any]:
        if not isinstance(output, dict):
            raise ValueError("Unexpected Hugging Face sentiment item")
        label = str(output.get("label", "")).lower()
        if label not in {"positive", "negative", "neutral"}:
            raise ValueError("Unexpected Hugging Face sentiment label")
        confidence = float(output.get("score", 0.0))
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("Unexpected Hugging Face confidence")
        signed_score = confidence if label == "positive" else -confidence
        if label == "neutral":
            signed_score = 0.0
        tokens = TOKEN_PATTERN.findall(f"{evidence.title} {evidence.summary}".lower())
        return {
            "evidence_id": evidence.evidence_id,
            "sentiment": label,
            "score": round(signed_score, 4),
            "confidence": round(confidence, 4),
            "affected_dimension": cls._dimension(tokens),
            "reason": f"Optional Hugging Face classifier returned {label}.",
        }
