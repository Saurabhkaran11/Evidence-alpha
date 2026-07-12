"""Source-agent implementations for EvidenceAlpha."""

from evidence_alpha.agents.base import BaseAgent
from evidence_alpha.agents.financial_news import FinancialNewsAgent
from evidence_alpha.agents.market_data import MarketDataAgent
from evidence_alpha.agents.sec_filings import SecFilingAgent

__all__ = [
    "BaseAgent",
    "FinancialNewsAgent",
    "MarketDataAgent",
    "SecFilingAgent",
]
