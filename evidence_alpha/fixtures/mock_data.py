from datetime import UTC, datetime
from typing import Any

OBSERVED_AT = datetime(2025, 1, 15, 21, 0, tzinfo=UTC)

MOCK_MARKET_DATA: dict[str, dict[str, Any]] = {
    "NVDA": {
        "current_price": 138.40,
        "previous_close": 134.80,
        "volume": 210_000_000,
        "average_volume": 180_000_000,
        "observed_at": OBSERVED_AT,
    },
    "AMD": {
        "current_price": 119.25,
        "previous_close": 121.00,
        "volume": 52_000_000,
        "average_volume": 48_000_000,
        "observed_at": OBSERVED_AT,
    },
    "MSFT": {
        "current_price": 425.60,
        "previous_close": 421.20,
        "volume": 25_000_000,
        "average_volume": 22_000_000,
        "observed_at": OBSERVED_AT,
    },
    "AMZN": {
        "current_price": 218.75,
        "previous_close": 215.50,
        "volume": 41_000_000,
        "average_volume": 39_000_000,
        "observed_at": OBSERVED_AT,
    },
    "AAPL": {
        "current_price": 232.10,
        "previous_close": 234.00,
        "volume": 58_000_000,
        "average_volume": 51_000_000,
        "observed_at": OBSERVED_AT,
    },
}


def _article(
    article_id: str,
    ticker: str,
    title: str,
    hour: int,
    relevance_score: float,
) -> dict[str, Any]:
    return {
        "article_id": article_id,
        "title": title,
        "source": "Mock Finance Wire",
        "url": f"https://news.mock.example.com/{article_id}",
        "published_at": datetime(2025, 1, 15, hour, 0, tzinfo=UTC),
        "summary": f"Deterministic mock news fixture concerning {ticker}.",
        "relevance_score": relevance_score,
    }


MOCK_NEWS: dict[str, list[dict[str, Any]]] = {
    "NVDA": [
        _article("mock-news-nvda-1", "NVDA", "Chip demand outlook expands", 18, 0.95),
        _article("mock-news-nvda-2", "NVDA", "New accelerator sample ships", 16, 0.90),
        _article(
            "mock-news-nvda-3", "NVDA", "Data center orders remain firm", 14, 0.85
        ),
        _article(
            "mock-news-nvda-duplicate",
            "NVDA",
            "  CHIP demand outlook expands! ",
            13,
            0.80,
        ),
    ],
    "AMD": [
        _article("mock-news-amd-1", "AMD", "Processor roadmap mock update", 17, 0.9)
    ],
    "MSFT": [_article("mock-news-msft-1", "MSFT", "Cloud demand mock update", 17, 0.9)],
    "AMZN": [
        _article("mock-news-amzn-1", "AMZN", "Retail volume mock update", 17, 0.9)
    ],
    "AAPL": [
        _article("mock-news-aapl-1", "AAPL", "Device demand mock update", 17, 0.9)
    ],
}

MOCK_SEC_FILINGS: dict[str, list[dict[str, Any]]] = {
    "NVDA": [
        {
            "filing_id": "mock-sec-nvda-8k",
            "form": "8-K",
            "filed_at": datetime(2024, 11, 20, 12, 0, tzinfo=UTC),
            "url": "https://sec.mock.example.com/nvda/8-k-sample",
            "summary": "Historical deterministic 8-K mock fixture; not a live filing.",
        },
        {
            "filing_id": "mock-sec-nvda-10q",
            "form": "10-Q",
            "filed_at": datetime(2024, 11, 15, 12, 0, tzinfo=UTC),
            "url": "https://sec.mock.example.com/nvda/10-q-sample",
            "summary": "Historical deterministic 10-Q mock fixture; not a live filing.",
        },
    ]
}
