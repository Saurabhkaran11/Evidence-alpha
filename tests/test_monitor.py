import argparse
from datetime import UTC, datetime
from typing import Any

import pytest

import monitor
from evidence_alpha.models import AgentHealth, AgentResult, ResearchBundle


def bundle(ticker: str) -> ResearchBundle:
    now = datetime.now(UTC)
    market = AgentResult(
        agent_name="MarketDataAgent",
        source_name="Test",
        status="healthy",
        started_at=now,
        completed_at=now,
        latency_ms=1,
        data={"percentage_change": 2.5},
    )
    reasoning = AgentResult(
        agent_name="MarketReasoningAgent",
        source_name="Test",
        status="healthy",
        started_at=now,
        completed_at=now,
        latency_ms=1,
        data={"confidence": 0.4},
    )
    health = AgentHealth(
        agent_name="MarketDataAgent",
        status="healthy",
        checked_at=now,
        quality_score=100,
    )
    return ResearchBundle(
        ticker=ticker,
        generated_at=now,
        market=market,
        reasoning=reasoning,
        health=[health],
    )


@pytest.mark.asyncio
async def test_one_shot_execution_uses_sequential_watchlist() -> None:
    calls: list[str] = []
    output: list[str] = []

    async def runner(ticker: str) -> ResearchBundle:
        calls.append(ticker)
        return bundle(ticker)

    await monitor.monitor_loop(
        ["NVDA", "AMD"],
        once=True,
        interval=None,
        research_runner=runner,
        output=output.append,
    )
    assert calls == ["NVDA", "AMD"]
    assert [line.split(":", 1)[0] for line in output] == ["NVDA", "AMD"]


@pytest.mark.asyncio
async def test_continues_after_one_ticker_failure_with_safe_output() -> None:
    calls: list[str] = []
    output: list[str] = []
    secret = "private-api-key"

    async def runner(ticker: str) -> ResearchBundle:
        calls.append(ticker)
        if ticker == "NVDA":
            raise RuntimeError(f"Authorization: Bearer {secret}")
        return bundle(ticker)

    await monitor.run_cycle(["NVDA", "AMD"], runner, output.append)
    assert calls == ["NVDA", "AMD"]
    assert "failed safely" in output[0]
    assert secret not in " ".join(output)
    assert output[1].startswith("AMD: completed")


@pytest.mark.parametrize("value", ["0", "4", "-1"])
def test_interval_values_below_five_are_rejected(value: str) -> None:
    with pytest.raises(argparse.ArgumentTypeError):
        monitor.interval_minutes(value)


def test_safe_summary_handles_missing_values() -> None:
    now = datetime.now(UTC)
    summary = monitor.safe_summary(ResearchBundle(ticker="NVDA", generated_at=now))
    assert "change=unavailable" in summary
    assert "confidence=unavailable" in summary


def test_keyboard_interrupt_cleanup(monkeypatch: pytest.MonkeyPatch) -> None:
    output: list[str] = []

    async def interrupted_loop(*args: Any, **kwargs: Any) -> None:
        del args, kwargs
        raise KeyboardInterrupt

    monkeypatch.setattr(monitor, "monitor_loop", interrupted_loop)
    assert monitor.main(["--once"], output=output.append) == 0
    assert output == ["Monitoring stopped cleanly."]
