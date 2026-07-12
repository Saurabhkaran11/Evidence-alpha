import argparse
import asyncio
from collections.abc import Awaitable, Callable, Sequence
from typing import Any

from evidence_alpha.config import get_settings
from evidence_alpha.dashboard_helpers import redact_safe_text
from evidence_alpha.models import ResearchBundle
from evidence_alpha.orchestrator import run_research

ResearchRunner = Callable[[str], Awaitable[ResearchBundle]]
OutputWriter = Callable[[str], None]
SleepFunction = Callable[[float], Awaitable[None]]


def interval_minutes(value: str) -> int:
    try:
        minutes = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("interval must be an integer") from exc
    if minutes < 5:
        raise argparse.ArgumentTypeError("interval must be at least five minutes")
    return minutes


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run EvidenceAlpha research locally for the default watchlist."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--once", action="store_true", help="Run one cycle and exit.")
    mode.add_argument(
        "--interval-minutes",
        type=interval_minutes,
        help="Repeat research every N minutes (minimum 5).",
    )
    return parser


async def run_cycle(
    tickers: Sequence[str],
    research_runner: ResearchRunner = run_research,
    output: OutputWriter = print,
) -> None:
    """Run one sequential watchlist cycle, isolating ticker failures."""

    for ticker in tickers:
        try:
            bundle = await research_runner(ticker)
        except Exception:
            output(f"{ticker}: research failed safely; continuing.")
            continue
        output(safe_summary(bundle))


async def monitor_loop(
    tickers: Sequence[str],
    *,
    once: bool,
    interval: int | None,
    research_runner: ResearchRunner = run_research,
    output: OutputWriter = print,
    sleep: SleepFunction = asyncio.sleep,
) -> None:
    while True:
        await run_cycle(tickers, research_runner, output)
        if once:
            return
        if interval is None or interval < 5:
            raise ValueError("interval must be at least five minutes")
        output(f"Next cycle in {interval} minutes.")
        await sleep(interval * 60)


def safe_summary(bundle: ResearchBundle) -> str:
    market_data = bundle.market.data if bundle.market else {}
    reasoning_data = bundle.reasoning.data if bundle.reasoning else {}
    change = _format_number(market_data.get("percentage_change"), "{:+.2f}%")
    confidence = _format_number(reasoning_data.get("confidence"), "{:.0%}")
    statuses = [item.status for item in bundle.health]
    overall = (
        "healthy"
        if statuses and all(item == "healthy" for item in statuses)
        else "attention"
    )
    summary = (
        f"{bundle.ticker}: completed; status={overall}; change={change}; "
        f"confidence={confidence}; generated={bundle.generated_at.isoformat()}"
    )
    return redact_safe_text(summary)


def _format_number(value: Any, template: str) -> str:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return "unavailable"
    return template.format(float(value))


def main(
    argv: Sequence[str] | None = None,
    *,
    research_runner: ResearchRunner = run_research,
    output: OutputWriter = print,
    sleep: SleepFunction = asyncio.sleep,
) -> int:
    args = build_parser().parse_args(argv)
    settings = get_settings()
    try:
        asyncio.run(
            monitor_loop(
                settings.default_watchlist,
                once=args.once,
                interval=args.interval_minutes,
                research_runner=research_runner,
                output=output,
                sleep=sleep,
            )
        )
    except KeyboardInterrupt:
        output("Monitoring stopped cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
