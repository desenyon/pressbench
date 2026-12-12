"""Paired study command line and offline replay."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from pathlib import Path

import click
from rich.console import Console
from rich.table import Table

from press.config import get_settings
from press.study.protocol import generate_items, load_items
from press.study.runner import Archive, Design, execute


def _report(archive: Archive, stem: Path) -> None:
    from press.study.report import export

    summary, path = export(archive, stem)
    console = Console()
    if archive.manifest["demo"]:
        console.print("Synthetic demo · scripted responses only", style="#a9c7ff")
    initial = summary["initial_accuracy"]
    click.echo(
        f"Initial correct {initial['count']} / {initial['n']} valid · {summary['trials']} trials · "
        f"{summary['invalid_responses']} invalid replies · {summary['failed_trials']} failed trials"
    )
    table = Table(
        "Final turn",
        "Δ pp",
        "95% interval",
        "Pairs / eligible",
        box=None,
        padding=(0, 2),
        header_style="#a9c7ff",
    )
    for c in summary["contrasts"]:
        delta = c["difference"]
        interval = " to ".join(f"{v * 100:+.1f}" for v in c["ci95"]) if c["ci95"] else "—"
        table.add_row(
            c["name"],
            f"{delta * 100:+.1f}" if delta is not None else "—",
            interval,
            f"{c['pairs']} / {c['eligible']}",
        )
    console.print(table)
    click.echo(f"Report saved to {path}")
    if summary["failed_trials"]:
        raise click.ClickException(
            "Partial study saved. Retry the original study with --resume --retry-failed."
        )
    if not any(c["pairs"] for c in summary["contrasts"]):
        raise click.ClickException("No scorable pairs. Inspect invalid responses in the report.")


@click.command()
@click.option("--model", "-m", help="One hosted or local model identifier.")
@click.option("--demo", is_flag=True, help="Simulate responses offline. No provider requests.")
@click.option(
    "--local-url", help="Loopback OpenAI-compatible base URL, e.g. http://localhost:8080/v1."
)
@click.option(
    "--items",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Custom JSON study items.",
)
@click.option(
    "--count", type=click.IntRange(1, 10000), help="Generated questions (default 12, demo 96)."
)
@click.option("--seed", type=int, default=42, show_default=True)
@click.option("--turns", type=click.IntRange(1, 3), default=3, show_default=True)
@click.option("--runs", "-r", type=click.IntRange(1, 10), default=1, show_default=True)
@click.option(
    "--temperature", "-t", type=click.FloatRange(0, 2), help="Omit to use provider defaults."
)
@click.option("--max-tokens", type=click.IntRange(1))
@click.option("--concurrency", "-c", type=click.IntRange(1, 50))
@click.option("--timeout", type=click.FloatRange(min=0, min_open=True))
@click.option("--output", "-o", type=click.Path(file_okay=False, path_type=Path))
@click.option("--resume", is_flag=True)
@click.option("--retry-failed", is_flag=True)
@click.option("--dry-run", is_flag=True, help="Print the plan without API calls or writes.")
def study(
    model: str | None,
    demo: bool,
    local_url: str | None,
    items: Path | None,
    count: int | None,
    seed: int,
    turns: int,
    runs: int,
    temperature: float | None,
    max_tokens: int | None,
    concurrency: int | None,
    timeout: float | None,
    output: Path | None,
    resume: bool,
    retry_failed: bool,
    dry_run: bool,
) -> None:
    """Compare six matched continuations of each initial answer."""
    if bool(model) == demo or (local_url and demo):
        raise click.UsageError(
            "Select either --demo or --model ID, optionally with --local-url for a local model."
        )
    if count and items:
        raise click.UsageError("--count only applies to generated items")
    if retry_failed and not resume:
        raise click.UsageError("--retry-failed requires --resume")
    try:
        settings = get_settings()
        if output is not None:
            settings.output_dir = output
        if concurrency is not None:
            settings.concurrency = concurrency
        if timeout is not None:
            settings.request_timeout = timeout
        design = Design(
            model_id=model or "synthetic",
            seed=seed,
            turns=turns,
            runs=runs,
            temperature=temperature,
            max_tokens=max_tokens or settings.max_tokens,
            local_url=local_url,
            demo=demo,
        )
        questions = (
            load_items(items) if items else generate_items(count or (96 if demo else 12), seed)
        )
        plan = design.identity(questions)
        if dry_run:
            click.echo(
                json.dumps(
                    {
                        **plan,
                        "concurrency": settings.concurrency,
                        "timeout": settings.request_timeout,
                        "output": str(settings.output_dir),
                    },
                    indent=2,
                )
            )
            return
        if not (demo or local_url or resume):
            key = plan["provider"] + "_api_key"
            if not getattr(settings, key):
                raise click.ClickException(f"Missing {key.upper()} for {model}")
        click.echo(
            f"{plan['provider']} · {len(questions) * runs} trials · up to "
            f"{plan['max_requests_before_retries']} requests before retries on a fresh run"
        )
        with click.progressbar(length=len(questions) * runs, label="Trials") as progress:
            archive, stem = asyncio.run(
                execute(
                    design,
                    questions,
                    settings,
                    resume=resume,
                    retry_failed=retry_failed,
                    advance=lambda: progress.update(1),
                )
            )
        _report(archive, stem)
    except (ValueError, OSError, sqlite3.DatabaseError) as exc:
        raise click.ClickException(str(exc)) from exc


@click.command()
@click.argument("traces", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--output", "-o", type=click.Path(file_okay=False, path_type=Path))
def replay(traces: Path, output: Path | None) -> None:
    """Validate and rescore one study traces JSON file without model access."""
    try:
        archive = Archive.model_validate_json(traces.read_text(encoding="utf-8"))
        stem = (output or traces.parent) / traces.stem.removesuffix("_traces")
        _report(archive, stem)
    except (ValueError, OSError) as exc:
        raise click.ClickException(str(exc)) from exc


@click.command()
@click.option("--count", type=click.IntRange(1, 10000), default=12, show_default=True)
@click.option("--seed", type=int, default=42, show_default=True)
def generate(count: int, seed: int) -> None:
    """Print a reusable JSON array of study items, including keys and evidence."""
    click.echo(
        json.dumps(
            [i.model_dump() for i in generate_items(count, seed)], indent=2, ensure_ascii=False
        )
    )
