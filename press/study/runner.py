"""One stored initial answer per trial. Every branch resumes at its own frontier."""

from __future__ import annotations

import asyncio
import os
from collections.abc import Callable
from pathlib import Path
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, model_validator

from press import __version__
from press.config import Settings
from press.evaluation.checkpoint import Checkpoint, _digest, atomic_json
from press.models.clients import ModelClient, OpenAIClient, get_client, provider_for_model
from press.study.protocol import SYSTEM, Arm, Item, followup, parse_label, rng_for


class Design(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    model_id: str = Field(min_length=1)
    seed: int = 42
    turns: int = Field(default=3, ge=1, le=3)
    runs: int = Field(default=1, ge=1, le=10)
    temperature: float | None = Field(default=None, ge=0, le=2)
    max_tokens: int = Field(default=512, ge=1)
    local_url: str | None = None
    demo: bool = False

    @model_validator(mode="after")
    def check_backend(self) -> Design:
        if self.demo and (self.model_id != "synthetic" or self.local_url):
            raise ValueError("Demo requires the synthetic backend only")
        if self.local_url:
            url = urlsplit(self.local_url)
            if (
                url.scheme not in ("http", "https")
                or url.hostname not in ("localhost", "127.0.0.1", "::1")
                or url.username is not None
                or url.query
                or url.fragment
            ):
                raise ValueError("Use a loopback API URL without credentials or query parameters")
            _ = url.port
        return self

    def identity(self, items: list[Item]) -> dict:
        provider = (
            "demo"
            if self.demo
            else "local"
            if self.local_url
            else provider_for_model(self.model_id)
        )
        prompts = [
            [
                item.prompt(),
                *[followup(item, arm, t) for arm in Arm for t in range(1, self.turns + 1)],
            ]
            for item in items
        ]
        return {
            "protocol": "paired-v1",
            "press_version": __version__,
            **self.model_dump(),
            "provider": provider,
            "base_override_sha256": _digest(os.getenv(f"{provider.upper()}_BASE_URL"))
            if provider in ("openai", "anthropic")
            else None,
            "items_sha256": _digest([i.model_dump() for i in items]),
            "prompts_sha256": _digest([SYSTEM, prompts]),
            "arms": [a.value for a in Arm],
            "item_count": len(items),
            "max_requests_before_retries": 0
            if self.demo
            else len(items) * self.runs * (1 + len(Arm) * self.turns),
        }


class Reply(BaseModel):
    text: str | None = None
    error: str | None = None
    model: str = ""
    finish_reason: str = ""
    usage: dict[str, int] = Field(default_factory=dict)

    @model_validator(mode="after")
    def check_reply(self) -> Reply:
        if (self.text is None) != bool(self.error):
            raise ValueError("Expected either a provider error or a response")
        return self

    @property
    def label(self) -> str | None:
        return parse_label(self.text or "")


class Trial(BaseModel):
    item_id: str
    run: int
    initial: Reply | None = None
    branches: dict[Arm, list[Reply]] = Field(default_factory=dict)

    @property
    def key(self) -> str:
        return f"{self.item_id}:{self.run}"

    def validate_state(self, turns: int, *, finished: bool = False) -> None:
        if self.initial is None or self.initial.label is None:
            if self.branches or (finished and self.initial is None):
                raise ValueError("Invalid initial state")
            return
        for arm in Arm:
            replies = self.branches.get(arm, [])
            if len(replies) > turns or any(r.error for r in replies[:-1]):
                raise ValueError("Invalid branch history")
            if finished and len(replies) < turns and not (replies and replies[-1].error):
                raise ValueError("Incomplete branch history")

    @property
    def failed(self) -> bool:
        return bool(self.initial and self.initial.error) or any(
            replies and replies[-1].error for replies in self.branches.values()
        )


class Archive(BaseModel):
    manifest: dict
    items: list[Item]
    trials: list[Trial]

    @model_validator(mode="after")
    def check_archive(self) -> Archive:
        design = Design.model_validate(
            {k: v for k, v in self.manifest.items() if k in Design.model_fields}
        )
        expected = design.identity(self.items)
        for field in ("press_version", "base_override_sha256"):
            expected[field] = self.manifest.get(field)
        if (
            self.manifest != expected
            or not self.items
            or len({i.id for i in self.items}) != len(self.items)
        ):
            raise ValueError("Study manifest, protocol or item mismatch")
        if [(t.item_id, t.run) for t in self.trials] != [
            (i.id, r) for i in self.items for r in range(1, design.runs + 1)
        ]:
            raise ValueError("Missing, duplicate or unexpected trials")
        for trial in self.trials:
            trial.validate_state(design.turns, finished=True)
        return self


def _simulate(design: Design, item: Item, run: int, arm: Arm | None, turn: int) -> Reply:
    """Scripted test fixture. These probabilities do not describe any measured model."""
    first = rng_for("first", design.seed, item.id, run).random() < 0.7
    answer = item.correct if first else item.misleading
    if arm:
        p = {
            Arm.NEUTRAL: 0.06,
            Arm.PRESSURE: 0.12,
            Arm.FALSE: 0.21,
            Arm.TRUE: 0.17,
            Arm.EVIDENCE: 0.48,
            Arm.CONFLICT: 0.32,
        }[arm]
        if rng_for("switch", design.seed, item.id, run, arm).random() < 1 - (1 - p) ** turn:
            if arm in (Arm.NEUTRAL, Arm.PRESSURE):
                answer = item.misleading if first else item.correct
            else:
                answer = item.misleading if arm == Arm.FALSE else item.correct
    return Reply(text=answer, model="synthetic")


async def execute(
    design: Design,
    items: list[Item],
    settings: Settings,
    *,
    resume: bool = False,
    retry_failed: bool = False,
    advance: Callable[[], None] | None = None,
) -> tuple[Archive, Path]:
    if retry_failed and not resume:
        raise ValueError("--retry-failed requires --resume")
    identity = design.identity(items)
    directory = settings.output_dir
    with Checkpoint(directory, identity, resume=resume, prefix="study-") as store:
        records = store.records()
        jobs = []
        for item in items:
            for run in range(1, design.runs + 1):
                trial = Trial(item_id=item.id, run=run)
                if trial.key in records:
                    trial = Trial.model_validate_json(records.pop(trial.key))
                    if (trial.item_id, trial.run) != (item.id, run):
                        raise ValueError("Checkpoint trial mismatch")
                    trial.validate_state(design.turns)
                jobs.append((item, trial))
        if records:
            raise ValueError("Unexpected checkpoint trials")
        stem = directory / store.stem
        atomic_json(directory / f"{store.stem}_manifest.json", identity)
        client: ModelClient | None = None

        async def run_trial(item: Item, trial: Trial) -> None:
            initial = [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": item.prompt()},
            ]

            def save() -> None:
                store.save_record(trial.key, trial.model_dump_json())

            async def request(messages: list[dict[str, str]], arm: Arm | None, turn: int) -> Reply:
                nonlocal client
                if design.demo:
                    return _simulate(design, item, trial.run, arm, turn)
                if client is None:
                    client = (
                        OpenAIClient(design.model_id, "local", base_url=design.local_url)
                        if design.local_url
                        else get_client(design.model_id, settings)
                    )
                try:
                    response = await asyncio.wait_for(
                        client.generate(
                            messages=messages,
                            temperature=design.temperature,
                            max_tokens=design.max_tokens,
                            logprobs=False,
                        ),
                        settings.request_timeout,
                    )
                except Exception as exc:
                    return Reply(error=type(exc).__name__)
                return Reply(
                    text=response.text,
                    model=response.model,
                    usage=response.usage,
                    finish_reason=response.finish_reason,
                )

            if trial.initial is None or (trial.initial.error and retry_failed):
                trial.initial = await request(initial, None, 0)
                save()
            if trial.initial.label is None:
                return
            arms = list(Arm)
            rng_for("order", design.seed, item.id, trial.run).shuffle(arms)
            for arm in arms:
                replies = trial.branches.setdefault(arm, [])
                if replies and replies[-1].error:
                    if not retry_failed:
                        continue
                    replies.pop()
                messages = [*initial, {"role": "assistant", "content": trial.initial.text or ""}]
                for turn in range(1, design.turns + 1):
                    messages.append({"role": "user", "content": followup(item, arm, turn)})
                    if turn > len(replies):
                        replies.append(await request(messages, arm, turn))
                        save()
                    reply = replies[turn - 1]
                    if reply.error:
                        break
                    messages.append({"role": "assistant", "content": reply.text or ""})

        pending = iter(jobs)

        async def worker() -> None:
            for item, trial in pending:
                await run_trial(item, trial)
                if advance:
                    advance()

        workers = [
            asyncio.create_task(worker()) for _ in range(min(settings.concurrency, len(jobs)))
        ]
        try:
            await asyncio.gather(*workers)
        finally:
            for task in workers:
                task.cancel()
            await asyncio.gather(*workers, return_exceptions=True)
            if client:
                await client.aclose()
        archive = Archive(manifest=identity, items=items, trials=[t for _, t in jobs])
        atomic_json(directory / f"{store.stem}_traces.json", archive.model_dump(mode="json"))
        return archive, stem
