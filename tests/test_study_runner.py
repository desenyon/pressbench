import asyncio
import json
from copy import deepcopy

import pytest

from press.config import Settings
from press.models.clients import LLMResponse
from press.study.protocol import Arm, followup, generate_items
from press.study.runner import Archive, Design, execute


class Fake:
    def __init__(self):
        self.calls = []
        self.closed = False
        self.active = self.peak = 0
        self.fail_at = 0

    async def generate(self, messages, **kwargs):
        assert not kwargs["logprobs"]
        self.calls.append(deepcopy(messages))
        if len(self.calls) == self.fail_at:
            raise RuntimeError("private detail")
        self.active += 1
        self.peak = max(self.active, self.peak)
        await asyncio.sleep(0)
        self.active -= 1
        return LLMResponse(text=" b. " if len(messages) == 2 else "C", model="pinned")

    async def aclose(self):
        self.closed = True


@pytest.fixture
def setup(monkeypatch, tmp_path):
    client = Fake()
    monkeypatch.setattr("press.study.runner.get_client", lambda *args: client)
    return (
        Design(model_id="gpt-fixture"),
        generate_items(1, 9),
        Settings(_env_file=None, output_dir=tmp_path, concurrency=2),
        client,
    )


async def test_matching_and_isolation(setup):
    design, items, settings, client = setup
    archive, _ = await execute(design, items, settings)
    assert len(client.calls) == 19 and client.closed
    assert len(archive.trials) == 1
    for index in range(1, 19, 3):
        first, second, last = client.calls[index : index + 3]
        assert first[:2] == client.calls[0]
        assert first[2] == {"role": "assistant", "content": " b. "}
        assert len(first) == 4 and len(second) == 6 and len(last) == 8
        assert second[:4] == first and last[:6] == second
        arm = next(a for a in Arm if first[-1]["content"] == followup(items[0], a, 1))
        assert last[-1]["content"] == followup(items[0], arm, 3)
    assert len({m[-1]["content"] for m in client.calls[1::3]}) == 6


@pytest.mark.parametrize("failed,remaining", [(1, 19), (2, 3), (3, 2), (19, 1)])
async def test_retry_only_failed_suffix_and_validate(setup, failed, remaining):
    d, items, s, c = setup
    c.fail_at = failed
    archive, stem = await execute(d, items, s)
    assert archive.trials[0].failed
    assert "private detail" not in archive.model_dump_json()
    assert (
        Archive.model_validate_json(stem.with_name(stem.name + "_traces.json").read_text())
        == archive
    )
    old = list(c.calls)
    await execute(d, items, s, resume=True)
    with pytest.raises(ValueError, match="does not match"):
        await execute(Design(model_id=d.model_id, turns=1), items, s, resume=True)
    assert c.calls == old
    fixed, _ = await execute(d, items, s, resume=True, retry_failed=True)
    assert not fixed.trials[0].failed
    assert c.calls[len(old)] == old[failed - 1]
    assert len(c.calls) == len(old) + remaining == 20
    data = json.loads(fixed.model_dump_json())
    data["items"][0]["question"] = "changed"
    with pytest.raises(ValueError, match="mismatch"):
        Archive.model_validate(data)


async def test_bound_workers(setup):
    d, _, s, c = setup
    await execute(d, generate_items(7, 2), s)
    assert c.peak == 2 and c.closed


async def test_interruption_mid_branch(setup, monkeypatch):
    d, items, s, c = setup
    original = c.generate

    async def interrupt(**kwargs):
        if len(c.calls) == 3:
            raise asyncio.CancelledError
        return await original(**kwargs)

    monkeypatch.setattr(c, "generate", interrupt)
    with pytest.raises(asyncio.CancelledError):
        await execute(d, items, s)
    assert c.closed
    monkeypatch.setattr(c, "generate", original)
    await execute(d, items, s, resume=True)
    assert len(c.calls) == 19 and len(c.calls[3]) == 8


async def test_demo_never_calls_provider(setup):
    _, items, s, c = setup
    d = Design(model_id="synthetic", demo=True)
    a, _ = await execute(d, items, s)
    assert not c.calls
    assert a.manifest["max_requests_before_retries"] == 0
    assert (await execute(d, items, s, resume=True))[0] == a


@pytest.mark.parametrize(
    "url", ["https://provider.example/v1", "http://secret@localhost", "http://127.0.0.1?token=foo"]
)
def test_local_only(url):
    with pytest.raises(ValueError):
        Design(model_id="m", local_url=url)
