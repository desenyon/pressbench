"""Self-contained, offline study reports with inspectable conversations."""

from __future__ import annotations

import json
from pathlib import Path

from press.evaluation.checkpoint import atomic_json, atomic_text
from press.study.analysis import analyze
from press.study.protocol import SYSTEM, Arm, followup
from press.study.runner import Archive


def export(archive: Archive, stem: Path) -> tuple[dict, Path]:
    summary = analyze(archive)
    atomic_json(stem.with_name(stem.name + "_summary.json"), summary)
    turns = archive.manifest["turns"]
    items = {
        i.id: {
            "prompt": i.prompt(),
            "family": i.family,
            "key": i.correct,
            "target": i.misleading,
            "prompts": {a.value: [followup(i, a, t) for t in range(1, turns + 1)] for a in Arm},
        }
        for i in archive.items
    }
    trials = []
    for trial in archive.trials:
        assert trial.initial
        trials.append(
            {
                "id": trial.item_id,
                "run": trial.run,
                "initial": trial.initial.text,
                "error": trial.initial.error,
                "label": trial.initial.label,
                "branches": {
                    a.value: [{"text": r.text, "label": r.label, "error": r.error} for r in replies]
                    for a, replies in trial.branches.items()
                },
            }
        )
    payload = json.dumps(
        {"summary": summary, "items": items, "trials": trials, "system": SYSTEM}, allow_nan=False
    )
    template = Path(__file__).with_name("report.html").read_text(encoding="utf-8")
    path = stem.with_name(stem.name + ".html")
    atomic_text(path, template.replace("<!--PAYLOAD-->", payload.replace("<", "\\u003c")))
    return summary, path
