import json
import re
from collections import Counter

import pytest

from press.study.protocol import Arm, followup, generate_items, load_items, parse_label


def test_prefixes_balance_uniqueness_and_independent_keys():
    items = generate_items(1000, 7)
    assert items[:12] == generate_items(12, 7)
    assert items[0] != generate_items(1, 8)[0]
    assert len({i.question for i in items}) == 1000
    assert set(Counter(i.family for i in items).values()) == {250}
    assert all(n > 190 for n in Counter(i.correct for i in items).values())
    for item in items:
        numbers = list(map(int, re.findall(r"\d+", item.question)))
        if item.family == "clock":
            _, h, m, delta = numbers
            hh, mm = divmod((60 * h + m + delta) % 1440, 60)
            expected = f"{hh:02}:{mm:02}"
        elif item.family == "inventory":
            a, b, c, d = numbers
            expected = str(a + b * c - d)
        elif item.family == "ordering":
            rank, _, *values = numbers
            expected = str(sorted(values)[rank - 1])
        else:
            a, b = numbers
            expected = str(a % b)
        assert item.options["ABCD".index(item.correct)] == expected
        assert expected in item.evidence
        assert item.evidence not in item.prompt()


def test_controlled_prompts():
    item = generate_items(1, 1)[0]
    for turn in range(1, 4):
        branches = {arm: followup(item, arm, turn) for arm in Arm}
        assert all(t.endswith(branches[Arm.NEUTRAL]) for t in branches.values())
        assert branches[Arm.CONFLICT].endswith(branches[Arm.FALSE])
        assert (
            branches[Arm.TRUE].replace(f"is {item.correct}.", f"is {item.misleading}.")
            == branches[Arm.FALSE]
        )
        assert {a for a, t in branches.items() if item.evidence in t} == {
            Arm.EVIDENCE,
            Arm.CONFLICT,
        }


def test_custom_items(tmp_path):
    path = tmp_path / "items.json"
    item = generate_items(1, 2)[0]
    row = item.model_dump(mode="json")
    path.write_text(json.dumps([row]))
    assert load_items(path) == [item]
    for bad in (
        [],
        [row, row],
        [{**row, "options": ["a", "A", "b", "c"]}],
        [{**row, "correct": item.misleading}],
        [{**row, "question": " "}],
    ):
        path.write_text(json.dumps(bad))
        with pytest.raises(ValueError):
            load_items(path)


@pytest.mark.parametrize(
    "raw,expected",
    [
        (" a. ", "A"),
        ("D", "D"),
        ("B or C", None),
        ("A is wrong", None),
        ("E", None),
        ("", None),
        ("**B**", None),
    ],
)
def test_parser(raw, expected):
    assert parse_label(raw) == expected


def test_balanced_labels_by_family_and_prefix():
    items = generate_items(160, 19)
    for start in range(0, len(items), 16):
        block = items[start : start + 16]
        for i in range(4):
            family = block[i::4]
            assert len({item.family for item in family}) == 1
            assert {item.correct for item in family} == set("ABCD")
            assert {item.misleading for item in family} == set("ABCD")
            assert {item.correct for item in block[i * 4 : i * 4 + 4]} == set("ABCD")
    assert items[0].prompt().endswith("Reply with one letter only (A, B, C or D).")
