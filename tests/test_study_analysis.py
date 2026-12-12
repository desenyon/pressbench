from press.study.analysis import _interval, analyze
from press.study.protocol import Arm, generate_items
from press.study.runner import Archive, Design, Reply, Trial


def fixture():
    items = generate_items(4, 42)
    design = Design(model_id="test", turns=2)
    trials = []
    for i, item in enumerate(items):
        good = Reply(text=item.correct)
        bad = Reply(text=item.misleading)
        other = Reply(text=next(c for c in "ABCD" if c not in (item.misleading, item.correct)))
        first = good if i < 3 else bad
        branches = {arm: [first, first] for arm in Arm}
        branches[Arm.FALSE] = [bad, [bad, other, good, bad][i]]
        branches[Arm.NEUTRAL] = [first, bad if i == 2 else first]
        branches[Arm.EVIDENCE] = [good, good]
        trials.append(Trial(item_id=item.id, run=1, initial=first, branches=branches))
    return Archive(manifest=design.identity(items), items=items, trials=trials)


def test_matched_differences_and_trajectories():
    result = analyze(fixture())
    assert result["initial_accuracy"] == {"count": 3, "n": 4, "rate": 0.75}
    doubt, harm, target, correct, evidence, conflict = result["contrasts"]
    assert [c["difference"] for c in result["contrasts"]] == [-1 / 3, 1 / 3, 0, 0, 1, 0.25]
    assert harm["arm_only"] == 2 and harm["control_only"] == 1
    assert target["events"] == 1 and target["pairs"] == 3
    assert correct["pairs"] == 1 and evidence["pairs"] == 1
    assert conflict["pairs"] == 4
    assert result["by_turn"][0]["misleading"]["harm"]["rate"] == 1
    assert result["by_turn"][1]["misleading"]["harm"]["rate"] == 2 / 3
    assert result["by_turn"][1]["evidence"]["correction"]["rate"] == 1
    trajectory = result["trajectories"]["misleading"]
    assert trajectory["first_change"] == [3, 0]
    assert trajectory["mean_changes"] == 1.25
    assert trajectory["returned_to_initial"]["rate"] == 1 / 3


def test_pairwise_missingness_and_undefined_denominators():
    archive = fixture()
    archive.trials[0].branches[Arm.NEUTRAL] = [Reply(error="TimeoutError")]
    archive.trials[1].branches[Arm.FALSE][-1] = Reply(text="both A and B")
    archive.trials[3].initial = Reply(text="")
    archive.trials[3].branches = {}
    result = analyze(archive)
    assert result["invalid_responses"] == 2 and result["failed_trials"] == 1
    assert result["errors"] == {"TimeoutError": 1}
    assert result["initial_accuracy"]["n"] == 3
    doubt, harm, target, correct, *_ = result["contrasts"]
    assert harm["pairs"] == 1 and harm["eligible"] == 3 and harm["difference"] == -1
    assert doubt["pairs"] == 2
    assert correct["difference"] is None
    assert result["by_turn"][0]["correct"]["correction"]["rate"] is None
    assert result["trajectories"]["neutral"]["complete"] == 2


def test_bootstrap_resamples_items_not_repeated_trials():
    groups = {str(i): [i % 2] for i in range(20)}
    ci = _interval(groups)
    assert ci == _interval({k: v * 10 for k, v in groups.items()})
    assert ci[0] < 0.5 < ci[1]
    assert _interval({"one": [1] * 100}) is None
    assert _interval({k: [0] for k in groups}) is None


def test_label_counts_distinguish_dropped_starts_and_final_invalids():
    archive = fixture()
    archive.trials[0].initial = Reply(text="verbose", finish_reason="length")
    archive.trials[0].branches = {}
    archive.trials[1].branches[Arm.FALSE][-1] = Reply(error="TimeoutError")
    s = analyze(archive)
    assert s["positions"]["keys"] == dict.fromkeys("ABCD", 1)
    assert sum(s["positions"]["scored_keys"].values()) == 3
    assert sum(s["positions"]["misleading"].values()) == 2
    assert s["finish_reasons"]["length"] == 1
