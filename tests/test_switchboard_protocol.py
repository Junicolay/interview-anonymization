from itertools import combinations

import pandas as pd
import pytest

from src.datasets.switchboard import eligible_conversations
from src.privacy.switchboard import (
    PARTITIONS,
    allocate_speakers,
    build_trials,
    partition_calls,
    reduce_crossings,
)


@pytest.fixture
def corpus():
    # Z is never eligible. Its call with E must be excluded even though
    # E is the only eligible side, leaving E with only one topic.
    calls = [
        ("A", "X", "food"),
        ("A", "B", "travel"),
        ("B", "X", "food"),
        ("B", "Y", "books"),
        ("C", "Z", "food"),
        ("C", "Z", "music"),
        ("D", "W", "travel"),
        ("D", "W", "food"),
        ("E", "X", "music"),
        ("E", "Z", "food"),
        ("E", "Y", "music"),
    ]
    callers = {str(i): (a, b) for i, (a, b, _) in enumerate(calls)}
    rows = [(a, str(i), topic, 3) for i, (a, _, topic) in enumerate(calls)]
    rows.append(("B", "1", "travel", 3))
    segments = pd.DataFrame(rows, columns=["speaker", "conversation", "topic", "n_words"])
    initial = eligible_conversations(segments, 1, 3)
    allocation = dict.fromkeys("ABEXY", "train")
    allocation.update(dict.fromkeys("CZ", "development"))
    allocation.update(dict.fromkeys("DW", "test"))
    return segments, initial, callers, allocation


def test_disjoint_participants_and_singleton_negatives(corpus):
    segments, initial, callers, allocation = corpus
    audit = partition_calls(initial, callers, allocation)
    assert audit[audit.speaker == "E"].status.value_counts().to_dict() == {
        "crossing": 1,
        "retained": 2,
    }
    kept = audit[audit.status == "retained"]
    assert set(kept.speaker) == set("ABCDE")
    assert kept.loc[kept.speaker == "E", "topic"].nunique() == 1
    groups = [set(kept[kept.partition == p].conversation) for p in PARTITIONS]
    for left, right in combinations(groups, 2):
        assert left.isdisjoint(right)
        assert {s for c in left for s in callers[c]}.isdisjoint(
            {s for c in right for s in callers[c]}
        )


def test_complete_unique_hard_trials(corpus):
    _, initial, callers, allocation = corpus
    sex = dict.fromkeys(allocation, "f")
    audit = partition_calls(initial, callers, allocation)
    rows = audit[audit.status == "retained"]
    trials = build_trials(rows, callers, sex)
    assert trials.label.value_counts().to_dict() == {1: 6, 0: 2}
    assert trials.trial_id.is_unique
    assert (trials.conversation_a == trials.conversation_b).sum() == 1
    assert trials.primary.all()
    assert (trials.speaker_a.eq(trials.speaker_b) == trials.label.eq(1)).all()
    assert (trials.topic_a.eq(trials.topic_b) == trials.label.eq(0)).all()
    assert not trials.duplicated(["episode_a", "episode_b"]).any()
    for side in ("episode_a", "episode_b"):
        assert trials[side].map(rows.set_index("episode").partition).equals(trials.partition)
    pd.testing.assert_frame_equal(trials, build_trials(rows.iloc[::-1], callers, sex))
    with pytest.raises(ValueError, match="Duplicate"):
        build_trials(pd.concat([rows, rows]), callers, sex)


def test_seed_and_refinement_are_reproducible(corpus):
    segments, initial, callers, _ = corpus
    first = allocate_speakers(callers)
    again = allocate_speakers(dict(reversed(list(callers.items()))), seed=42)
    assert first == again
    final = reduce_crossings(initial, callers, first)
    assert final == reduce_crossings(initial.iloc[::-1], callers, again)
    assert first == again
    speakers = initial.speaker.unique()
    assert sorted(final[s] for s in speakers) == sorted(first[s] for s in speakers)
    audit = partition_calls(initial, callers, final)
    assert (
        audit.groupby("conversation")
        .status.apply(lambda x: ("crossing" in set(x)) == (x == "crossing").all())
        .all()
    )


def test_negative_sampling_keeps_orientation_and_rng():
    import random

    callers = {str(i): (str(i), "x") for i in range(6)}
    callers["6"] = ("0", "x")
    rows = pd.DataFrame(
        [(a, c, "a" if c != "6" else "b") for c, (a, _) in callers.items()],
        columns=["speaker", "conversation", "topic"],
    )
    assignment = dict.fromkeys("012345x", "train")
    sex = dict.fromkeys(assignment, "m")
    episodes = partition_calls(rows, callers, assignment)
    before = random.getstate()
    pairs = build_trials(episodes, callers, sex)
    assert before == random.getstate()
    assert len(pairs) == 16
    assert pairs[pairs.primary].label.value_counts().to_dict() == {0: 1, 1: 1}
    pd.testing.assert_frame_equal(pairs, build_trials(episodes.iloc[::-1], callers, sex))


def test_protocol_e_freeze_is_intact_and_no_test_split():
    from src.privacy import protocol_e as e

    datasets = e.verify()
    assert set(datasets) == {"train", "development"}
    trials, ep = datasets["development"]
    assert len(trials) == 284
    assert trials.label.value_counts().to_dict() == {1: 142, 0: 142}
    assert trials.quartet.nunique() == 71
    assert not set(datasets["train"][1].conversation) & set(ep.conversation)
