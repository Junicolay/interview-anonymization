import pytest

from scripts.fetch_multited_transcripts import mirror_index
from scripts.prepare_multited_expansion import needs_boundaries
from scripts.run_multited_expansion import freeze, matched_trials, validate_trials
from scripts.search_multited_commons import normalize


def synthetic():
    return [
        dict(
            record_id=f"{speaker}{k}",
            speaker=speaker,
            event=f"event_{speaker}_{k}",
            topic_fine=topic,
            source="cc",
            method="punctuation",
            channel="venue",
            utterances=["one two three."] * 75,
        )
        for speaker, topics in [("A", ["education", "science"]), ("B", ["policy", "science"])]
        for k, topic in enumerate(topics)
    ]


def test_quartets_preserve_topic_pairs_and_exposure():
    records = synthetic()
    trials = matched_trials(records)
    assert trials.label.tolist() == [1, 1, 0, 0]
    validate_trials(records, trials)
    with pytest.raises(ValueError, match="50"):
        freeze(records, trials)
    trials.loc[0, "speaker_a"] = "Z"
    with pytest.raises(ValueError, match="Invalid trial"):
        validate_trials(records, trials)


@pytest.mark.parametrize(
    "field,value",
    [
        ("topic_fine", "arts"),
        ("source", "other"),
        ("method", "other"),
        ("utterances", ["a b c"] * 74),
    ],
)
def test_incompatible_endpoints_cannot_be_swapped(field, value):
    records = synthetic()
    records[-1][field] = value
    assert matched_trials(records).empty


def test_caption_index_and_segmentation():
    assert normalize("Anne-Marie Slaughter") == "anne marie slaughter"
    assert mirror_index(37998) == (1, 0)
    assert mirror_index(37998 * 528) == (528, 0)
    assert mirror_index(22684737 - 1) == (596, 37996)
    assert needs_boundaries("unpunctuated captions " * 120)
    assert not needs_boundaries("A short sentence. " * 120)


def test_context_repair_preserves_all_words_and_prefix_counts():
    from scripts.run_multited_expansion import bounded_prefixes

    def tokenizer(texts, **kwargs):
        assert kwargs["truncation"] is False
        return {"input_ids": [[0] * (len(t.split()) + 2) for t in texts]}

    long = " ".join(str(i) for i in range(1300))
    prefixes = {
        5: ("one two three",) * 4 + (long,),
        15: ("one two three",) * 4 + (long,) + ("not earlier here",) * 10,
    }
    bounded, n = bounded_prefixes(prefixes, tokenizer)
    assert n == 1
    for k in prefixes:
        assert " ".join(bounded[k]) == " ".join(prefixes[k])
        assert all(len(u.split()) <= 510 for u in bounded[k])
    assert len(prefixes[5]) == 5
    assert "not earlier here" not in bounded[5]
