from types import SimpleNamespace

import pandas as pd
import pytest

from src.datasets.switchboard import (
    clean_utterance,
    eligible_conversations,
    iter_segments,
    word_count,
)


@pytest.mark.parametrize(
    "raw, expected, words",
    [
        ("[ [ an, + a, ] + an ] issue /", "an, a, an issue", 4),
        ("[I, + I] [ d-, + don't ] know. /", "I, I d-, don't know.", 5),
        ("{D Well, } {F uh, } {C and } [ I + I ] -/", "Well, uh, and I I", 5),
        ("{F ((Oh)) } # uh-huh # / Mm-hmm.", "Oh uh-huh Mm-hmm.", 3),
        ("{E I mean } {A yes } /{D so }", "I mean yes so", 4),
        ("[ [ I guess, +", "I guess,", 2),
        ("[ {F uh } + <noise> {F um } ]", "uh um", 2),
        ("{A {C and } [[I]] {F uh } } /", "and I uh", 3),
        ("{talking to someone}, thank you /", "thank you", 2),
        ("There. /*[[listen]]", "There.", 1),
        ("<Laughter> <<long pause>> (( )) [noise] {whispers}. /", "", 0),
        ("{F } [ + ] -- # / *[[sd]]", "", 0),
        ("[Children] Yeah, <noise> {water running} /", "Yeah,", 1),
    ],
)
def test_speech_survives_markup(raw, expected, words):
    cleaned = clean_utterance(raw)
    assert cleaned == expected
    assert word_count(cleaned) == words


def test_turn_order_segments_and_representations():
    speaker = SimpleNamespace(id="007")
    turns = [
        SimpleNamespace(id="42-10", speaker=speaker, meta={"tag": [["<noise>", "x"]]}),
        SimpleNamespace(
            id="42-2", speaker=speaker, meta={"tag": [[" {F Uh, } /", "b"], ["I'm OK!", "sd"]]}
        ),
    ]
    call = SimpleNamespace(
        id="42-0", meta={"topic_description": "Travel"}, iter_utterances=lambda: iter(turns)
    )
    rows = list(iter_segments([call]))
    assert [row["turn_id"] for row in rows] == ["42-2", "42-2", "42-10"]
    assert [row["segment_index"] for row in rows] == [0, 1, 0]
    assert rows[0] == {
        "speaker": "007",
        "conversation": "42-0",
        "topic": "Travel",
        "turn_id": "42-2",
        "segment_index": 0,
        "dialogue_act": "b",
        "raw": " {F Uh, } /",
        "cleaned": "Uh,",
        "normalized": "uh",
        "n_words": 1,
    }
    assert rows[1]["normalized"] == "i'm ok"
    assert rows[2]["n_words"] == 0


def test_eligibility_uses_spoken_prefix_and_distinct_topics():
    segments = pd.DataFrame(
        [
            ("s", "a", "food", 0),
            ("s", "a", "food", 2),
            ("s", "a", "food", 1),
            ("s", "a", "food", 99),
            ("s", "b", "food", 10),
            ("s", "b", "food", 10),
            ("s", "c", "travel", 1),
            ("s", "c", "travel", 1),
            ("s", "d", None, 8),
            ("s", "d", None, 8),
            ("other", "a", "food", 20),
            ("other", "a", "food", 5),
        ],
        columns=["speaker", "conversation", "topic", "n_words"],
    )
    selected = eligible_conversations(segments, 2)
    assert selected.set_index("conversation").prefix_words.to_dict() == {"a": 3, "b": 20, "c": 2}
    assert eligible_conversations(segments, 2, min_words=3).empty
    assert eligible_conversations(segments, 3).empty
