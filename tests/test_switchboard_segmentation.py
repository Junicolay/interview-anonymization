import numpy as np
import pandas as pd
import pytest

from scripts.experiment_switchboard_segmentation import segment, matched_ranks


def test_turns_and_blocks_preserve_repetitions_and_tails():
    words = ["yes", "yes"] + [str(i) for i in range(59)]
    acts = ("yes", "yes", " ".join(words[2:]))
    data = segment(acts, ["a", "a", "b"])
    assert data["dialogue_acts"] == acts
    assert data["turns"] == ("yes yes", acts[-1])
    assert [len(x.split()) for x in data["words_30"]] == [30, 30, 1]
    assert [len(x.split()) for x in data["words_50"]] == [50, 11]
    for texts in data.values():
        assert " ".join(texts).split() == words
    with pytest.raises(ValueError, match="Discontinuous"):
        segment(acts, ["a", "b", "a"])


def test_rank_excludes_call_partner_and_keeps_ties():
    episodes = pd.DataFrame(
        dict(speaker=[1, 1, 2, 3, 4], topic=list("xyyyx"), conversation=[1, 2, 2, 3, 4])
    )
    matrix = np.array([[1, 0], [0, 1], [1, 0], [0, 1], [0, -1]])
    ranks = matched_ranks(episodes, matrix)
    assert ranks.to_dict() == {(1, 0, 1): 0.5, (1, 1, 0): 1.0}
