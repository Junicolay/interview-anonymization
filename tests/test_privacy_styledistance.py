"""Model-free tests of StyleDistance context planning and paired diagnostics."""

import numpy as np
import pandas as pd
import pytest

from scripts.evaluate_switchboard_styledistance import paired_bootstrap, topic_auc
from src.privacy import styledistance as sd


class Tokenizer:
    def num_special_tokens_to_add(self, pair):
        assert not pair
        return 2

    def __call__(self, texts, add_special_tokens, truncation):
        assert not add_special_tokens and not truncation
        return {"input_ids": [s.split() for s in texts]}


class Encoder:
    tokenizer = Tokenizer()
    max_seq_length = 6

    def encode(self, texts, **kwargs):
        assert kwargs["device"] == "cpu" and not kwargs["normalize_embeddings"]
        self.calls = texts
        return np.array([[1.0, 0.0] if s == "a b c d" else [0.0, 2.0] for s in texts])


def test_no_truncation_no_overlap_and_weighted_native_vectors():
    model = Encoder()
    short = ("a b", "c d")
    long = (*short, "x", "x")
    vectors, counts, stats = sd.embed(model, {1: short, 2: long, 3: long})
    assert counts == {1: 1, 2: 2, 3: 2}
    assert sorted(model.calls) == ["a b c d", "x x"]
    assert stats["unique_inputs"] == 2
    np.testing.assert_allclose(vectors[short], [1.0, 0.0])
    np.testing.assert_allclose(vectors[long], np.array([1.0, 1.0]) / np.sqrt(2))


def test_chunking_preserves_whole_acts_order_and_multiplicity():
    episode = ("a b c", "a b c", "x", "a b c")
    plans, weights = sd.plan(Tokenizer(), {1: episode}, limit=6)
    assert plans[episode] == ["a b c", "a b c x", "a b c"]
    assert weights == {"a b c": 3, "a b c x": 4}
    assert " ".join(plans[episode]) == " ".join(episode)


def test_excessive_act_or_unknown_boundary_fails_closed():
    with pytest.raises(ValueError, match="exceeds"):
        sd.plan(Tokenizer(), {1: ("one two three",)}, limit=4)

    class Boundary(Tokenizer):
        def __call__(self, texts, **kwargs):
            result = super().__call__(texts, **kwargs)
            for text, ids in zip(texts, result["input_ids"], strict=True):
                if text == "one two":
                    ids.append("extra")
            return result

    with pytest.raises(ValueError, match="boundary"):
        sd.plan(Boundary(), {1: ("one", "two")}, limit=4)


def test_bootstrap_weights_speakers_equally_and_pairs_samples():
    index = pd.MultiIndex.from_arrays([[1, 1, 1, 2], [1, 2, 3, 4]], names=["speaker", "pair"])
    ranks = pd.DataFrame(
        {"sluar": [0.0, 0.0, 0.0, 0.8], "styledistance": [0.1, 0.1, 0.1, 0.9]}, index=index
    )
    stats = paired_bootstrap(ranks, draws=500)
    assert stats.loc["sluar", "win_rate"] == pytest.approx(0.4)
    np.testing.assert_allclose(stats.loc["styledistance", ["delta_low", "delta_high"]], [0.1, 0.1])
    with pytest.raises(ValueError, match="Unpaired"):
        paired_bootstrap(ranks.mask(ranks.eq(0.8)))


def test_topic_diagnostic_ignores_call_partners():
    episodes = pd.DataFrame(
        dict(speaker=[1, 2, 3, 4], conversation=[1, 1, 2, 3], topic=["x", "x", "y", "y"])
    )
    matrix = np.array([[1, 0], [-1, 0], [0, 1], [0, 1]])
    assert topic_auc(episodes, matrix) == 1
