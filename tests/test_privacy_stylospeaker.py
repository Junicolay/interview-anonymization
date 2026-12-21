import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from src.privacy import stylospeaker as ss


def test_exact_topic_and_endpoint_matching():
    ep = pd.DataFrame(
        dict(speaker=[1, 1, 2, 2, 3, 3, 4, 4], topic=list("xyyxyxxz"), conversation=range(8)),
        index=list("abcdefgh"),
    )
    trials = pd.DataFrame(
        dict(episode_a=list("acega"), episode_b=list("bdfhc"), label=[1, 1, 1, 1, 0])
    )
    pairs = ss.match_training(trials, ep)
    assert len(pairs) == 6 and ss.verify_pairs(pairs, ep) == 1
    assert set(pairs.episode_a) == set("adf")
    assert set(pairs.episode_b) == set("bce")
    assert pairs.label.sum() == 3
    pd.testing.assert_frame_equal(ss.match_training(trials, ep), pairs)
    with pytest.raises(ValueError):
        ss.verify_pairs(pairs.iloc[:-1], ep)


def test_single_speaker_stratum_cannot_be_negative():
    ep = pd.DataFrame(dict(speaker=[1, 1, 1], topic=list("xyy")), index=list("abc"))
    trials = pd.DataFrame(dict(episode_a=list("aa"), episode_b=list("bc"), label=[1, 1]))
    with pytest.raises(ValueError, match="No matchable"):
        ss.match_training(trials, ep)


def test_pair_features_are_symmetric():
    docs = {"a": csr_matrix([[1, 3, -2]]), "b": csr_matrix([[4, 0, 2]])}
    pairs = pd.DataFrame(dict(episode_a=["a", "b"], episode_b=["b", "a"]))
    np.testing.assert_array_equal(ss.pair_matrix(pairs, docs, "diffabs").toarray(), [[3, 3, 4]] * 2)
    np.testing.assert_array_equal(
        ss.pair_matrix(pairs, docs, "diffabsprod").toarray(), [[3, 3, 4, 4, 0, -4]] * 2
    )


def test_no_held_out_or_unknown_split():
    for split in ("test", "all", ""):
        with pytest.raises(ValueError):
            ss.load_data(split)


def test_document_scaler_and_vocabulary_do_not_fit_development(tmp_path, monkeypatch):
    monkeypatch.setattr(ss, "SOURCE", tmp_path)
    (tmp_path / "config.yaml").write_text(
        "char_ngram_range: [3, 6]\ntok_ngram_range: [1, 3]\npos_ngram_range: [1, 3]\n"
    )
    train = ["she said hello", "she went away"]
    dev = ["unseen utterance"]
    cache = {
        ss.digest(text): ("NOUN VERB", [value])
        for text, value in zip(train + dev, [1.0, 3.0, 100.0], strict=True)
    }
    fitted, rows = ss.fit_documents(train + [train[0]], dev, cache)
    assert "unseen" not in fitted["tok"].vocabulary_
    assert fitted["stylo"].mean_[0] == 2.0
    assert rows[dev[0]][0, -1] == 98.0
    np.testing.assert_allclose(
        ss.transform_documents(fitted, dev, cache).toarray(), rows[dev[0]].toarray()
    )


def test_grouped_bootstrap_identical_predictions_have_zero_contrast():
    from scripts.evaluate_switchboard_stylospeaker import speaker_bootstrap

    ep = pd.DataFrame({"speaker": [1, 1, 2, 2, 3, 3]}, index=list("abcdef"))
    dev = pd.DataFrame(
        {"episode_a": list("aceace"), "episode_b": list("bdfdfa"), "label": [1, 1, 1, 0, 0, 0]}
    )
    scores = {name: np.arange(6, dtype=float) for name in (ss.PRIMARY, "sluar", "styledistance")}
    intervals = speaker_bootstrap(dev, ep, scores, draws=50)
    np.testing.assert_array_equal(intervals.loc["primary_minus_sluar"], [0.0, 0.0])
    np.testing.assert_array_equal(intervals.loc[ss.PRIMARY], [1.0, 1.0])
