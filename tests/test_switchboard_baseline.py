import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from src.privacy import sluar, switchboard_baseline as baseline


def test_frozen_hashes(tmp_path, monkeypatch):
    csv = tmp_path / "trials.csv"
    csv.write_text("frozen")
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            dict(
                scales=baseline.SCALES,
                manifest_sha256={csv.name: hashlib.sha256(csv.read_bytes()).hexdigest()},
            )
        )
    )
    monkeypatch.setattr(
        baseline, "FROZEN", {"D": (".", hashlib.sha256(config.read_bytes()).hexdigest())}
    )
    baseline.verify(tmp_path)
    csv.write_text("changed")
    with pytest.raises(ValueError, match="Checksum"):
        baseline.verify(tmp_path)
    config.write_text("{}")
    with pytest.raises(ValueError, match="config"):
        baseline.verify(tmp_path)


@pytest.mark.parametrize(
    "split,full,allowed", [("test", True, False), ("test", False, True), ("train", False, False)]
)
def test_guard_before_loading(tmp_path, split, full, allowed):
    with pytest.raises(ValueError):
        baseline.prepare(tmp_path, split=split, full_cohort=full, allow_test=allowed)


def test_short_prefix_scores_and_resume(tmp_path, monkeypatch):
    folder = tmp_path / baseline.FROZEN["D"][0]
    folder.mkdir()
    (folder / "trials.csv").write_text(
        "partition,primary,trial_id,label,episode_a,episode_b\n"
        "development,True,p,1,a,b\ndevelopment,True,n,0,a,c\ndevelopment,False,x,0,c,b\n"
    )
    (folder / "source_segments.csv").write_text(
        "episode,partition,position,cleaned,normalized\n"
        "a,development,2,Two!,two\na,development,1,One more,one more\n"
        "b,development,1,Yes,yes\nc,development,1,No,no\n"
    )
    trials, scales, prefixes = baseline.prepare(tmp_path, full_cohort=True)
    assert prefixes["a", 5] == prefixes["a", "full"] == ("one more", "two")
    bundle = SimpleNamespace(model_id="toy", revision="1", embedding_dim=2)
    calls = []

    def fake(bundle, episodes, **kwargs):
        calls.append(len(episodes))
        return np.array([[0.0, 1.0] if e == ("no",) else [1.0, 0.0] for e in episodes])

    monkeypatch.setattr(sluar, "embed_utterance_sets", fake)
    vectors, stats = baseline.embed(bundle, prefixes, tmp_path, 2)
    assert calls == [2, 1] and stats["computed_utterances"] == 4
    _, warm = baseline.embed(bundle, prefixes, tmp_path, 1)
    assert warm["cache_misses"] == 0 and calls == [2, 1]
    scores, metrics = baseline.score(trials, scales, prefixes, vectors)
    assert len(scores) == 12 and scores.words_a.eq(3).all() and scores.utterances_b.eq(1).all()
    assert scores.cosine.tolist() == [1.0, 0.0] * 6
    assert metrics.eer.eq(0).all() and metrics.roc_auc.eq(1).all()
