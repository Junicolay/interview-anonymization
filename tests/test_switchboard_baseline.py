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


def test_topic_controls_exclude_both_calls_and_keep_orientation():
    import pandas as pd
    from scripts.diagnose_switchboard_sluar import matched_controls, audit_scores

    # a and b share identity. c and d match topic. e and f are call partners.
    episodes = pd.DataFrame(
        dict(
            episode=list("abcdef"),
            speaker=[1, 1, 2, 3, 4, 5],
            topic=list("xyxyxy"),
            conversation=[1, 2, 3, 4, 1, 2],
        )
    ).set_index("episode", drop=False)
    prefixes = {(key, 5): (key,) for key in episodes.episode}
    vectors = {
        (key,): np.array(v, dtype=np.float32)
        for key, v in zip("abcdef", [[1, 0], [0, 1], [1, 0], [0, 1], [-1, 0], [0, -1]], strict=True)
    }
    assert matched_controls(episodes, prefixes, vectors, 5) == dict(
        directed_pairs=2, speaker_lift=0, topic_lift=1
    )
    trials = pd.DataFrame(
        dict(trial_id=[1, 2], episode_a=["a", "a"], episode_b=["b", "c"], label=[1, 0])
    )
    scores, metrics = baseline.score(trials, [5], prefixes, vectors)
    assert metrics.roc_auc.item() == 0
    audit_scores(trials, episodes, prefixes, vectors, scores)
    with pytest.raises(AssertionError):
        audit_scores(trials, episodes, prefixes, vectors, scores.assign(cosine=1 - scores.cosine))
    with pytest.raises(ValueError, match="speaker"):
        audit_scores(trials.assign(label=1 - trials.label), episodes, prefixes, vectors, scores)


def test_verify_selected_a_accepts_only_pinned_exports(tmp_path, monkeypatch):
    def digest(data):
        return hashlib.sha256(data).hexdigest()

    csv = tmp_path / "trials.csv"
    csv.write_bytes(b"frozen")
    config = tmp_path / "config.json"

    def export(version):
        return json.dumps(
            dict(
                packages={"convokit": version},
                scales=baseline.SCALES,
                manifest_sha256={csv.name: digest(csv.read_bytes())},
            )
        ).encode()

    mac, jed = export("3.0.1"), export("5.0.0")
    monkeypatch.setattr(baseline, "A_CONVOKIT_3", digest(mac))
    monkeypatch.setattr(baseline, "FROZEN", {"A": (".", digest(jed)), "D": ("missing", "")})
    for data in (mac, jed):
        config.write_bytes(data)
        assert baseline.verify(tmp_path, "A")["A"]["config.json"] == digest(data)
    config.write_bytes(export("4.0.0"))
    with pytest.raises(ValueError, match="Unexpected config"):
        baseline.verify(tmp_path, "A")
    config.write_bytes(mac)
    csv.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Checksum"):
        baseline.verify(tmp_path, "A")
