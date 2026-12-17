from types import SimpleNamespace

import numpy as np
import pytest

from src.privacy import experiment
from src.privacy.reference import SCALES, script


def test_prefix_short_and_full():
    assert SCALES == (5, 15, 25, 45, 75, "full")
    assert experiment.prefix(["Hello!", "TWO"], 5) == ["hello", "two"]
    assert len(experiment.prefix(["abc"] * 86, "full")) == 86


def test_both_sides_and_external_metrics(tmp_path, monkeypatch):
    speakers = [
        SimpleNamespace(
            speaker_key=k,
            recording_id=k,
            enrollment_texts=[k + " enroll"] * 75,
            test_texts=[k + " test"] * 86,
        )
        for k in "ab"
    ]
    seen = []

    def fake(bundle, episodes, *args, **kwargs):
        (episode,) = episodes
        seen.append((episode[0], len(episode)))
        v = [1.0, 0.0] if episode[0].startswith("a") else [0.0, 1.0]
        return np.array([v]), None

    monkeypatch.setattr(experiment, "cached_embed_utterance_sets", fake)
    bundle = SimpleNamespace(model_id="fake", revision="fake")
    rows = experiment.evaluate_condition(bundle, speakers, tmp_path)
    assert [n for t, n in seen if t == "a enroll"] == [5, 15, 25, 45, 75, 75]
    assert [n for t, n in seen if t == "b test"] == [5, 15, 25, 45, 75, 86]
    assert all(r["auc"] == 1 and r["eer"] == 0 for r in rows)
    tests = {"a": ["b test"] * 3, "b": ["b test"] * 19}
    rows = experiment.evaluate_condition(
        bundle, speakers, tmp_path, condition="anon", test_by_speaker=tests
    )
    with pytest.raises(ValueError, match="Incompatible"):
        experiment.evaluate_condition(
            bundle, speakers, tmp_path, condition="anon", test_by_speaker=tests, model_id="other"
        )
    with np.load(tmp_path / "anon" / "15.npz") as data:
        assert data["test_counts"].tolist() == [3, 15]
        trials = [
            {"call 1": x, "call 2": y, "label": int(i == j)}
            for i, x in enumerate(np.eye(2))
            for j, y in enumerate([np.eye(2)[1]] * 2)
        ]
        ref = script("evaluate_ldc_sluar")
        labels, scores = ref.eval_cos_sim(trials)
        np.testing.assert_allclose(data["scores"].ravel(), scores)
        np.testing.assert_array_equal(data["labels"].ravel(), labels)
        assert (rows[1]["auc"], rows[1]["eer"]) == ref.auc_eer(labels, scores)
    with pytest.raises(ValueError, match="speakers"):
        experiment.evaluate_condition(
            bundle, speakers, tmp_path, condition="bad", test_by_speaker={}
        )


def test_locked_cohort_and_baseline_without_generation(tmp_path, monkeypatch):
    from dataclasses import replace
    from src.privacy.sluar import SLUAR_MODEL_ID, SLUAR_MODEL_REVISION
    from src.privacy.speaker_verification import build_speaker_partitions
    from src.privacy.finalize import prepare_tests, finish

    manifest = [
        dict(
            recording_id=str(k),
            speaker_id=str(k),
            segments=[dict(segment_id=str(i), asr_text=f"speaker{k} word{i}") for i in range(172)],
        )
        for k in range(30)
    ]
    speakers, _ = build_speaker_partitions(manifest)
    bundle = SimpleNamespace(model_id=SLUAR_MODEL_ID, revision=SLUAR_MODEL_REVISION)

    def embed(bundle, episodes, *args, **kw):
        index = int(episodes[0][0].split()[0][7:])
        return np.eye(30)[[index]], None

    monkeypatch.setattr(experiment, "cached_embed_utterance_sets", embed)
    monkeypatch.setattr("socket.socket.connect", lambda *a: pytest.fail("server contacted"))
    monkeypatch.setattr("src.privacy.generation.launch", lambda *a: pytest.fail("inference"))
    experiment.evaluate_condition(bundle, speakers, tmp_path)
    assert experiment.baseline_cohort(speakers[::-1], tmp_path) == speakers
    baseline = experiment.verify_condition(speakers, tmp_path)
    assert len(baseline[1]) == 180
    assert baseline[1][-1]["test_words"] == 162
    tests, protocol = prepare_tests(speakers, tmp_path)
    assert not tests and protocol["blocks"] == 180
    assert list(finish(speakers, tmp_path, tests, baseline)) == ["Original"]
    with pytest.raises(ValueError):
        experiment.baseline_cohort(
            speakers[:-1] + [replace(speakers[-1], speaker_key="wrong")],
            tmp_path,
        )


def test_notebook_syntax_and_generation_defaults():
    import json
    from src import paths

    notebook = paths.PROJECT_ROOT / "notebooks/14_text_based_speaker_verification_recovered.ipynb"
    defaults = []
    for cell in json.loads(notebook.read_text())["cells"]:
        if cell["cell_type"] == "code":
            source = "".join(cell["source"])
            compile(source, cell["id"], "exec")
            defaults.extend(
                line for line in source.splitlines() if line.startswith("RUN_LLM_GENERATION =")
            )
    assert defaults == ["RUN_LLM_GENERATION = False"]
