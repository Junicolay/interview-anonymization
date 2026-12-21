import pandas as pd

from scripts.run_multited_cross_recording_baseline import (
    clean_units,
    make_balanced_trials,
)


def _record(speaker, index, words):
    return {
        "record_id": f"{speaker}-{index}",
        "speaker": speaker,
        "topic_domain": "civic_public_policy",
        "topic_fine": f"topic-{speaker}-{index}",
        "full_words": words,
        "word_counts_by_scale": {
            "5": words // 20,
            "15": words // 7,
            "25": words // 4,
            "45": words * 3 // 5,
            "75": words * 9 // 10,
            "full": words,
        },
    }


def test_trial_manifest_is_balanced_and_has_equal_episode_exposure():
    records = [
        _record(speaker, index, 700 + index * 31 + speaker_index * 17)
        for speaker_index, speaker in enumerate(("A", "B", "C", "D"))
        for index in range(3)
    ]

    trials = make_balanced_trials(records)

    assert trials.label.value_counts().to_dict() == {0: 12, 1: 12}
    for label in (0, 1):
        subset = trials[trials.label.eq(label)]
        exposure = pd.concat([subset.recording_a, subset.recording_b]).value_counts()
        assert exposure.nunique() == 1
        assert exposure.iloc[0] == 2
    positives = trials[trials.label.eq(1)]
    negatives = trials[trials.label.eq(0)]
    assert positives.speaker_a.eq(positives.speaker_b).all()
    assert negatives.speaker_a.ne(negatives.speaker_b).all()
    assert negatives.recording_a.ne(negatives.recording_b).all()
    assert set(positives.coarse_topic_pair) == set(negatives.coarse_topic_pair)


def test_clean_units_trims_opening_and_redacts_speaker_names():
    segments = [
        {"start": 0.0, "text": "Bill Clinton welcomes everyone to the event."},
        {
            "start": 30.1,
            "text": "President Bill Clinton. Today we discuss peace and public service.",
        },
        {"start": 45.0, "text": "Our next speaker is Bill Clinton, and the talk starts now."},
    ]

    units = clean_units(segments, "Bill Clinton")

    assert units == ("Today we discuss peace and public service.",)


def test_language_requires_unprompted_detection(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    import pytest

    from scripts import run_multited_cross_recording_baseline as pilot

    monkeypatch.setattr(pilot, "TRANSCRIPT_CACHE", tmp_path)
    row = SimpleNamespace(page_id=123, original_media_url="https://example.org/speech")
    path = tmp_path / "language-123.json"
    with pytest.raises(FileNotFoundError):
        pilot.read_language(row)
    check = dict(
        source_url=row.original_media_url,
        model=pilot.ASR_MODEL,
        start=pilot.OPENING_TRIM_SECONDS,
        language="en",
        language_probability=0.93,
    )
    path.write_text(json.dumps(check))
    assert pilot.read_language(row) == check
    for change in ({"language": "fr"}, {"language_probability": 0.79}, {"source_url": "other"}):
        path.write_text(json.dumps(check | change))
        with pytest.raises(ValueError, match="English verification"):
            pilot.read_language(row)


def test_frozen_metadata_and_candidates_are_verified(tmp_path, monkeypatch):
    import json

    import pytest

    from scripts import run_multited_cross_recording_baseline as pilot

    monkeypatch.setattr(pilot, "PROTOCOL_DIR", tmp_path)
    candidates = tmp_path / "candidates.csv"
    monkeypatch.setattr(pilot, "CANDIDATE_CSV", candidates)
    candidates.write_text("id\n1\n")
    records = tmp_path / "frozen_records.jsonl"
    records.write_text("{}\n")
    trials = tmp_path / "frozen_trials.csv"
    trials.write_text("label\n1\n")
    manifest = dict(
        status="FROZEN_BEFORE_ATTACKER_EVALUATION",
        candidate_manifest_sha256=pilot.sha256_file(candidates),
        trials_sha256=pilot.sha256_file(trials),
        frozen_records_sha256=pilot.sha256_file(records),
    )
    manifest["protocol_sha256"] = pilot.sha256_json(manifest)
    path = tmp_path / "protocol.json"
    path.write_text(json.dumps(manifest))
    assert pilot.load_frozen()[1].label.tolist() == [1]
    candidates.write_text("id\n2\n")
    with pytest.raises(ValueError, match="Candidate manifest"):
        pilot.load_frozen()
    path.write_text(json.dumps(manifest | {"speaker_count": 99}))
    with pytest.raises(ValueError, match="Protocol hash"):
        pilot.load_frozen()


def test_one_short_recording_blocks_freeze(tmp_path, monkeypatch):
    import pytest

    from scripts import run_multited_cross_recording_baseline as pilot

    monkeypatch.setattr(pilot, "PROTOCOL_DIR", tmp_path / "protocol")
    inventory = pd.DataFrame(
        dict(
            page_id=range(12),
            length_ok=[False] + [True] * 11,
            language_ok=True,
            duration_ok=True,
            eligible=[False] + [True] * 11,
        )
    )
    monkeypatch.setattr(pilot, "audit_inventory", lambda: inventory)
    with pytest.raises(ValueError, match="All 12 talks"):
        pilot.freeze_protocol()
    assert not pilot.PROTOCOL_DIR.exists()
