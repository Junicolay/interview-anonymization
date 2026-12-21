import numpy as np

from scripts.run_monoted_within_recording_pilot import (
    build_trials,
    joint_speaker_bootstrap,
    make_segments,
    prepare_units,
)


def test_prepare_units_masks_name_and_omits_opening_sentences():
    transcript = (
        "Ada Example introduces the talk. My name is Ada Example. "
        "This is the first retained sentence. This is the second retained sentence."
    )
    units = prepare_units(transcript, "Ada Example")
    assert len(units) == 2
    assert all("Ada Example" not in unit for unit in units)
    assert units[0].startswith("This is the first retained sentence")


def test_segments_are_nonoverlapping_and_scale_is_exact():
    units = tuple(f"utterance number {i}" for i in range(12))
    left, right = make_segments(units, 5)
    assert len(left) == len(right) == 5
    assert set(left).isdisjoint(right)
    assert left + right == units[:10]
    full_left, full_right = make_segments(units, "full")
    assert full_left + full_right == units
    assert set(full_left).isdisjoint(full_right)


def test_trials_balance_classes_speaker_labels_and_endpoint_exposure():
    entries = [
        {
            "recording_id": f"talk-{i}",
            "speaker": f"speaker-{i}",
            "episode_a": f"talk-{i}::A",
            "episode_b": f"talk-{i}::B",
            "words_a": 80 + i * 7,
            "words_b": 90 + i * 6,
            "utterances_a": 5,
            "utterances_b": 5,
        }
        for i in range(8)
    ]
    trials = build_trials(entries)
    assert trials.label.value_counts().to_dict() == {1: 8, 0: 8}
    positive = trials[trials.label.eq(1)]
    negative = trials[trials.label.eq(0)]
    assert positive.speaker_a.eq(positive.speaker_b).all()
    assert negative.speaker_a.ne(negative.speaker_b).all()
    assert set(positive.episode_a) == set(negative.episode_a)
    assert set(positive.episode_b) == set(negative.episode_b)


def test_joint_bootstrap_resamples_shared_speakers_across_scales():
    entries = [
        {
            "recording_id": f"talk-{i}",
            "speaker": f"speaker-{i}",
            "episode_a": f"talk-{i}::A",
            "episode_b": f"talk-{i}::B",
            "words_a": 80 + i * 7,
            "words_b": 90 + i * 6,
            "utterances_a": 5,
            "utterances_b": 5,
        }
        for i in range(8)
    ]
    trials = build_trials(entries).assign(score=np.linspace(0, 1, 16))
    samples = joint_speaker_bootstrap([trials, trials], draws=100)
    assert samples.shape == (100, 2)
    assert (samples[:, 0] == samples[:, 1]).all()
