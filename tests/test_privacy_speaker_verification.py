import pytest

from src.privacy.speaker_verification import build_speaker_partitions


def make_manifest_row(recording_id, speaker_id, count):
    return {
        "recording_id": recording_id,
        "speaker_id": speaker_id,
        "metadata": {"Gender": "F"},
        "segments": [
            {
                "segment_id": f"{recording_id}:utt{index:04d}",
                "asr_text": f"word{index} sample",
            }
            for index in range(count)
        ],
    }


def test_build_speaker_partitions_uses_first_enrollment_gap_and_remaining_test():
    rows = [
        make_manifest_row("Talk_A", "Speaker A", 8),
        make_manifest_row("Talk_B", "Speaker B", 5),
    ]

    partitions, report = build_speaker_partitions(
        rows,
        enrollment_size=3,
        gap_size=2,
        min_test_size=3,
    )

    assert len(partitions) == 1
    partition = partitions[0]
    assert partition.enrollment_ids == (
        "Talk_A:utt0000",
        "Talk_A:utt0001",
        "Talk_A:utt0002",
    )
    assert partition.gap_ids == ("Talk_A:utt0003", "Talk_A:utt0004")
    assert partition.test_ids == (
        "Talk_A:utt0005",
        "Talk_A:utt0006",
        "Talk_A:utt0007",
    )
    assert report[1]["exclusion_reason"] == "insufficient_test_pool"


def test_build_speaker_partitions_rejects_repeated_speakers():
    with pytest.raises(ValueError, match="one recording per MonoTED speaker"):
        build_speaker_partitions(
            [
                make_manifest_row("Talk_A", "Speaker A", 8),
                make_manifest_row("Talk_B", "Speaker A", 8),
            ],
            enrollment_size=3,
            gap_size=2,
            min_test_size=3,
        )


def test_whisper_normalization_and_chronology():
    row = make_manifest_row("talk", "a", 4)
    for i, segment in enumerate(row["segments"]):
        segment["start_seconds"] = i
        segment["asr_text"] = "It’s A—TEST!"
    speakers, _ = build_speaker_partitions([row], enrollment_size=1, gap_size=1, min_test_size=2)
    assert speakers[0].test_texts == ("it's a test",) * 2
    row["segments"].reverse()
    with pytest.raises(ValueError, match="Unordered"):
        build_speaker_partitions([row], enrollment_size=1, min_test_size=1)
