"""Within-recording text-based speaker verification protocol and metrics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from src.privacy.reference import conversion


@dataclass(frozen=True)
class SpeakerPartition:
    """Disjoint enrollment and test utterances for one MonoTED speaker."""

    speaker_key: str
    speaker_id: str
    recording_id: str
    gender: str | None
    enrollment_ids: tuple[str, ...]
    enrollment_texts: tuple[str, ...]
    gap_ids: tuple[str, ...]
    test_ids: tuple[str, ...]
    test_texts: tuple[str, ...]


def build_speaker_partitions(
    manifest_rows: Sequence[Mapping[str, Any]],
    *,
    enrollment_size: int = 75,
    gap_size: int = 16,
    min_test_size: int = 75,
) -> tuple[list[SpeakerPartition], list[dict[str, Any]]]:
    """Build ordered splits and a per-recording eligibility report."""
    if enrollment_size < 1:
        raise ValueError("enrollment_size must be positive.")
    if gap_size < 0:
        raise ValueError("gap_size cannot be negative.")
    if min_test_size < 1:
        raise ValueError("min_test_size must be positive.")
    if not manifest_rows:
        raise ValueError("manifest_rows cannot be empty.")

    rows_by_recording: dict[str, Mapping[str, Any]] = {}
    recordings_by_speaker: dict[str, set[str]] = {}
    for row in manifest_rows:
        recording_id = str(row.get("recording_id", "")).strip()
        speaker_id = str(row.get("speaker_id", "")).strip()
        if not recording_id or not speaker_id:
            raise ValueError("Every manifest row must have recording_id and speaker_id.")
        if recording_id in rows_by_recording:
            raise ValueError(f"Duplicate recording_id in manifest: {recording_id}")
        rows_by_recording[recording_id] = row
        recordings_by_speaker.setdefault(speaker_id, set()).add(recording_id)

    repeated_speakers = {
        speaker_id: recording_ids
        for speaker_id, recording_ids in recordings_by_speaker.items()
        if len(recording_ids) > 1
    }
    if repeated_speakers:
        raise ValueError(
            "This protocol expects one recording per MonoTED speaker; "
            f"found repeated speakers: {sorted(repeated_speakers)[:5]}"
        )

    eligible: list[SpeakerPartition] = []
    report: list[dict[str, Any]] = []
    split_start = enrollment_size + gap_size

    for speaker_number, recording_id in enumerate(sorted(rows_by_recording), start=1):
        row = rows_by_recording[recording_id]
        speaker_id = str(row["speaker_id"]).strip()
        raw_segments = row.get("segments")
        if not isinstance(raw_segments, list):
            raise ValueError(f"Manifest segments must be a list: {recording_id}")

        segment_ids: list[str] = []
        texts: list[str] = []
        seen_segment_ids: set[str] = set()
        previous_start = float("-inf")
        for segment in raw_segments:
            if not isinstance(segment, Mapping):
                raise ValueError(f"Invalid segment in recording {recording_id}")
            start = float(segment.get("start_seconds", previous_start))
            if start < previous_start:
                raise ValueError(f"Unordered segments in {recording_id}")
            previous_start = start
            text = (segment.get("asr_text") or "").strip()
            if not text:
                continue
            segment_id = str(segment.get("segment_id", "")).strip()
            if not segment_id:
                raise ValueError(f"Segment without an ID in recording {recording_id}")
            if segment_id in seen_segment_ids:
                raise ValueError(f"Duplicate segment_id in recording {recording_id}")
            seen_segment_ids.add(segment_id)
            segment_ids.append(segment_id)
            # whisper_transcribe.build_utts_dict preserves normalized empty slots.
            texts.append(conversion.normalize_text(text))

        enrollment_ids = tuple(segment_ids[:enrollment_size])
        enrollment_texts = tuple(texts[:enrollment_size])
        gap_ids = tuple(segment_ids[enrollment_size:split_start])
        test_ids = tuple(segment_ids[split_start:])
        test_texts = tuple(texts[split_start:])
        total_words = sum(len(text.split()) for text in texts)
        enrollment_words = sum(len(text.split()) for text in enrollment_texts)
        gap_words = sum(len(text.split()) for text in texts[enrollment_size:split_start])
        test_words = sum(len(text.split()) for text in test_texts)

        if len(enrollment_ids) < enrollment_size:
            exclusion_reason = "insufficient_enrollment"
        elif len(test_ids) < min_test_size:
            exclusion_reason = "insufficient_test_pool"
        else:
            exclusion_reason = None

        speaker_key = f"spk_{speaker_number:04d}"
        report.append(
            {
                "speaker_key": speaker_key,
                "recording_id": recording_id,
                "utterance_count": len(segment_ids),
                "word_count": total_words,
                "enrollment_utterances": len(enrollment_ids),
                "enrollment_words": enrollment_words,
                "gap_utterances": len(gap_ids),
                "gap_words": gap_words,
                "test_utterances": len(test_ids),
                "test_words": test_words,
                "eligible": exclusion_reason is None,
                "exclusion_reason": exclusion_reason,
            }
        )
        if exclusion_reason is not None:
            continue

        metadata = row.get("metadata") or {}
        gender_value = metadata.get("Gender") if isinstance(metadata, Mapping) else None
        gender = str(gender_value).strip().lower() if gender_value else None
        if gender not in {"f", "m"}:
            gender = None
        eligible.append(
            SpeakerPartition(
                speaker_key=speaker_key,
                speaker_id=speaker_id,
                recording_id=recording_id,
                gender=gender,
                enrollment_ids=enrollment_ids,
                enrollment_texts=enrollment_texts,
                gap_ids=gap_ids,
                test_ids=test_ids,
                test_texts=test_texts,
            )
        )

    if not eligible:
        raise ValueError("No speakers meet the requested enrollment, gap and test sizes.")
    return eligible, report
