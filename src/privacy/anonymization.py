"""Test-only prompt construction and response-cache helpers."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from src.content.anonymization_io import (
    extract_response_content,
    validate_response_rows,
)
from src.privacy.reference import conversion
from src.privacy.speaker_verification import SpeakerPartition


@dataclass(frozen=True)
class PromptSourceBlock:
    """Source utterances covered by one Aggazzotti paraphrase request."""

    speaker_key: str
    block_index: int
    source_test_start_index: int
    source_test_end_index: int
    source_segment_ids: tuple[str, ...]


def build_test_only_prompts(
    partitions: Sequence[SpeakerPartition],
    prompt_script: str | Path,
    *,
    model_name: str,
    segment_size_utts: int = 16,
    context_prev_utts: int = 8,
) -> tuple[list[dict[str, Any]], dict[str, PromptSourceBlock]]:
    """Use Aggazzotti's conservative 16-utterance recipe on test text only.

    Each request covers one block of source utterances. Its custom ID maps the
    response back to that block without assuming output utterance alignment.
    """
    if not partitions:
        raise ValueError("partitions cannot be empty.")
    if segment_size_utts < 1:
        raise ValueError("segment_size_utts must be positive.")
    if context_prev_utts < 0:
        raise ValueError("context_prev_utts cannot be negative.")
    script_path = Path(prompt_script)
    if not script_path.is_file():
        raise FileNotFoundError(f"Aggazzotti prompt builder not found: {script_path}")

    spec = importlib.util.spec_from_file_location(
        "aggazzotti_generate_paraphrase_prompts",
        script_path,
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load prompt builder: {script_path}")
    prompt_builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prompt_builder)

    utterance_data: dict[str, Any] = {}
    source_by_custom_id: dict[str, PromptSourceBlock] = {}
    partition_by_key = {partition.speaker_key: partition for partition in partitions}
    if len(partition_by_key) != len(partitions):
        raise ValueError("speaker_key values must be unique.")

    for partition in partitions:
        enrollment_ids = set(partition.enrollment_ids)
        gap_ids = set(partition.gap_ids)
        test_ids = set(partition.test_ids)
        if (
            len(partition.test_ids) != len(partition.test_texts)
            or enrollment_ids & gap_ids
            or enrollment_ids & test_ids
            or gap_ids & test_ids
            or len(enrollment_ids) != len(partition.enrollment_ids)
            or len(gap_ids) != len(partition.gap_ids)
            or len(test_ids) != len(partition.test_ids)
        ):
            raise ValueError(
                f"Enrollment/test leakage or length mismatch for {partition.speaker_key}."
            )
        if any(not text.strip() for text in partition.test_texts):
            raise ValueError(f"Test text contains an empty utterance for {partition.speaker_key}.")
        utterance_data[partition.speaker_key] = {
            "speaker": {
                "gender": partition.gender,
                "text": list(partition.test_texts),
            }
        }
        for block_index, start_index in enumerate(
            range(0, len(partition.test_ids), segment_size_utts)
        ):
            end_index = min(start_index + segment_size_utts, len(partition.test_ids))
            custom_id = f"{partition.speaker_key}-speaker-{block_index}"
            if custom_id in source_by_custom_id:
                raise ValueError(f"Duplicate anonymization custom_id: {custom_id}")
            source_by_custom_id[custom_id] = PromptSourceBlock(
                speaker_key=partition.speaker_key,
                block_index=block_index,
                source_test_start_index=start_index,
                source_test_end_index=end_index,
                source_segment_ids=tuple(partition.test_ids[start_index:end_index]),
            )

    prompt_rows = prompt_builder.generate_rows(
        utterances=utterance_data,
        model=model_name,
        endpoint_url="/v1/chat/completions",
        system_prompt=prompt_builder.GEMMA_CONSERVATIVE_SYSTEM_PROMPT,
        separator="##",
        skip_empty=True,
        mode="segment",
        segment_by="utterances",
        segment_size_utts=segment_size_utts,
        segment_size_tokens=300,
        context_prev_utts=context_prev_utts,
    )
    prompt_ids = [str(row.get("custom_id", "")) for row in prompt_rows]
    if len(prompt_ids) != len(set(prompt_ids)):
        raise ValueError("Aggazzotti prompt builder generated duplicate custom IDs.")
    if set(prompt_ids) != set(source_by_custom_id):
        raise ValueError("Prompt IDs do not cover the expected test utterances.")

    for prompt in prompt_rows:
        custom_id = str(prompt["custom_id"])
        source_block = source_by_custom_id[custom_id]
        partition = partition_by_key[source_block.speaker_key]
        user_messages = [
            message.get("content", "")
            for message in prompt.get("body", {}).get("messages", [])
            if message.get("role") == "user"
        ]
        if len(user_messages) != 1:
            raise ValueError(f"Expected one user prompt for {custom_id}.")
        user_prompt = str(user_messages[0])
        try:
            context_text = (
                user_prompt.split("### CONTEXT ###", 1)[1]
                .split("### UTTERANCES TO PARAPHRASE ###", 1)[0]
                .strip()
            )
            target_text = (
                user_prompt.split("### UTTERANCES TO PARAPHRASE ###", 1)[1]
                .split("### INSTRUCTIONS ###", 1)[0]
                .strip()
            )
        except IndexError as exc:
            raise ValueError(f"Malformed conservative prompt for {custom_id}.") from exc
        target_texts = tuple(part.strip() for part in target_text.split("##") if part.strip())
        expected_texts = tuple(
            partition.test_texts[
                source_block.source_test_start_index : source_block.source_test_end_index
            ]
        )
        if target_texts != expected_texts:
            raise ValueError(f"Prompt target is not the expected test block: {custom_id}")
        expected_context = prompt_builder.format_context_text(
            list(
                partition.test_texts[
                    max(
                        0,
                        source_block.source_test_start_index - context_prev_utts,
                    ) : source_block.source_test_start_index
                ]
            ),
            prompt_builder.to_gender_word(partition.gender),
        ).strip()
        if context_text != expected_context:
            raise ValueError(f"Prompt context is not test-only: {custom_id}")

    return prompt_rows, source_by_custom_id


def reconstruct_test_only_outputs(
    response_text_by_id: Mapping[str, str],
    prompt_sources: Mapping[str, PromptSourceBlock],
    partitions: Sequence[SpeakerPartition],
    *,
    separator: str = "##",
) -> tuple[dict[str, tuple[str, ...]], list[dict[str, Any]]]:
    """Rebuild chronological anonymized utterances and retain block provenance."""
    if not response_text_by_id:
        raise ValueError("response_text_by_id cannot be empty.")
    if set(response_text_by_id) != set(prompt_sources):
        raise ValueError("Response IDs do not match the test-only prompt blocks.")
    if not partitions:
        raise ValueError("partitions cannot be empty.")

    partition_by_key = {partition.speaker_key: partition for partition in partitions}
    if len(partition_by_key) != len(partitions):
        raise ValueError("speaker_key values must be unique.")
    blocks_by_speaker: dict[str, list[tuple[str, PromptSourceBlock]]] = {
        speaker_key: [] for speaker_key in partition_by_key
    }
    for custom_id, source_block in prompt_sources.items():
        if source_block.speaker_key not in blocks_by_speaker:
            raise ValueError(f"Prompt refers to unknown speaker: {custom_id}")
        blocks_by_speaker[source_block.speaker_key].append((custom_id, source_block))

    utterances_by_speaker: dict[str, tuple[str, ...]] = {}
    provenance_rows: list[dict[str, Any]] = []
    for speaker_key, partition in partition_by_key.items():
        blocks = sorted(blocks_by_speaker[speaker_key], key=lambda item: item[1].block_index)
        cursor = 0
        reconstructed: list[str] = []
        for expected_block_index, (custom_id, source_block) in enumerate(blocks):
            if (
                source_block.block_index != expected_block_index
                or source_block.source_test_start_index != cursor
                or source_block.source_test_end_index <= cursor
                or source_block.source_segment_ids
                != tuple(
                    partition.test_ids[
                        source_block.source_test_start_index : source_block.source_test_end_index
                    ]
                )
            ):
                raise ValueError(f"Invalid or incomplete source-block mapping for {custom_id}.")
            response_text = response_text_by_id[custom_id]
            if not isinstance(response_text, str) or not response_text.strip():
                raise ValueError(f"Empty anonymization response for {custom_id}.")
            cleaned = conversion.clean_utterance(response_text)
            parts = conversion.split_paraphrase_content(cleaned, separator)
            # The conversion script emits a placeholder for an empty block.
            output_utterances = [conversion.normalize_text(t) for t in parts] or [""]
            for output_text in output_utterances:
                provenance_rows.append(
                    {
                        "speaker_key": speaker_key,
                        "custom_id": custom_id,
                        "block_index": source_block.block_index,
                        "output_utterance_index": len(reconstructed),
                        "source_test_start_index": source_block.source_test_start_index,
                        "source_test_end_index": source_block.source_test_end_index,
                    }
                )
                reconstructed.append(output_text)
            cursor = source_block.source_test_end_index

        if cursor != len(partition.test_ids):
            raise ValueError(f"Prompt blocks do not cover the full test pool for {speaker_key}.")
        utterances_by_speaker[speaker_key] = tuple(reconstructed)

    return utterances_by_speaker, provenance_rows


def stable_fingerprint(payload: Mapping[str, Any]) -> str:
    """Return a deterministic SHA-256 fingerprint for cache inputs."""
    serialized = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def speaker_response_cache_path(
    cache_root: str | Path,
    model_key: str,
    speaker_key: str,
    fingerprint: str,
) -> Path:
    """Build a cache path without using real speaker names in the filename."""
    safe_parts = (model_key, speaker_key, fingerprint)
    if any(not re.fullmatch(r"[A-Za-z0-9_-]+", part) for part in safe_parts):
        raise ValueError("Cache path components contain unsupported characters.")
    return Path(cache_root) / model_key / speaker_key / f"{fingerprint}.jsonl"


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read non-empty JSONL rows with line-numbered parse errors."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"JSONL file not found: {path}")
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as input_file:
        for line_number, line in enumerate(input_file, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_number} of {path}.") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Expected an object on line {line_number} of {path}.")
            rows.append(row)
    if not rows:
        raise ValueError(f"No records found in {path}.")
    return rows


def write_jsonl(path: str | Path, rows: Sequence[Mapping[str, Any]]) -> Path:
    """Write JSONL rows atomically to a local cache path."""
    path = Path(path)
    if not rows:
        raise ValueError("Cannot write an empty JSONL cache.")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as output_file:
        for row in rows:
            output_file.write(json.dumps(dict(row), ensure_ascii=False, sort_keys=True) + "\n")
    temporary_path.replace(path)
    return path


def validate_cached_responses(
    response_rows: Sequence[Mapping[str, Any]],
    expected_custom_ids: Sequence[str],
) -> dict[str, str]:
    """Validate a response set and map custom IDs to generated text."""
    expected = set(expected_custom_ids)
    actual_ids = [str(row.get("custom_id", "")) for row in response_rows]
    if len(actual_ids) != len(set(actual_ids)):
        raise ValueError("Response rows contain duplicate custom IDs.")
    if set(actual_ids) != expected:
        missing = sorted(expected - set(actual_ids))
        extra = sorted(set(actual_ids) - expected)
        raise ValueError(
            f"Response custom IDs do not match prompts; missing={missing[:5]}, extra={extra[:5]}."
        )
    rows = [dict(row) for row in response_rows]
    validate_response_rows(rows)
    for row in rows:
        choice = row["response"]["body"]["choices"][0]
        if choice.get("finish_reason") == "length":
            raise ValueError(f"Truncated response: {row['custom_id']}")
    texts = {
        str(row["custom_id"]): extract_response_content(row, index)
        for index, row in enumerate(rows)
    }
    if any(not text for text in texts.values()):
        raise ValueError("Anonymization returned an empty text response.")
    return texts
