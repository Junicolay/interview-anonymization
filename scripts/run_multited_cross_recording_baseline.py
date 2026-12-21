"""CPU-only MultiTED cross-recording speaker verification baseline."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import re
import resource
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from urllib.parse import urlsplit, urlunsplit

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score, roc_curve

from src.content.transcript import clean_transcript, split_into_utterances
from src.paths import DATA_DIR, PROJECT_ROOT, RESULTS_DIR
from src.privacy import sluar, sluar_prefixes, styledistance as sd

SCALES = (5, 15, 25, 45, 75, "full")
SEED = 42
BOOTSTRAP_DRAWS = 5000
MIN_LANGUAGE_PROBABILITY = 0.80
MIN_UTTERANCES = 75
OPENING_TRIM_SECONDS = 30.0
ASR_MODEL = "base"
ASR_LANGUAGE = "en"
ASR_COMPUTE_TYPE = "int8"
ASR_CPU_THREADS = 4

CANDIDATE_CSV = PROJECT_ROOT / "reports" / "multited_open_speech_candidates.csv"
MAPPING_AUDIT_CSV = PROJECT_ROOT / "reports" / "monoted_speaker_file_mapping_audit.csv"
EXPERIMENT_ROOT = RESULTS_DIR / "multited_cross_recording"
TRANSCRIPT_CACHE = DATA_DIR / "cache" / "multited_cross_recording" / "asr"
PROTOCOL_DIR = EXPERIMENT_ROOT / "protocol_frozen"

NAME_ALIASES = {
    "Bill Clinton": (
        r"\bWilliam Jefferson Clinton\b",
        r"\bPresident Bill Clinton\b",
        r"\bBill Clinton\b",
        r"\bPresident Clinton\b",
        r"\bMr\. Clinton\b",
        r"\bClinton\b",
    ),
    "Jimmy Carter": (
        r"\bPresident Jimmy Carter\b",
        r"\bJimmy Carter\b",
        r"\bPresident Carter\b",
        r"\bMr\. Carter\b",
        r"\bCarter\b",
    ),
    "Michelle Obama": (
        r"\bFirst Lady Michelle Obama\b",
        r"\bMichelle Obama\b",
        r"\bMrs\. Obama\b",
        r"\bMs\. Obama\b",
        r"\bObama\b",
    ),
    "Larry Lessig": (
        r"\bLawrence Lessig\b",
        r"\bLarry Lessig\b",
        r"\bProfessor Lessig\b",
        r"\bLessig\b",
    ),
}

INTRO_RE = re.compile(
    r"^\s*(?:please welcome|welcome to the stage|our next speaker is|"
    r"introducing|joining us today is)\b",
    flags=re.IGNORECASE,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(value) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        json.dump(value, stream, ensure_ascii=False)
        temp_path = Path(stream.name)
    temp_path.replace(path)


def read_candidates() -> pd.DataFrame:
    if not CANDIDATE_CSV.is_file() or not MAPPING_AUDIT_CSV.is_file():
        raise FileNotFoundError("Required candidate manifest or MonoTED mapping audit is missing")
    candidates = pd.read_csv(CANDIDATE_CSV).fillna("")
    audit = pd.read_csv(MAPPING_AUDIT_CSV).fillna("")
    required = {
        "matched_monoTED_speaker",
        "matched_monoTED_recording_id",
        "page_id",
        "page_title",
        "commons_url",
        "original_media_url",
        "duration_seconds",
        "event_date",
        "topic_domain",
        "topic_fine",
        "license_short_name",
        "license_url",
        "rights_status",
        "source_rights_verified",
        "include_for_pilot",
    }
    if required - set(candidates.columns):
        raise ValueError(
            f"Candidate manifest is missing columns: {sorted(required - set(candidates.columns))}"
        )
    selected = candidates[
        candidates.include_for_pilot.astype(str).str.lower().isin({"true", "1"})
    ].copy()
    if len(selected) != 12 or selected.page_id.astype(str).duplicated().any():
        raise ValueError("The frozen discovery subset must contain 12 unique source pages")
    if selected["matched_monoTED_speaker"].nunique() != 4:
        raise ValueError("The current verified pilot cohort must contain exactly four speakers")
    if not selected.groupby("matched_monoTED_speaker").size().eq(3).all():
        raise ValueError("Each pilot speaker must have exactly three independent candidate talks")
    if not selected.source_rights_verified.astype(str).str.len().gt(0).all():
        raise ValueError("Every included source needs a recorded rights review")
    if not set(selected.license_short_name).issubset({"Public domain", "CC BY 3.0"}):
        raise ValueError("The pilot includes a source outside the reviewed PD/CC BY 3.0 licenses")

    identity = audit.set_index("file_id")
    for row in selected.itertuples(index=False):
        recording_id = row.matched_monoTED_recording_id
        if recording_id not in identity.index:
            raise ValueError(f"MonoTED filename mapping is missing: {recording_id}")
        source_speaker = identity.loc[recording_id, "speaker_from_filename_slug"]
        if source_speaker != row.matched_monoTED_speaker:
            raise ValueError(f"Speaker mapping mismatch for {recording_id}")
        if not str(row.license_short_name).strip() or not str(row.rights_status).strip():
            raise ValueError(f"Source rights are unresolved for Commons page {row.page_id}")
    return selected.sort_values(["matched_monoTED_speaker", "event_date", "page_id"])


def clean_units(segments, speaker: str) -> tuple[str, ...]:
    aliases = NAME_ALIASES.get(speaker)
    if not aliases:
        raise ValueError(f"No explicit-name redaction patterns are defined for {speaker}")
    raw_text = " ".join(
        str(segment["text"]).strip()
        for segment in segments
        if float(segment["start"]) >= OPENING_TRIM_SECONDS
    )
    for alias in aliases:
        raw_text = re.sub(alias, " ", raw_text, flags=re.IGNORECASE)
    text = clean_transcript(raw_text, min_words=3)
    units = split_into_utterances(text, min_words=3)

    cleaned = []
    for unit in units:
        if INTRO_RE.search(unit):
            continue
        words = unit.split()
        if len(words) > 80:
            cleaned.extend(
                " ".join(words[index : index + 80]) for index in range(0, len(words), 80)
            )
        else:
            cleaned.append(unit)
    if any(re.search(alias, unit, flags=re.IGNORECASE) for alias in aliases for unit in cleaned):
        raise ValueError(f"Explicit speaker name remains after redaction for {speaker}")
    return tuple(unit for unit in cleaned if len(unit.split()) >= 3)


def direct_media_url(url: str) -> str:
    parts = urlsplit(url)
    return urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))


def asr_cache_path(page_id) -> Path:
    return TRANSCRIPT_CACHE / f"commons-{page_id}.json"


def validate_cached_transcript(path: Path, source_url: str) -> dict | None:
    if not path.is_file():
        return None
    with path.open(encoding="utf-8") as stream:
        value = json.load(stream)
    expected = {
        "source_url": source_url,
        "model": ASR_MODEL,
        "language_requested": ASR_LANGUAGE,
        "compute_type": ASR_COMPUTE_TYPE,
    }
    if any(value.get(key) != expected_value for key, expected_value in expected.items()):
        raise ValueError(f"ASR cache identity mismatch: {path}")
    return value


def transcribe_candidates() -> Path:
    from faster_whisper import WhisperModel
    from faster_whisper.audio import decode_audio

    candidates = read_candidates()
    candidate_hash = sha256_file(CANDIDATE_CSV)
    TRANSCRIPT_CACHE.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    model = WhisperModel(
        ASR_MODEL,
        device="cpu",
        compute_type=ASR_COMPUTE_TYPE,
        cpu_threads=ASR_CPU_THREADS,
        num_workers=1,
    )
    for row in candidates.itertuples(index=False):
        source_url = direct_media_url(row.original_media_url)
        cache_path = asr_cache_path(row.page_id)
        cached = validate_cached_transcript(cache_path, source_url)
        check_path = TRANSCRIPT_CACHE / f"language-{row.page_id}.json"
        if cached is None or not check_path.exists():
            print(f"Reading {row.page_id}: {row.page_title}", flush=True)
            item_started = perf_counter()
            audio = decode_audio(source_url)
            if not check_path.exists():
                start = int(OPENING_TRIM_SECONDS * 16000)
                sample = audio[start : start + 30 * 16000]
                if len(sample) != 30 * 16000:
                    raise ValueError(f"Short language sample for {row.page_id}")
                language, probability, _ = model.detect_language(audio=sample)
                atomic_json(
                    check_path,
                    dict(
                        source_url=source_url,
                        model=ASR_MODEL,
                        start=OPENING_TRIM_SECONDS,
                        language=language,
                        language_probability=float(probability),
                    ),
                )
                del sample
        if cached is None:
            segment_iter, info = model.transcribe(
                audio,
                language=ASR_LANGUAGE,
                beam_size=5,
                condition_on_previous_text=False,
            )
            segments = [
                {
                    "start": float(segment.start),
                    "end": float(segment.end),
                    "text": segment.text,
                    "avg_logprob": float(segment.avg_logprob),
                    "no_speech_prob": float(segment.no_speech_prob),
                }
                for segment in segment_iter
            ]
            cached = {
                "page_id": str(row.page_id),
                "source_url": source_url,
                "model": ASR_MODEL,
                "language_requested": ASR_LANGUAGE,
                "language": info.language,
                "language_probability": float(info.language_probability),
                "duration_seconds": float(info.duration),
                "compute_type": ASR_COMPUTE_TYPE,
                "cpu_threads": ASR_CPU_THREADS,
                "elapsed_seconds": perf_counter() - item_started,
                "segments": segments,
                "candidate_manifest_sha256": candidate_hash,
            }
            atomic_json(cache_path, cached)
    inventory_frame = audit_inventory()
    output = EXPERIMENT_ROOT / "transcription_inventory.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    inventory_frame.to_csv(output, index=False)
    elapsed = perf_counter() - started
    print("\nTranscript inventory (no transcript text is emitted):", flush=True)
    print(
        inventory_frame[
            [
                "speaker",
                "page_id",
                "language",
                "language_probability",
                "utterances_after_cleaning",
                "words_after_cleaning",
                "eligible_by_predeclared_minimum",
                "transcription_seconds",
            ]
        ].to_string(index=False),
        flush=True,
    )
    print(f"Total transcription wall time: {elapsed:.1f} seconds", flush=True)
    return output


def language_observation(row):
    path = TRANSCRIPT_CACHE / f"language-{row.page_id}.json"
    check = json.loads(path.read_text())
    if (
        check["source_url"] != direct_media_url(row.original_media_url)
        or check["model"] != ASR_MODEL
        or check["start"] != OPENING_TRIM_SECONDS
        or not 0 <= check["language_probability"] <= 1
    ):
        raise ValueError(f"English verification cache mismatch for {row.page_id}")
    return check


def read_language(row):
    check = language_observation(row)
    if check["language"] != "en" or check["language_probability"] < MIN_LANGUAGE_PROBABILITY:
        raise ValueError(f"English verification failed for {row.page_id}")
    return check


def load_transcript(row) -> dict:
    source_url = direct_media_url(row.original_media_url)
    cached = validate_cached_transcript(asr_cache_path(row.page_id), source_url)
    if cached is None:
        raise FileNotFoundError(f"Transcription cache missing for Commons page {row.page_id}")
    cached.update(read_language(row))
    if abs(cached["duration_seconds"] - float(row.duration_seconds)) > max(
        15.0, float(row.duration_seconds) * 0.03
    ):
        raise ValueError(f"Source duration mismatch for Commons page {row.page_id}")
    return cached


def relative_log_gap(left: int, right: int) -> float:
    return abs(math.log(max(left, 1)) - math.log(max(right, 1)))


def topic_pair(left: str, right: str) -> str:
    return "|".join(sorted((left, right)))


def count_words(units) -> int:
    return sum(len(unit.split()) for unit in units)


def shingle_similarity(left: list[str], right: list[str], width: int = 5) -> float:
    def shingles(words):
        return {
            tuple(words[index : index + width]) for index in range(max(1, len(words) - width + 1))
        }

    left_set = shingles(left)
    right_set = shingles(right)
    union = left_set | right_set
    return len(left_set & right_set) / len(union) if union else 1.0


def make_balanced_trials(records: list[dict]) -> pd.DataFrame:
    speakers = sorted({record["speaker"] for record in records})
    groups = {
        speaker: sorted(
            [record for record in records if record["speaker"] == speaker],
            key=lambda record: record["record_id"],
        )
        for speaker in speakers
    }
    if len(speakers) != 4 or any(len(group) != 3 for group in groups.values()):
        raise ValueError("The frozen design requires three external recordings per speaker")
    domains = {record["topic_domain"] for record in records}
    if len(domains) != 1:
        raise ValueError("All trial endpoints must share the predeclared coarse topic domain")

    positive = []
    for speaker, group in groups.items():
        for left, right in itertools.combinations(group, 2):
            if left["record_id"] == right["record_id"]:
                raise ValueError("Positive trial reuses a recording")
            positive.append((left, right))
    positive_gaps_by_scale = {
        str(scale): [
            relative_log_gap(
                left["word_counts_by_scale"][str(scale)],
                right["word_counts_by_scale"][str(scale)],
            )
            for left, right in positive
        ]
        for scale in SCALES
    }

    # Omit each recording once across its three opponent-speaker matchings.
    omitted = {}
    for speaker in speakers:
        opponents = [other for other in speakers if other != speaker]
        omitted[speaker] = {other: index for index, other in enumerate(opponents)}

    negatives = []
    for left_speaker, right_speaker in itertools.combinations(speakers, 2):
        left_group = groups[left_speaker]
        right_group = groups[right_speaker]
        left_omitted = omitted[left_speaker][right_speaker]
        right_omitted = omitted[right_speaker][left_speaker]
        left_active = [index for index in range(3) if index != left_omitted]
        right_active = [index for index in range(3) if index != right_omitted]
        choices = []
        for permutation in itertools.permutations(right_active):
            edges = [
                (left_group[left_index], right_group[right_index])
                for left_index, right_index in zip(left_active, permutation, strict=True)
            ]
            cost = sum(
                np.mean(
                    [
                        min(
                            abs(
                                relative_log_gap(
                                    a["word_counts_by_scale"][scale],
                                    b["word_counts_by_scale"][scale],
                                )
                                - positive_gap
                            )
                            for positive_gap in positive_gaps_by_scale[scale]
                        )
                        for scale in map(str, SCALES)
                    ]
                )
                for a, b in edges
            )
            choices.append((cost, tuple(permutation), edges))
        _, _, selected_edges = min(choices, key=lambda item: (item[0], item[1]))
        negatives.extend(selected_edges)

    rows = []
    for label, pairs in ((1, positive), (0, negatives)):
        for left, right in pairs:
            if left["record_id"] == right["record_id"]:
                raise ValueError("A trial must use distinct recordings")
            if (left["speaker"] == right["speaker"]) != (label == 1):
                raise ValueError("Trial label does not match speaker identity")
            rows.append(
                {
                    "trial_id": f"{'pos' if label else 'neg'}-{left['record_id']}-{right['record_id']}",
                    "label": label,
                    "recording_a": left["record_id"],
                    "recording_b": right["record_id"],
                    "speaker_a": left["speaker"],
                    "speaker_b": right["speaker"],
                    "topic_domain_a": left["topic_domain"],
                    "topic_domain_b": right["topic_domain"],
                    "topic_fine_a": left["topic_fine"],
                    "topic_fine_b": right["topic_fine"],
                    "full_words_a": left["full_words"],
                    "full_words_b": right["full_words"],
                    "full_word_log_gap": relative_log_gap(left["full_words"], right["full_words"]),
                    **{
                        f"word_gap_{scale}": relative_log_gap(
                            left["word_counts_by_scale"][str(scale)],
                            right["word_counts_by_scale"][str(scale)],
                        )
                        for scale in SCALES
                    },
                    "coarse_topic_pair": topic_pair(left["topic_domain"], right["topic_domain"]),
                }
            )
    trials = pd.DataFrame(rows).sort_values(["label", "trial_id"]).reset_index(drop=True)
    if not trials.trial_id.is_unique or trials.label.value_counts().to_dict() != {0: 12, 1: 12}:
        raise ValueError("The frozen trial set must contain 12 unique trials per class")
    for label in (0, 1):
        exposure = (
            pd.concat(
                [
                    trials.loc[trials.label.eq(label), "recording_a"],
                    trials.loc[trials.label.eq(label), "recording_b"],
                ]
            )
            .value_counts()
            .sort_index()
        )
        expected = pd.Series(2, index=sorted(record["record_id"] for record in records))
        if not exposure.sort_index().equals(expected):
            raise ValueError(f"Class {label} has unequal recording exposure")
    positive_domain_counts = (
        trials.loc[trials.label.eq(1), "coarse_topic_pair"].value_counts().sort_index()
    )
    negative_domain_counts = (
        trials.loc[trials.label.eq(0), "coarse_topic_pair"].value_counts().sort_index()
    )
    if not positive_domain_counts.equals(negative_domain_counts):
        raise ValueError("Positive and negative coarse topic-pair distributions differ")
    return trials


def audit_inventory(*, allow_partial=False):
    """Rebuild quality checks from verified caches. Only reports can be partial."""
    candidates = read_candidates()
    manifest = sha256_file(CANDIDATE_CSV)
    inventory = []
    for row in candidates.itertuples(index=False):
        page = row.page_id
        source_url = direct_media_url(row.original_media_url)
        cached = validate_cached_transcript(asr_cache_path(page), source_url)
        if cached is None or not (TRANSCRIPT_CACHE / f"language-{page}.json").exists():
            if allow_partial:
                continue
            raise FileNotFoundError(f"Incomplete ASR or language cache for {page}")
        if cached["page_id"] != str(page) or cached["candidate_manifest_sha256"] != manifest:
            raise ValueError(f"ASR manifest mismatch for {page}")
        check = language_observation(row)
        units = clean_units(cached["segments"], row.matched_monoTED_speaker)
        kept_segments = [
            item for item in cached["segments"] if float(item["start"]) >= OPENING_TRIM_SECONDS
        ]
        words = sum(len(unit.split()) for unit in units)
        inventory.append(
            {
                "page_id": page,
                "duration_ok": abs(cached["duration_seconds"] - row.duration_seconds)
                <= max(15, 0.03 * row.duration_seconds),
                "speaker": row.matched_monoTED_speaker,
                "monoTED_recording_id": row.matched_monoTED_recording_id,
                "page_title": row.page_title,
                "event_date": row.event_date,
                "topic_domain": row.topic_domain,
                "topic_fine": row.topic_fine,
                "license": row.license_short_name,
                "commons_url": row.commons_url,
                "source_url": source_url,
                "language": check["language"],
                "language_probability": check["language_probability"],
                "source_duration_seconds": float(row.duration_seconds),
                "asr_duration_seconds": cached["duration_seconds"],
                "opening_trim_seconds": OPENING_TRIM_SECONDS,
                "utterances_after_cleaning": len(units),
                "words_after_cleaning": words,
                "mean_segment_log_probability": float(
                    np.mean([item["avg_logprob"] for item in kept_segments])
                )
                if kept_segments
                else float("nan"),
                "mean_no_speech_probability": float(
                    np.mean([item["no_speech_prob"] for item in kept_segments])
                )
                if kept_segments
                else float("nan"),
                "eligible_by_predeclared_minimum": len(units) >= MIN_UTTERANCES,
                "transcription_seconds": cached["elapsed_seconds"],
            }
        )
    if not inventory:
        raise FileNotFoundError("No completed recordings. Run transcribe first.")
    inventory = pd.DataFrame(inventory)
    inventory["language_ok"] = inventory.language.eq("en") & inventory.language_probability.ge(
        MIN_LANGUAGE_PROBABILITY
    )
    inventory["length_ok"] = inventory.utterances_after_cleaning.ge(MIN_UTTERANCES)
    inventory["eligible"] = inventory[["duration_ok", "language_ok", "length_ok"]].all(axis=1)
    return inventory.reset_index()


def freeze_protocol() -> Path:
    if PROTOCOL_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite frozen protocol: {PROTOCOL_DIR}")
    inventory = audit_inventory()
    if not inventory.eligible.all():
        failures = inventory.loc[
            ~inventory.eligible, ["page_id", "length_ok", "language_ok", "duration_ok"]
        ]
        raise ValueError(
            f"All 12 talks must qualify before freezing. Failed checks\n{failures.to_string(index=False)}"
        )
    candidates = read_candidates()
    candidate_hash = sha256_file(CANDIDATE_CSV)
    audit = pd.read_csv(MAPPING_AUDIT_CSV).fillna("").set_index("file_id")
    records = []
    exclusions = []
    for row in candidates.itertuples(index=False):
        cached = load_transcript(row)
        units = clean_units(cached["segments"], row.matched_monoTED_speaker)
        if len(units) < MIN_UTTERANCES:
            exclusions.append(
                {
                    "page_id": str(row.page_id),
                    "reason": f"fewer_than_{MIN_UTTERANCES}_utterances",
                    "utterances": len(units),
                }
            )
            continue
        mapping = audit.loc[row.matched_monoTED_recording_id]
        record = {
            "record_id": f"commons-{row.page_id}",
            "speaker": row.matched_monoTED_speaker,
            "monoTED_recording_id": row.matched_monoTED_recording_id,
            "source": "Wikimedia Commons",
            "page_id": str(row.page_id),
            "page_title": row.page_title,
            "commons_url": row.commons_url,
            "source_url": direct_media_url(row.original_media_url),
            "event_date": str(row.event_date),
            "topic_domain": str(row.topic_domain),
            "topic_fine": str(row.topic_fine),
            "license": str(row.license_short_name),
            "license_url": str(row.license_url),
            "credit": str(row.credit) if "credit" in candidates.columns else "",
            "rights_status": str(row.rights_status),
            "rights_basis": str(row.rights_basis) if "rights_basis" in candidates.columns else "",
            "identity_evidence": str(row.identity_evidence)
            if "identity_evidence" in candidates.columns
            else "Named Commons source page and corrected MonoTED filename-slug mapping",
            "monoTED_filename_speaker": str(mapping["speaker_from_filename_slug"]),
            "language": cached["language"],
            "language_probability": float(cached["language_probability"]),
            "duration_seconds": float(cached["duration_seconds"]),
            "mean_segment_log_probability": float(
                np.mean(
                    [
                        item["avg_logprob"]
                        for item in cached["segments"]
                        if float(item["start"]) >= OPENING_TRIM_SECONDS
                    ]
                )
            ),
            "mean_no_speech_probability": float(
                np.mean(
                    [
                        item["no_speech_prob"]
                        for item in cached["segments"]
                        if float(item["start"]) >= OPENING_TRIM_SECONDS
                    ]
                )
            ),
            "opening_trim_seconds": OPENING_TRIM_SECONDS,
            "utterances": list(units),
            "word_count": count_words(units),
            "full_words": count_words(units),
            "word_counts_by_scale": {
                str(scale): count_words(units if scale == "full" else units[: int(scale)])
                for scale in SCALES
            },
            "asr_model": ASR_MODEL,
            "asr_compute_type": ASR_COMPUTE_TYPE,
        }
        records.append(record)
    if exclusions:
        print("Predeclared transcript-quality exclusions:", exclusions, flush=True)
    if len(records) != 12:
        raise ValueError(
            "All 12 preselected speeches are required for balanced episode exposure; "
            "review exclusions and revise the manifest before protocol freeze"
        )

    normalized_texts = {
        record["record_id"]: re.sub(r"\W+", " ", " ".join(record["utterances"]).lower()).split()
        for record in records
    }
    duplicate_rows = []
    for left, right in itertools.combinations(records, 2):
        similarity = shingle_similarity(
            normalized_texts[left["record_id"]], normalized_texts[right["record_id"]]
        )
        duplicate_rows.append(
            {
                "recording_a": left["record_id"],
                "recording_b": right["record_id"],
                "speaker_a": left["speaker"],
                "speaker_b": right["speaker"],
                "text_similarity": similarity,
            }
        )
        if similarity >= 0.90:
            raise ValueError(
                f"Potential duplicate/reupload detected before trial freeze: "
                f"{left['record_id']} / {right['record_id']} ({similarity:.3f})"
            )

    trials = make_balanced_trials(records)
    PROTOCOL_DIR.mkdir(parents=True, exist_ok=False)
    record_path = PROTOCOL_DIR / "frozen_records.jsonl"
    with record_path.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    trial_path = PROTOCOL_DIR / "frozen_trials.csv"
    trials.to_csv(trial_path, index=False)
    duplicates_path = PROTOCOL_DIR / "duplicate_audit.csv"
    pd.DataFrame(duplicate_rows).to_csv(duplicates_path, index=False)

    positive_gaps = trials.loc[trials.label.eq(1), "full_word_log_gap"]
    negative_gaps = trials.loc[trials.label.eq(0), "full_word_log_gap"]
    protocol = {
        "name": "MultiTED four-speaker cross-recording development pilot",
        "protocol_version": 1,
        "status": "FROZEN_BEFORE_ATTACKER_EVALUATION",
        "candidate_manifest": str(CANDIDATE_CSV.relative_to(PROJECT_ROOT)),
        "candidate_manifest_sha256": candidate_hash,
        "trials_sha256": sha256_file(trial_path),
        "frozen_records_sha256": sha256_file(record_path),
        "speakers": sorted({record["speaker"] for record in records}),
        "speaker_count": len({record["speaker"] for record in records}),
        "independent_external_recordings": len(records),
        "candidate_speeches_per_speaker": 3,
        "positive_trials": int(trials.label.sum()),
        "negative_trials": int((trials.label == 0).sum()),
        "trial_source": "Wikimedia Commons external recordings only",
        "positive_definition": "Same verified speaker across distinct Commons recordings",
        "negative_definition": "Different verified speakers across distinct Commons recordings",
        "partition": "Development-only; no test split used",
        "utterance_scales": list(SCALES),
        "opening_trim_seconds": OPENING_TRIM_SECONDS,
        "speaker_name_redaction": "Speaker name and title variants removed before sentence segmentation",
        "language_check": "Unprompted Whisper base on audio from 30–60 s, English probability >= 0.80",
        "transcript_processing": "Faster-Whisper base, English, CPU int8; stage directions cleaned; sentence units capped at 80 words",
        "trial_construction": (
            "All three positive recording pairs per speaker; 12 negatives selected by a "
            "predeclared balanced incidence design. Every recording appears twice in each "
            "class. Negative length-gap assignments minimize distance to the positive "
            "log-word-gap distributions across all six utterance scales."
        ),
        "topic_control": (
            "All candidates share the manually assigned civic_public_policy domain; "
            "positive and negative coarse topic-pair distributions are identical. "
            "Fine subtopics are retained and audited but cannot be exactly matched across "
            "speakers because source events have distinct fine-topic labels."
        ),
        "full_word_gap": {
            "positive_mean": float(positive_gaps.mean()),
            "negative_mean": float(negative_gaps.mean()),
            "mean_absolute_difference": float(abs(positive_gaps.mean() - negative_gaps.mean())),
            "positive_median": float(positive_gaps.median()),
            "negative_median": float(negative_gaps.median()),
            "two_sample_ks_pvalue_descriptive": float(
                ks_2samp(positive_gaps, negative_gaps).pvalue
            ),
        },
        "exclusions": exclusions,
        "duplicate_audit_max_similarity": float(
            max((item["text_similarity"] for item in duplicate_rows), default=0.0)
        ),
        "legal_handling": (
            "Only source-cleared public-domain or CC BY 3.0 Commons speeches are transcribed. "
            "Audio is streamed and not retained. Transcript text is local, used for noncommercial "
            "research, and excluded from MLflow artifacts and distributed reports."
        ),
        "monoTED_use": (
            "MonoTED is used only for corrected filename-slug speaker mapping and identity "
            "provenance; its transcripts are not trial inputs. The known metadata-name "
            "mismatches for Larry Lessig and Michelle Obama are corrected using the audit."
        ),
        "stylospeaker": (
            "Not evaluated: four speakers do not provide a credible speaker-disjoint "
            "training/development design."
        ),
    }
    protocol["protocol_sha256"] = sha256_json(protocol)
    atomic_json(PROTOCOL_DIR / "protocol.json", protocol)
    print(f"Protocol frozen: {PROTOCOL_DIR}", flush=True)
    print(
        trials[["label", "recording_a", "recording_b", "full_word_log_gap"]].to_string(index=False)
    )
    print("Protocol hash:", protocol["protocol_sha256"], flush=True)
    return PROTOCOL_DIR


def load_frozen() -> tuple[list[dict], pd.DataFrame]:
    protocol_path = PROTOCOL_DIR / "protocol.json"
    record_path = PROTOCOL_DIR / "frozen_records.jsonl"
    trial_path = PROTOCOL_DIR / "frozen_trials.csv"
    if not all(path.is_file() for path in (protocol_path, record_path, trial_path)):
        raise FileNotFoundError("Frozen protocol is incomplete; run the freeze command first")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if (
        sha256_json({k: v for k, v in protocol.items() if k != "protocol_sha256"})
        != protocol["protocol_sha256"]
    ):
        raise ValueError("Protocol hash mismatch")
    if sha256_file(CANDIDATE_CSV) != protocol["candidate_manifest_sha256"]:
        raise ValueError("Candidate manifest hash mismatch")
    if protocol.get("status") != "FROZEN_BEFORE_ATTACKER_EVALUATION":
        raise ValueError("Protocol status is not frozen")
    if sha256_file(trial_path) != protocol["trials_sha256"]:
        raise ValueError("Frozen trial manifest hash mismatch")
    if sha256_file(record_path) != protocol["frozen_records_sha256"]:
        raise ValueError("Frozen record manifest hash mismatch")
    records = [json.loads(line) for line in record_path.read_text(encoding="utf-8").splitlines()]
    trials = pd.read_csv(trial_path)
    return records, trials


def make_prefixes(records: list[dict]):
    prefixes = {}
    for record in records:
        units = tuple(record["utterances"])
        if len(units) < MIN_UTTERANCES:
            raise ValueError(f"Frozen record is shorter than {MIN_UTTERANCES} utterances")
        for scale in SCALES:
            prefixes[(record["record_id"], str(scale))] = (
                units if scale == "full" else units[: int(scale)]
            )
    return prefixes


def score_trials(trials: pd.DataFrame, records: list[dict], vectors_by_prefix, prefixes):
    record_map = {record["record_id"]: record for record in records}
    rows = []
    for scale in map(str, SCALES):
        for trial in trials.itertuples(index=False):
            key_a = (trial.recording_a, scale)
            key_b = (trial.recording_b, scale)
            prefix_a = prefixes[key_a]
            prefix_b = prefixes[key_b]
            vector_a = vectors_by_prefix[prefix_a]
            vector_b = vectors_by_prefix[prefix_b]
            record_a = record_map[trial.recording_a]
            record_b = record_map[trial.recording_b]
            rows.append(
                {
                    "trial_id": trial.trial_id,
                    "label": int(trial.label),
                    "scale": scale,
                    "recording_a": trial.recording_a,
                    "recording_b": trial.recording_b,
                    "speaker_a": trial.speaker_a,
                    "speaker_b": trial.speaker_b,
                    "score": float(np.dot(vector_a, vector_b)),
                    "words_a": sum(len(unit.split()) for unit in prefix_a),
                    "words_b": sum(len(unit.split()) for unit in prefix_b),
                    "utterances_a": len(prefix_a),
                    "utterances_b": len(prefix_b),
                    "topic_fine_a": record_a["topic_fine"],
                    "topic_fine_b": record_b["topic_fine"],
                }
            )
    return pd.DataFrame(rows)


def eer_auc(frame: pd.DataFrame, sample_weight=None) -> tuple[float, float]:
    labels = frame["label"].to_numpy()
    scores = frame["score"].to_numpy()
    fpr, tpr, _ = roc_curve(labels, scores, pos_label=1, sample_weight=sample_weight)
    fnr = 1.0 - tpr
    index = int(np.argmin(np.abs(fpr - fnr)))
    eer = float((fpr[index] + fnr[index]) / 2.0)
    auc = float(roc_auc_score(labels, scores, sample_weight=sample_weight))
    return eer, auc


def joint_speaker_bootstrap(frames: list[pd.DataFrame], draws=BOOTSTRAP_DRAWS):
    speakers = sorted(
        set().union(*(set(frame.speaker_a) | set(frame.speaker_b) for frame in frames))
    )
    speaker_index = {speaker: index for index, speaker in enumerate(speakers)}
    prepared = []
    for frame in frames:
        left = frame.speaker_a.map(speaker_index).to_numpy()
        right = frame.speaker_b.map(speaker_index).to_numpy()
        prepared.append(
            (
                left,
                right,
                left == right,
                frame.label.to_numpy(),
                frame.score.to_numpy(),
            )
        )
    rng = np.random.default_rng(SEED)
    samples = np.empty((draws, len(frames)), dtype=float)
    accepted = 0
    attempts = 0
    while accepted < draws and attempts < draws * 20:
        attempts += 1
        counts = np.bincount(
            rng.integers(len(speakers), size=len(speakers)), minlength=len(speakers)
        )
        estimates = []
        for left, right, same, labels, scores in prepared:
            weights = counts[left] * counts[right]
            weights[same] = counts[left[same]]
            if not weights[labels == 0].sum() or not weights[labels == 1].sum():
                break
            fpr, tpr, _ = roc_curve(labels, scores, pos_label=1, sample_weight=weights)
            fnr = 1.0 - tpr
            index = int(np.argmin(np.abs(fpr - fnr)))
            estimates.append((fpr[index] + fnr[index]) / 2.0)
        if len(estimates) == len(frames):
            samples[accepted] = estimates
            accepted += 1
    if accepted != draws:
        raise ValueError("Unable to obtain enough non-degenerate speaker bootstrap samples")
    return samples, attempts


def summarize_metrics(scored: pd.DataFrame):
    metric_rows = []
    interval_rows = []
    trends = []
    model = scored["model"].iloc[0]
    frames = [scored[scored.scale.eq(str(scale))] for scale in SCALES]
    bootstrap, attempts = joint_speaker_bootstrap(frames)
    for index, (scale, frame) in enumerate(zip(map(str, SCALES), frames, strict=True)):
        eer, auc = eer_auc(frame)
        side_words = pd.concat([frame.words_a, frame.words_b], ignore_index=True)
        positive = frame[frame.label.eq(1)]
        negative = frame[frame.label.eq(0)]
        positive_gaps = [
            relative_log_gap(a, b) for a, b in zip(positive.words_a, positive.words_b, strict=True)
        ]
        negative_gaps = [
            relative_log_gap(a, b) for a, b in zip(negative.words_a, negative.words_b, strict=True)
        ]
        low, high = np.quantile(bootstrap[:, index], [0.025, 0.975])
        metric_rows.append(
            {
                "model": model,
                "scale": scale,
                "eer": eer,
                "roc_auc": auc,
                "trials": len(frame),
                "positives": int(frame.label.sum()),
                "speakers": len(set(frame.speaker_a) | set(frame.speaker_b)),
                "word_count_mean": float(side_words.mean()),
                "word_count_p10": float(side_words.quantile(0.10)),
                "word_count_p50": float(side_words.quantile(0.50)),
                "word_count_p90": float(side_words.quantile(0.90)),
                "positive_log_word_gap_mean": float(np.mean(positive_gaps)),
                "negative_log_word_gap_mean": float(np.mean(negative_gaps)),
                "absolute_mean_gap_difference": float(
                    abs(np.mean(positive_gaps) - np.mean(negative_gaps))
                ),
                "log_word_gap_ks_statistic": float(
                    ks_2samp(positive_gaps, negative_gaps).statistic
                ),
                "eer_ci_low": float(low),
                "eer_ci_high": float(high),
                "bootstrap_draws": BOOTSTRAP_DRAWS,
            }
        )
        interval_rows.append(
            {
                "model": model,
                "scale": scale,
                "eer_ci_low": float(low),
                "eer_ci_high": float(high),
                "bootstrap_draws": BOOTSTRAP_DRAWS,
            }
        )
    x = np.arange(len(SCALES), dtype=float)
    slopes = bootstrap @ (x - x.mean()) / np.sum((x - x.mean()) ** 2)
    point_eers = np.asarray([eer_auc(frame)[0] for frame in frames])
    adjacent_decreases = int(np.sum(point_eers[1:] < point_eers[:-1]))
    trend = {
        "model": model,
        "observed_slope_per_ordered_scale": float(np.polyfit(x, point_eers, 1)[0]),
        "slope_ci_low": float(np.quantile(slopes, 0.025)),
        "slope_ci_high": float(np.quantile(slopes, 0.975)),
        "adjacent_eer_decreases": adjacent_decreases,
        "bootstrap_fraction_at_least_3_of_5_decreases": float(
            np.mean((bootstrap[:, 1:] < bootstrap[:, :-1]).sum(axis=1) >= 3)
        ),
        "bootstrap_fraction_fully_monotone": float(
            np.mean(np.all(bootstrap[:, 1:] < bootstrap[:, :-1], axis=1))
        ),
        "bootstrap_attempts": attempts,
    }
    trends.append(trend)
    return pd.DataFrame(metric_rows), pd.DataFrame(interval_rows), pd.DataFrame(trends), bootstrap


def read_switchboard_e():
    path = RESULTS_DIR / "switchboard" / "protocol_e" / "20261221T125051Z" / "metrics.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Frozen Switchboard Protocol E comparison is missing: {path}")
    frame = pd.read_csv(path, dtype={"scale": str})
    result = {}
    for model in ("SLUAR", "StyleDistance"):
        subset = frame[frame.model.eq(model)].set_index("scale").reindex(list(map(str, SCALES)))
        if subset.eer.isna().any():
            raise ValueError(f"Switchboard Protocol E metrics are incomplete for {model}")
        result[model] = subset.eer.to_numpy(float)
    return result, path


def plot_curves(path: Path, metrics: pd.DataFrame, switchboard_curves):
    import matplotlib.pyplot as plt

    colors = {"SLUAR": "#334c9d", "StyleDistance": "#b05122"}
    labels = list(map(str, SCALES))
    fig, ax = plt.subplots(figsize=(10.5, 6), layout="constrained")
    for model, color in colors.items():
        frame = metrics[metrics.model.eq(model)].set_index("scale").reindex(labels)
        ax.plot(
            labels,
            frame.eer,
            marker="o",
            linewidth=2,
            color=color,
            label=f"MultiTED · {model}",
        )
        ax.fill_between(
            labels,
            frame.eer_ci_low.to_numpy(float),
            frame.eer_ci_high.to_numpy(float),
            color=color,
            alpha=0.17,
        )
        ax.plot(
            labels,
            switchboard_curves[model],
            linestyle="--",
            marker="x",
            color=color,
            alpha=0.75,
            label=f"Switchboard E · {model}",
        )
    ax.axhline(0.45, color="#666666", linestyle=":", linewidth=1.5, label="45% criterion")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Equal error rate (lower is better)")
    ax.set_xlabel("Utterances per recording")
    ax.set_title("MultiTED cross-recording verification vs Switchboard Protocol E")
    ax.text(
        0.01,
        0.02,
        "Shaded bands: speaker-cluster bootstrap 95% CIs (4 speakers). "
        "MultiTED has 12 recordings and 24 balanced trials.",
        transform=ax.transAxes,
        fontsize=8,
        va="bottom",
    )
    ax.grid(axis="y", alpha=0.18)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncol=2, fontsize=8)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def evaluate() -> Path:
    import mlflow
    import torch

    protocol_started = perf_counter()
    torch.set_num_threads(ASR_CPU_THREADS)
    records, trials = load_frozen()
    prefixes = make_prefixes(records)
    inventory_path = EXPERIMENT_ROOT / "transcription_inventory.csv"
    if not inventory_path.is_file():
        raise FileNotFoundError("ASR transcription inventory is missing")
    inventory = pd.read_csv(inventory_path)
    asr_cost = {
        "elapsed_seconds": float(inventory.transcription_seconds.sum()),
        "recordings": int(len(inventory)),
        "device": "cpu",
        "model": ASR_MODEL,
        "compute_type": ASR_COMPUTE_TYPE,
    }
    run_stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    destination = EXPERIMENT_ROOT / "evaluations" / run_stamp
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "coverage.csv").write_text(
        pd.DataFrame(
            [
                {
                    "speaker": record["speaker"],
                    "recording_id": record["record_id"],
                    "page_id": record["page_id"],
                    "event_date": record["event_date"],
                    "topic_domain": record["topic_domain"],
                    "topic_fine": record["topic_fine"],
                    "duration_seconds": record["duration_seconds"],
                    "utterances": len(record["utterances"]),
                    "words": record["word_count"],
                    "language": record["language"],
                    "language_probability": record["language_probability"],
                    "mean_segment_log_probability": record["mean_segment_log_probability"],
                    "mean_no_speech_probability": record["mean_no_speech_probability"],
                    "license": record["license"],
                    "credit": record["credit"],
                    "rights_status": record["rights_status"],
                    "commons_url": record["commons_url"],
                }
                for record in records
            ]
        ).to_csv(index=False)
    )
    scored_by_model = {}
    model_cost = {}

    started = perf_counter()
    bundle = sluar.load_sluar_model(device="cpu", local_files_only=True)
    sluar_vectors, sluar_stats = sluar_prefixes.embed(
        bundle,
        prefixes,
        DATA_DIR / "cache" / "sluar_multited_cross_recording",
        batch_size=32,
        dynamic_padding=True,
    )
    scored_by_model["SLUAR"] = score_trials(trials, records, sluar_vectors, prefixes)
    model_cost["SLUAR"] = {
        **sluar_stats,
        "model_load_and_inference_seconds": perf_counter() - started,
        "device": "cpu",
        "cpu_threads": ASR_CPU_THREADS,
    }
    print("SLUAR complete", model_cost["SLUAR"], flush=True)
    del bundle, sluar_vectors

    started = perf_counter()
    style_model = sd.load_model()
    style_vectors, chunk_counts, style_stats = sd.embed(style_model, prefixes, batch_size=32)
    scored_by_model["StyleDistance"] = score_trials(trials, records, style_vectors, prefixes)
    model_cost["StyleDistance"] = {
        **style_stats,
        "model_load_and_inference_seconds": perf_counter() - started,
        "multi_chunk_prefixes": sum(value > 1 for value in chunk_counts.values()),
        "device": "cpu",
        "cpu_threads": ASR_CPU_THREADS,
    }
    print("StyleDistance complete", model_cost["StyleDistance"], flush=True)
    del style_model, style_vectors

    metrics_rows = []
    interval_rows = []
    trend_rows = []
    for model, frame in scored_by_model.items():
        frame["model"] = model
        metrics, intervals, trends, _ = summarize_metrics(frame)
        metrics_rows.append(metrics)
        interval_rows.append(intervals)
        trend_rows.append(trends)
        frame.to_csv(destination / f"{model.lower()}_trial_scores.csv", index=False)
    metrics = pd.concat(metrics_rows, ignore_index=True)
    intervals = pd.concat(interval_rows, ignore_index=True)
    trends = pd.concat(trend_rows, ignore_index=True)
    metrics.to_csv(destination / "metrics.csv", index=False)
    intervals.to_csv(destination / "bootstrap_intervals.csv", index=False)
    trends.to_csv(destination / "trend_uncertainty.csv", index=False)
    switchboard_curves, switchboard_path = read_switchboard_e()
    plot_curves(destination / "eer_curves.png", metrics, switchboard_curves)
    matching_rows = []
    for scale in map(str, SCALES):
        positive_gaps = trials.loc[trials.label.eq(1), f"word_gap_{scale}"]
        negative_gaps = trials.loc[trials.label.eq(0), f"word_gap_{scale}"]
        matching_rows.append(
            {
                "scale": scale,
                "positive_trials": int(trials.label.sum()),
                "negative_trials": int((trials.label == 0).sum()),
                "recordings": len(records),
                "speakers": len({record["speaker"] for record in records}),
                "positive_word_gap_mean": float(positive_gaps.mean()),
                "negative_word_gap_mean": float(negative_gaps.mean()),
                "absolute_mean_gap_difference": float(
                    abs(positive_gaps.mean() - negative_gaps.mean())
                ),
                "word_gap_ks_statistic": float(ks_2samp(positive_gaps, negative_gaps).statistic),
                "topic_pair_distribution_identical_at_coarse_domain": True,
            }
        )
    pd.DataFrame(matching_rows).to_csv(destination / "matching_quality.csv", index=False)

    decisions = []
    for model in ("SLUAR", "StyleDistance"):
        curve = metrics[metrics.model.eq(model)].set_index("scale")
        trend = trends[trends.model.eq(model)].iloc[0]
        trend_ok = (
            trend.slope_ci_high < 0
            and trend.adjacent_eer_decreases >= 3
            and trend.bootstrap_fraction_at_least_3_of_5_decreases >= 0.75
        )
        qualifying_scale = next(
            (
                scale
                for scale in ("75", "full")
                if curve.loc[scale, "eer"] < 0.45 and curve.loc[scale, "eer_ci_high"] < 0.45
            ),
            None,
        )
        decisions.append(
            {
                "model": model,
                "decreasing_trend_supported": bool(trend_ok),
                "qualifying_75_or_full_scale": qualifying_scale or "",
                "metric_criterion_met": bool(trend_ok and qualifying_scale is not None),
            }
        )
    eligible = any(row["metric_criterion_met"] for row in decisions)
    recommendation = (
        "GO for further MultiTED validation; this four-speaker pilot is not sufficient for a definitive dataset decision."
        if eligible
        else "NO-GO for a validated MultiTED attacker on this pilot. Expand the cohort before reassessment."
    )
    report = {
        "experiment": "MultiTED independent-recording speaker verification pilot",
        "protocol_sha256": json.loads((PROTOCOL_DIR / "protocol.json").read_text())[
            "protocol_sha256"
        ],
        "protocol_status": "frozen before attacker evaluation",
        "partition": "development-only; no test split used",
        "recommendation": recommendation,
        "decision_criteria": decisions,
        "dataset_coverage": {
            "speakers": sorted({record["speaker"] for record in records}),
            "speaker_count": len({record["speaker"] for record in records}),
            "independent_recordings": len(records),
            "recordings_per_speaker": 3,
            "positive_trials": int(trials.label.sum()),
            "negative_trials": int((trials.label == 0).sum()),
            "all_recordings_at_least_75_utterances": all(
                len(record["utterances"]) >= MIN_UTTERANCES for record in records
            ),
        },
        "topic_matching": (
            "Exact coarse topic-pair distribution; fine subtopics are recorded but are not "
            "matched across speakers. The cohort is too small to claim complete fine-topic control."
        ),
        "styloSpeaker": "omitted: only four speakers; inadequate speaker-disjoint train/development coverage",
        "switchboard_comparison": str(switchboard_path.relative_to(PROJECT_ROOT)),
        "models": ["SLUAR", "StyleDistance"],
        "cpu_only": True,
        "cpu_threads": ASR_CPU_THREADS,
        "transcription_cost": asr_cost,
        "bootstrap_draws": BOOTSTRAP_DRAWS,
        "model_cost": model_cost,
        "evaluation_elapsed_seconds": perf_counter() - protocol_started,
        "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2),
        "transcript_handling": (
            "No transcript content is written to MLflow. The local ASR cache is retained for "
            "reproducibility and is not included in the report artifacts."
        ),
    }
    atomic_json(destination / "report.json", report)

    mlflow.set_tracking_uri(f"sqlite:///{EXPERIMENT_ROOT / 'mlflow.db'}")
    experiment_name = "MultiTED cross-recording baseline"
    if mlflow.get_experiment_by_name(experiment_name) is None:
        mlflow.create_experiment(
            experiment_name,
            artifact_location=(EXPERIMENT_ROOT / "mlartifacts").as_uri(),
        )
    mlflow.set_experiment(experiment_name)
    for model in ("SLUAR", "StyleDistance"):
        with mlflow.start_run(run_name=f"{model} · cross-recording CPU"):
            mlflow.log_params(
                {
                    "corpus": "MultiTED",
                    "protocol": "four-speaker cross-recording development",
                    "protocol_sha256": report["protocol_sha256"],
                    "device": "cpu",
                    "scale_set": ",".join(map(str, SCALES)),
                    "bootstrap_draws": BOOTSTRAP_DRAWS,
                    "speaker_name_redaction": "full name and title variants",
                    "opening_trim_seconds": OPENING_TRIM_SECONDS,
                    "topic_control": "coarse civic_public_policy; fine subtopics reported",
                    "trial_count_per_class": 12,
                    "asr_model": ASR_MODEL,
                    "asr_compute_type": ASR_COMPUTE_TYPE,
                }
            )
            mlflow.log_metric("asr_transcription_seconds", asr_cost["elapsed_seconds"])
            for row in metrics[metrics.model.eq(model)].to_dict("records"):
                scale = row.pop("scale")
                row.pop("model")
                mlflow.log_metrics(
                    {
                        f"{key}_{scale}": float(value)
                        for key, value in row.items()
                        if isinstance(value, (int, float, np.integer, np.floating))
                        and np.isfinite(value)
                    }
                )
            mlflow.log_metrics(
                {
                    f"{key}_{model.lower()}": float(value)
                    for key, value in model_cost[model].items()
                    if isinstance(value, (int, float, np.integer, np.floating))
                    and np.isfinite(value)
                }
            )
            for filename in (
                "metrics.csv",
                "bootstrap_intervals.csv",
                "trend_uncertainty.csv",
                "matching_quality.csv",
                "coverage.csv",
                "eer_curves.png",
                "report.json",
            ):
                mlflow.log_artifact(str(destination / filename))

    print("\nEER metrics:", flush=True)
    print(
        metrics[
            ["model", "scale", "eer", "eer_ci_low", "eer_ci_high", "roc_auc", "word_count_p50"]
        ].to_string(index=False)
    )
    print("\nTrend uncertainty:", flush=True)
    print(trends.to_string(index=False))
    print("\nDecision:", recommendation, flush=True)
    print("Results:", destination, flush=True)
    print("Peak RSS MiB:", report["peak_rss_mib"], flush=True)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=("transcribe", "freeze", "evaluate"),
        help="Collect local transcripts, freeze the protocol, or evaluate attackers",
    )
    args = parser.parse_args()
    if args.command == "transcribe":
        transcribe_candidates()
    elif args.command == "freeze":
        freeze_protocol()
    else:
        evaluate()


if __name__ == "__main__":
    main()
