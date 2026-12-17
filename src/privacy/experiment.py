"""MonoTED call substitutes with Aggazzotti's matched-trial prefixes and metrics."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from tqdm.auto import tqdm

from src.content.anonymization_io import save_json
from src.privacy.anonymization import stable_fingerprint
from src.privacy.reference import SCALES, normalize_trial, script
from src.privacy.sluar import (
    BACKBONE_REVISION,
    SLUAR_MODEL_ID,
    SLUAR_MODEL_REVISION,
    TOKENIZER_ID,
    TOKENIZER_REVISION,
    cached_embed_utterance_sets,
)


def prefix(texts, scale):
    """match_trials.py normalizes each side and slices without filling short calls."""
    lines = [normalize_trial(t) for t in texts]
    if not lines:
        raise ValueError("Missing trial side")
    return lines if scale == "full" else lines[:scale]


def evaluate_condition(
    bundle,
    partitions,
    output_dir,
    *,
    condition="Original",
    test_by_speaker=None,
    model_id=None,
    verify=False,
):
    """Evaluate one condition independently. Rows enroll, columns test."""
    keys = [p.speaker_key for p in partitions]
    if len(keys) < 2 or len(set(keys)) != len(keys):
        raise ValueError("At least two distinct speakers are required")
    if condition == "Original":
        if test_by_speaker is not None:
            raise ValueError("Original uses the unmodified test pool")
        test_by_speaker = {p.speaker_key: p.test_texts for p in partitions}
    if test_by_speaker is None or set(test_by_speaker) != set(keys):
        raise ValueError("Test speakers must equal enrollment speakers")

    root = Path(output_dir)
    dest = root / condition
    dest.mkdir(parents=True, exist_ok=True)
    labels = np.eye(len(keys), dtype=np.uint8)
    rows = []
    evaluator = script("evaluate_matched_trials")

    def embed(episode):
        vectors, _ = cached_embed_utterance_sets(
            bundle,
            [episode],
            root / "embeddings",
            cache_prefix="episode",
            max_length=512,
            episode_batch_size=1,
        )
        return vectors[0]

    metadata = {
        "condition": condition,
        "generation_model": model_id,
        "protocol": "MonoTED within-recording, all ordered pairs, prefixes on both sides",
        "recordings": {p.speaker_key: p.recording_id for p in partitions},
        "sluar": [bundle.model_id, bundle.revision],
        "forward": "reconstructed, numerical equivalence unverified",
        "tokenizer": [TOKENIZER_ID, TOKENIZER_REVISION],
        "backbone_revision": BACKBONE_REVISION,
        "test_sha256": stable_fingerprint(test_by_speaker),
    }
    enrollment_hash = stable_fingerprint({p.speaker_key: p.enrollment_texts for p in partitions})
    result_path = dest / "results.json"
    if verify or result_path.exists():
        saved = json.loads(result_path.read_text())
        if saved.get("enrollment_sha256", enrollment_hash) != enrollment_hash:
            raise ValueError("Enrollment changed. Use a separate output directory.")
        if any(saved.get(field) != value for field, value in metadata.items()):
            raise ValueError(f"Incompatible {condition} metadata. Use a separate output directory.")
    counts = []
    for scale in tqdm(SCALES, desc=condition):
        enrollment = [prefix(p.enrollment_texts, scale) for p in partitions]
        tests = [prefix(test_by_speaker[key], scale) for key in keys]
        # The baseline evaluator accepts in-memory trials and uses the same
        # pairwise sklearn call as the matched evaluator. Bound memory to one row.
        left = [embed(e) for e in enrollment]
        right = [embed(t) for t in tests]
        scores = np.empty(labels.shape, dtype=np.float64)
        for i, vector in enumerate(left):
            trials = [
                {"call 1": vector, "call 2": other, "label": labels[i, j]}
                for j, other in enumerate(right)
            ]
            _, scores[i] = script("evaluate_ldc_sluar").eval_cos_sim(trials)
        auc, eer = evaluator.auc_eer(labels, scores)
        rows.append(dict(condition=condition, scale=scale, auc=float(auc), eer=float(eer)))
        arrays = dict(
            scores=scores,
            labels=labels,
            speaker_keys=keys,
            enrollment_counts=list(map(len, enrollment)),
            test_counts=list(map(len, tests)),
        )
        path = dest / f"{scale}.npz"
        if verify:
            with np.load(path) as old:
                for name, value in arrays.items():
                    if name == "scores":
                        np.testing.assert_allclose(old[name], value, atol=1e-6)
                        scores = old[name]
                    else:
                        np.testing.assert_array_equal(old[name], value)
            auc, eer = evaluator.auc_eer(labels, scores)
            rows[-1].update(auc=float(auc), eer=float(eer))
        else:
            np.savez_compressed(path, **arrays)
        for k, a, b in zip(keys, enrollment, tests):
            counts.append(
                dict(
                    condition=condition,
                    scale=scale,
                    speaker=k,
                    enrollment_utterances=len(a),
                    enrollment_words=sum(len(t.split()) for t in a),
                    test_utterances=len(b),
                    test_words=sum(len(t.split()) for t in b),
                )
            )
    if verify:
        if rows != saved["metrics"]:
            raise ValueError("Metrics disagree with saved results")
        return rows, counts
    save_json({**metadata, "enrollment_sha256": enrollment_hash, "metrics": rows}, result_path)
    return rows


class CacheOnly:
    """Use the unchanged SLUAR cache reader and refuse any forward pass."""

    def eval(self):
        raise FileNotFoundError("Missing compatible episode embedding. Check the experiment cache.")


def verify_condition(partitions, root, condition="Original", texts=None, model=None):
    bundle = SimpleNamespace(
        model_id=SLUAR_MODEL_ID, revision=SLUAR_MODEL_REVISION, embedding_dim=512, model=CacheOnly()
    )
    return evaluate_condition(
        bundle,
        partitions,
        root,
        condition=condition,
        test_by_speaker=texts,
        model_id=model,
        verify=True,
    )


def baseline_cohort(eligible, root):
    if SCALES != (5, 15, 25, 45, 75, "full"):
        raise ValueError("Unexpected scales")
    mapping = json.loads((root / "Original/results.json").read_text())["recordings"]
    by_recording = {p.recording_id: p for p in eligible}
    speakers = [by_recording[r] for r in mapping.values()]
    if len(speakers) != 30 or [p.speaker_key for p in speakers] != list(mapping):
        raise ValueError("Manifest no longer matches the 30-speaker cohort")
    return speakers
