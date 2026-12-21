"""Read-only Switchboard protocols and original-original verification."""

import hashlib
import json
from itertools import groupby
from time import perf_counter

import pandas as pd
from tqdm.auto import tqdm

from src.privacy.reference import SCALES, normalize_trial, script
from src.privacy.sluar import cached_episode_batch

FROZEN = {
    "A": (
        "protocol_aggazzotti",
        "d7cb0a829b2bf7e669773de723b76375db962226dd0c64578e3279f8256684f1",
    ),
    "D": ("protocol_balanced", "f802e4dd314871f74fc2f9090cc498c75227cba955c80c0e2972f560d1a44991"),
    "D-long": (
        "protocol_balanced_long",
        "65ecdea6ebfc76e056e764bd1e864f7d74972965aa4b8ef2c451ef2a320469d7",
    ),
}


# The earlier Mac export differs only in packages.convokit (3.0.1 vs 5.0.0).
# Verify the complete original file, then require the exact pinned JED manifest.
A_CONVOKIT_3 = "13c65d18071d458c1804170e7114b075f9793b0d5b38349b968f18ac4f03b8ed"


def verify(root, protocol=None):
    """Pin configs independently of the CSV digests they contain."""
    hashes = {}
    for name in FROZEN if protocol is None else (protocol,):
        folder, digest = FROZEN[name]
        directory = root / folder
        config = directory / "config.json"
        raw = config.read_bytes()
        actual = hashlib.sha256(raw).hexdigest()
        if actual != digest:
            if name != "A" or actual != A_CONVOKIT_3:
                raise ValueError(f"Unexpected config for {name}")
            canonical = raw.replace(b'"convokit": "3.0.1"', b'"convokit": "5.0.0"')
            if hashlib.sha256(canonical).hexdigest() != digest:
                raise ValueError("Unexpected config for A")
        meta = json.loads(raw)
        if tuple(meta["scales"]) != SCALES:
            raise ValueError("Scale mismatch")
        hashes[name] = {"config.json": actual, **meta["manifest_sha256"]}
        for file, expected in meta["manifest_sha256"].items():
            with (directory / file).open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                    raise ValueError(f"Checksum mismatch for {name}/{file}")
    return hashes


def trials_for(directory, split):
    frame = pd.read_csv(directory / "trials.csv")
    return frame.loc[
        frame.primary & frame.partition.eq(split), ["trial_id", "label", "episode_a", "episode_b"]
    ].copy()


def sides(trials):
    return set(trials.episode_a) | set(trials.episode_b)


def workload(root, protocols, splits, *, reuse=False):
    """Metadata-only cold cost, counting shared episode IDs at actual lengths."""
    keys = set()
    for name in protocols:
        directory = root / FROZEN[name][0]
        lengths = pd.read_csv(directory / "episodes.csv").set_index("episode").segments
        for split in splits:
            for episode in sides(trials_for(directory, split)):
                size = lengths.at[episode]
                keys.update((episode, size if n == "full" else min(n, size)) for n in SCALES)
    if reuse:
        # Count each source position once. Identical text can reduce this further.
        longest = {}
        for episode, size in keys:
            longest[episode] = max(longest.get(episode, 0), size)
        return len(keys), sum(longest.values())
    return len(keys), sum(size for _, size in keys)


def prepare(root, name="D", split="development", *, full_cohort=False, allow_test=False):
    if split not in ("development", "train", "test") or (split == "test" and not allow_test):
        raise ValueError("Invalid or locked split")
    if not full_cohort and (name, split) != ("D", "development"):
        raise ValueError("Smoke runs are restricted to D development")
    directory = root / FROZEN[name][0]
    trials = trials_for(directory, split)
    if not full_cohort:
        trials = trials.groupby("label").head(2)
    sources = pd.read_csv(
        directory / "source_segments.csv",
        keep_default_na=False,
        usecols=["episode", "partition", "position", "cleaned", "normalized"],
    )
    selected = sources[sources.partition.eq(split) & sources.episode.isin(sides(trials))]
    episodes = {}
    for key, group in selected.sort_values("position").groupby("episode"):
        texts = tuple(map(normalize_trial, group.cleaned))
        if texts != tuple(group.normalized) or list(group.position) != list(
            range(1, len(texts) + 1)
        ):
            raise ValueError(f"Source mismatch for {key}")
        episodes[key] = texts
    scales = SCALES if full_cohort else (5,)
    prefixes = {
        (key, n): texts if n == "full" else texts[:n]
        for key, texts in episodes.items()
        for n in scales
    }
    return trials, scales, prefixes


def embed(bundle, prefixes, cache, batch_size):
    """Group exact text prefixes by length. No utterance padding or duplicate full sides."""
    if batch_size < 1:
        raise ValueError("Expected a positive batch size")
    start = perf_counter()
    unique = sorted(dict.fromkeys(prefixes.values()), key=len)
    vectors = {}
    misses = utterances = 0
    with tqdm(total=len(unique), desc="Episode prefixes") as bar:
        for size, group in groupby(unique, len):
            items = list(group)
            for offset in range(0, len(items), batch_size):
                batch = items[offset : offset + batch_size]
                values, count = cached_episode_batch(bundle, batch, cache)
                vectors.update(zip(batch, values, strict=True))
                misses += count
                utterances += size * count
                bar.update(len(batch))
    return vectors, dict(
        unique_prefixes=len(unique),
        cache_misses=misses,
        computed_utterances=utterances,
        embedding_seconds=perf_counter() - start,
    )


def score(trials, scales, prefixes, vectors):
    rows, metrics = [], []
    for scale in tqdm(scales, desc="Hard trials"):
        frame = trials.assign(scale=scale)
        vectors_by_side = {}
        for side in ("a", "b"):
            texts = [prefixes[key, scale] for key in frame[f"episode_{side}"]]
            frame[f"utterances_{side}"] = list(map(len, texts))
            frame[f"words_{side}"] = [sum(len(t.split()) for t in episode) for episode in texts]
            vectors_by_side[side] = [vectors[t] for t in texts]
        pairs = [
            {"call 1": a, "call 2": b, "label": label}
            for a, b, label in zip(
                vectors_by_side["a"], vectors_by_side["b"], frame.label, strict=True
            )
        ]
        labels, similarities = script("evaluate_ldc_sluar").eval_cos_sim(pairs)
        auc, eer = script("evaluate_matched_trials").auc_eer(labels, similarities)
        rows.append(frame.assign(cosine=similarities))
        metrics.append(
            dict(scale=scale, trials=len(labels), positives=int(labels.sum()), eer=eer, roc_auc=auc)
        )
    return pd.concat(rows, ignore_index=True), pd.DataFrame(metrics)
