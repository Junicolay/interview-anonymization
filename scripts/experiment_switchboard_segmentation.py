"""Compare full, identical D development transcripts under four segmentations.

Run with python -m scripts.experiment_switchboard_segmentation.
"""

import hashlib
import json
from datetime import datetime, timezone
from itertools import groupby

import numpy as np
import pandas as pd
import torch

from scripts.diagnose_switchboard_sluar import (
    audit_scores,
    controls,
    diagnostic_directory,
    matched_controls,
)
from src.paths import RESULTS_DIR
from src.privacy import sluar, sluar_prefixes, switchboard_baseline as baseline

MODES = ("dialogue_acts", "turns", "words_30", "words_50")


def segment(acts, turns):
    """Regroup existing normalized text within one speaker and one call."""
    groups = groupby(zip(turns, acts, strict=True), key=lambda pair: pair[0])
    whole_turns = tuple(" ".join(text for _, text in group) for _, group in groups)
    if len(whole_turns) != len(set(turns)):
        raise ValueError("Discontinuous turn")
    words = " ".join(acts).split()
    variants = {"dialogue_acts": tuple(acts), "turns": whole_turns}
    for size in (30, 50):
        variants[f"words_{size}"] = tuple(
            " ".join(words[i : i + size]) for i in range(0, len(words), size)
        )
    if not words or any(" ".join(v).split() != words for v in variants.values()):
        raise ValueError("Changed transcript")
    return variants


def prepare(root):
    directory = diagnostic_directory(root)
    trials, _, original = baseline.prepare(root, full_cohort=True)
    ids = sorted(baseline.sides(trials))
    episodes = pd.read_csv(directory / "episodes.csv").set_index("episode", drop=False).loc[ids]
    source = pd.read_csv(directory / "source_segments.csv", keep_default_na=False)
    source = source[source.partition.eq("development") & source.episode.isin(ids)]
    prefixes = {}
    for key, rows in source.sort_values("position").groupby("episode"):
        acts = original[key, "full"]
        if tuple(rows.normalized) != acts or len(acts) != episodes.at[key, "segments"]:
            raise ValueError("Episode mapping mismatch")
        for mode, texts in segment(acts, rows.turn_id.tolist()).items():
            prefixes[key, mode] = texts
    return directory, trials, episodes, prefixes


def matched_ranks(episodes, matrix):
    """Rank the true target against other speakers on that target's topic."""
    similarity = matrix @ matrix.T
    speaker, topic, call = (episodes[k].to_numpy() for k in ("speaker", "topic", "conversation"))
    pairs = (speaker[:, None] == speaker) & (topic[:, None] != topic)
    rows = []
    for i, j in zip(*np.nonzero(pairs), strict=True):
        eligible = (
            (speaker != speaker[i]) & (call != call[i]) & (call != call[j]) & (topic == topic[j])
        )
        if eligible.any():
            gaps = similarity[i, j] - similarity[i, eligible]
            rows.append((speaker[i], i, j, (np.mean(gaps > 0) + 0.5 * np.mean(gaps == 0))))
    return (
        pd.DataFrame(rows, columns=["speaker", "anchor", "target", "win"])
        .set_index(["speaker", "anchor", "target"])
        .win
    )


def compare_ranks(episodes, dest):
    """Paired bootstrap over anchor speakers, conditional on the candidate pool."""
    ranks = pd.concat(
        {
            mode: matched_ranks(episodes, np.load(dest / f"{mode}.npy", allow_pickle=False))
            for mode in MODES
        },
        axis=1,
    )
    if ranks.empty or ranks.isna().any().any():
        raise ValueError("Missing matched comparison")
    means = ranks.groupby(level="speaker").mean()
    rng = np.random.default_rng(42)
    draws = rng.integers(len(means), size=(10000, len(means)))
    samples = means.to_numpy()[draws].mean(axis=1)
    low, high = np.quantile(samples - samples[:, [0]], [0.025, 0.975], axis=0)
    result = pd.DataFrame(
        dict(
            scale=MODES,
            anchors=len(means),
            directed_pairs=len(ranks),
            win_rate=means.mean().values,
            delta=means.mean().values - means.mean().iloc[0],
            delta_low=low,
            delta_high=high,
        )
    )
    result.to_csv(dest / "matched_ranks.csv", index=False)
    print(result.to_string(index=False))


def plot_results(dest):
    """Show the hard task, cross-topic trials and matched identity comparison separately."""
    from matplotlib.figure import Figure

    metrics = pd.read_csv(dest / "metrics.csv").set_index("scale").loc[list(MODES)]
    ranks = pd.read_csv(dest / "matched_ranks.csv").set_index("scale").loc[list(MODES)]
    fig = Figure(figsize=(11, 4.5), layout="constrained")
    axes = fig.subplots(1, 2)
    y = np.arange(4)
    labels = ["Actes de dialogue", "Tours de parole", "Blocs de 30 mots", "Blocs de 50 mots"]
    left, right = axes
    for ax in axes:
        ax.set_yticks(y, labels if ax is left else [])
        ax.set_ylim(3.6, -0.65)
        ax.grid(axis="x", color="#e2e8f0")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7)
    left.axvline(0.5, color="#64748b", ls="--")
    left.scatter(metrics.roc_auc, y, color="#c05522", label="Paires difficiles", s=50, zorder=3)
    left.scatter(
        metrics.cross_topic_auc, y, color="#04796e", label="Sujets différents", s=50, zorder=3
    )
    left.set_title("ROC-AUC", loc="left", weight="bold")
    left.set_xlim(
        min(0.2, metrics.roc_auc.min() - 0.04), max(0.62, metrics.cross_topic_auc.max() + 0.04)
    )
    left.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), frameon=False, ncol=2)
    right.axvline(0, color="#64748b", ls="--")
    right.hlines(y, 100 * ranks.delta_low, 100 * ranks.delta_high, color="#345999", lw=2)
    right.scatter(100 * ranks.delta, y, color="#345999", s=45, zorder=3)
    right.set_title("Gain de reconnaissance à sujet contrôlé", loc="left", weight="bold")
    right.set_xlabel(
        "Écart aux actes de dialogue (points de %)\nIntervalle bootstrap à 95 % par locuteur de référence"
    )
    fig.suptitle(
        "Switchboard D  ·  Développement  ·  Transcriptions complètes", weight="bold", fontsize=15
    )
    fig.savefig(dest / "segmentation.png", dpi=160)


def main():
    torch.set_num_threads(4)
    root = RESULTS_DIR / "switchboard"
    directory, trials, episodes, prefixes = prepare(root)
    bundle = sluar.load_sluar_model(device="cpu", local_files_only=True)
    out = root / "original_baseline"
    dest = (
        out / "segmentation_D_development" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    )
    dest.mkdir(parents=True)
    print(dest, flush=True)
    lengths = {}
    for text in dict.fromkeys(t for v in prefixes.values() for t in v):
        lengths[text] = len(
            bundle.tokenizer.encode(text, truncation=False, add_special_tokens=True)
        )
    if max(lengths.values()) > 512:
        raise ValueError("Would truncate an utterance")
    rows = []
    for mode in MODES:
        subset = {k: v for k, v in prefixes.items() if k[1] == mode}
        texts = [t for v in subset.values() for t in v]
        print(mode, len(texts), max(lengths[t] for t in texts), flush=True)
        vectors, stats = sluar_prefixes.embed(
            bundle, subset, out / "utterances", 64, dynamic_padding=True
        )
        scores, metrics = baseline.score(trials, [mode], subset, vectors)
        audit_scores(trials, episodes, subset, vectors, scores)
        scores.to_csv(dest / f"{mode}.csv", index=False)
        matrix = np.stack([vectors[subset[key, mode]] for key in episodes.episode])
        np.save(dest / f"{mode}.npy", matrix, allow_pickle=False)
        row = dict(
            **metrics.iloc[0].to_dict(),
            segments=len(texts),
            words=sum(len(t.split()) for t in texts),
            max_tokens=max(lengths[t] for t in texts),
            **controls(episodes, subset, vectors, mode),
            **matched_controls(episodes, subset, vectors, mode),
            **stats,
        )
        rows.append(row)
        print(row, flush=True)
    pd.DataFrame(rows).to_csv(dest / "metrics.csv", index=False)
    compare_ranks(episodes, dest)
    plot_results(dest)
    metadata = dict(
        protocol="D",
        split="development",
        budget="full",
        episode_order=episodes.episode.tolist(),
        config_sha256=hashlib.sha256((directory / "config.json").read_bytes()).hexdigest(),
        model=bundle.model_id,
        revision=bundle.revision,
        implementation=sluar.EMBEDDING_VERSION,
        dynamic_padding=True,
        max_length=512,
    )
    (dest / "run.json").write_text(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
