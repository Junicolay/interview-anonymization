"""Preliminary, within-recording MonoTED transcript-style verification pilot."""

import json
import resource
from datetime import datetime, timezone
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import roc_curve

from src.content.transcript import clean_transcript, split_into_utterances
from src.paths import DATA_DIR, MONOTED_METADATA_PATH, MONOTED_ROOT, RESULTS_DIR
from src.privacy import sluar, sluar_prefixes, styledistance as sd
from src.privacy import stylospeaker as ss
from src.privacy import switchboard_baseline as baseline

SCALES = (5, 15, 25, 45, 75, "full")
SEED = 42
BOOTSTRAP_DRAWS = 2000
STYLO_DEV_FRACTION = 0.2
SWITCHBOARD = RESULTS_DIR / "switchboard"
SLUAR_D = SWITCHBOARD / "styledistance/20261221T113957Z/sluar/metrics.csv"
STYLEDISTANCE_D = SWITCHBOARD / "styledistance/20261221T113957Z/styledistance/metrics.csv"
STYLO_D = SWITCHBOARD / "stylospeaker/20261221T115608Z/metrics.csv"
MODEL_NAMES = {
    "sluar": "SLUAR",
    "styledistance": "StyleDistance",
    "stylospeaker": "StyloSpeaker",
}


def prepare_units(transcript, speaker):
    """Redact exact full-name mentions, remove universal opening, and split into units."""
    import re

    text = re.sub(re.escape(speaker), " ", transcript, flags=re.IGNORECASE)
    units = split_into_utterances(clean_transcript(text), min_words=3)[2:]
    result = []
    for unit in units:
        words = unit.split()
        if len(words) <= 80:
            result.append(unit)
        else:
            result.extend(" ".join(words[i : i + 80]) for i in range(0, len(words), 80))
    return tuple(unit for unit in result if len(unit.split()) >= 3)


def make_segments(units, scale):
    """Return two non-overlapping sides; full uses both maximal transcript halves."""
    if scale == "full":
        middle = len(units) // 2
        if middle < 2:
            return None
        return units[:middle], units[middle:]
    if len(units) < 2 * scale:
        return None
    return units[:scale], units[scale : 2 * scale]


def relative_gap(left, right):
    total = left + right
    return abs(left - right) / total if total else 0.0


def build_trials(entries):
    """Make balanced within-recording positives and length-gap-matched negatives."""
    ordered = sorted(entries, key=lambda row: row["recording_id"])
    if len(ordered) < 3:
        raise ValueError("At least three independent speakers are required for negatives")
    speaker_a = np.array([row["speaker"] for row in ordered])
    words_a = np.array([row["words_a"] for row in ordered], dtype=float)
    words_b = np.array([row["words_b"] for row in ordered], dtype=float)
    positive_gaps = np.array(
        [relative_gap(a, b) for a, b in zip(words_a, words_b, strict=True)]
    )
    negative_gaps = np.abs(words_a[:, None] - words_b[None, :]) / (
        words_a[:, None] + words_b[None, :]
    )
    cost = np.abs(negative_gaps - positive_gaps[:, None])
    cost[speaker_a[:, None] == speaker_a[None, :]] = np.inf
    if not np.isfinite(cost).any(axis=1).all():
        raise ValueError("No valid different-speaker assignment")
    # Stable tie-break only; the objective remains transcript-length matching.
    cost += np.arange(len(ordered), dtype=float)[None, :] * 1e-12
    left, right = linear_sum_assignment(cost)
    assignment = dict(zip(left, right, strict=True))
    if len(assignment) != len(ordered) or any(
        speaker_a[i] == speaker_a[j] for i, j in assignment.items()
    ):
        raise ValueError("Negative derangement is invalid")

    rows = []
    for i, row in enumerate(ordered):
        rows.append(
            {
                "trial_id": f"{row['recording_id']}-positive",
                "label": 1,
                "episode_a": row["episode_a"],
                "episode_b": row["episode_b"],
                "speaker_a": row["speaker"],
                "speaker_b": row["speaker"],
                "recording_a": row["recording_id"],
                "recording_b": row["recording_id"],
                "words_a": row["words_a"],
                "words_b": row["words_b"],
                "utterances_a": row["utterances_a"],
                "utterances_b": row["utterances_b"],
            }
        )
        j = assignment[i]
        other = ordered[j]
        rows.append(
            {
                "trial_id": f"{row['recording_id']}-negative",
                "label": 0,
                "episode_a": row["episode_a"],
                "episode_b": other["episode_b"],
                "speaker_a": row["speaker"],
                "speaker_b": other["speaker"],
                "recording_a": row["recording_id"],
                "recording_b": other["recording_id"],
                "words_a": row["words_a"],
                "words_b": other["words_b"],
                "utterances_a": row["utterances_a"],
                "utterances_b": other["utterances_b"],
            }
        )
    frame = pd.DataFrame(rows)
    verify_trials(frame, ordered)
    return frame


def verify_trials(frame, entries):
    if not frame.trial_id.is_unique or frame.label.value_counts().nunique() != 1:
        raise ValueError("Trials must be unique and class-balanced")
    if not frame.loc[frame.label.eq(1), "speaker_a"].eq(
        frame.loc[frame.label.eq(1), "speaker_b"]
    ).all():
        raise ValueError("Positive trial has different speakers")
    negatives = frame[frame.label.eq(0)]
    if negatives.speaker_a.eq(negatives.speaker_b).any():
        raise ValueError("Negative trial has the same speaker")
    if negatives.recording_a.eq(negatives.recording_b).any():
        raise ValueError("Negative trial uses the same recording")
    expected_a = sorted(row["episode_a"] for row in entries)
    expected_b = sorted(row["episode_b"] for row in entries)
    for label in (0, 1):
        group = frame[frame.label.eq(label)]
        if sorted(group.episode_a) != expected_a:
            raise ValueError("Class A endpoint exposure mismatch")
        if sorted(group.episode_b) != expected_b:
            raise ValueError("Class B endpoint exposure mismatch")


def load_corpus():
    metadata = pd.read_csv(MONOTED_METADATA_PATH)
    if (
        metadata["File"].duplicated().any()
        or metadata["Name"].duplicated().any()
        or len(metadata) != 846
    ):
        raise ValueError("MonoTED metadata is not the expected one-talk-per-speaker cohort")
    units = {}
    exclusions = []
    for row in metadata.sort_values("File").itertuples(index=False):
        path = MONOTED_ROOT / "transcripts" / f"{row.File}.txt"
        if not path.is_file():
            exclusions.append({"recording_id": row.File, "reason": "transcript_missing"})
            continue
        transcript = path.read_text(encoding="utf-8")
        prepared = prepare_units(transcript, row.Name)
        if len(prepared) < 10:
            exclusions.append({"recording_id": row.File, "reason": "too_few_utterances"})
            continue
        units[row.File] = {"speaker": row.Name, "units": prepared}
    if len({value["speaker"] for value in units.values()}) != len(units):
        raise ValueError("Speaker IDs are not unique")
    return metadata, units, exclusions


def make_scale_data(units, scale):
    entries = []
    prefixes = {}
    document_text = {}
    excluded = []
    for recording_id, value in sorted(units.items()):
        sides = make_segments(value["units"], scale)
        if sides is None:
            excluded.append(
                {"recording_id": recording_id, "reason": "insufficient_nonoverlapping_units"}
            )
            continue
        (side_a, side_b) = sides
        episode_a = f"{recording_id}::{scale}::A"
        episode_b = f"{recording_id}::{scale}::B"
        prefixes[episode_a] = side_a
        prefixes[episode_b] = side_b
        document_text[episode_a] = " ".join(side_a)
        document_text[episode_b] = " ".join(side_b)
        entries.append(
            {
                "recording_id": recording_id,
                "speaker": value["speaker"],
                "episode_a": episode_a,
                "episode_b": episode_b,
                "words_a": sum(len(utterance.split()) for utterance in side_a),
                "words_b": sum(len(utterance.split()) for utterance in side_b),
                "utterances_a": len(side_a),
                "utterances_b": len(side_b),
            }
        )
    return entries, prefixes, document_text, excluded


def score_cosines(trials, vectors):
    left = np.stack([vectors[key] for key in trials.episode_a])
    right = np.stack([vectors[key] for key in trials.episode_b])
    return trials.assign(score=np.einsum("ij,ij->i", left, right))


def measures(frame):
    auc, eer = baseline.script("evaluate_matched_trials").auc_eer(
        frame.label.to_numpy(), frame.score.to_numpy()
    )
    return float(eer), float(auc)


def speaker_bootstrap(frame, draws=BOOTSTRAP_DRAWS):
    """Cluster-resample speakers; positive within-speaker trials get one cluster weight."""
    speakers = sorted(set(frame.speaker_a) | set(frame.speaker_b))
    lookup = {speaker: index for index, speaker in enumerate(speakers)}
    a = frame.speaker_a.map(lookup).to_numpy()
    b = frame.speaker_b.map(lookup).to_numpy()
    same = a == b
    labels = frame.label.to_numpy()
    values = frame.score.to_numpy()
    rng = np.random.default_rng(SEED)
    estimates = []
    for _ in range(draws):
        counts = np.bincount(rng.integers(len(speakers), size=len(speakers)), minlength=len(speakers))
        weights = counts[a] * counts[b]
        weights[same] = counts[a[same]]
        if not weights[labels == 0].any() or not weights[labels == 1].any():
            continue
        fpr, tpr, _ = roc_curve(labels, values, sample_weight=weights)
        fnr = 1 - tpr
        index = int(np.argmin(abs(fpr - fnr)))
        estimates.append((fpr[index] + fnr[index]) / 2)
    if len(estimates) < draws * 0.9:
        raise ValueError("Too many degenerate speaker bootstrap resamples")
    return np.asarray(estimates)


def joint_speaker_bootstrap(frames, draws=BOOTSTRAP_DRAWS):
    """Resample the same speaker identities jointly across all scales."""
    speakers = sorted(
        set().union(*(set(frame.speaker_a) | set(frame.speaker_b) for frame in frames))
    )
    lookup = {speaker: index for index, speaker in enumerate(speakers)}
    prepared = []
    for frame in frames:
        a = frame.speaker_a.map(lookup).to_numpy()
        b = frame.speaker_b.map(lookup).to_numpy()
        prepared.append(
            (a, b, a == b, frame.label.to_numpy(), frame.score.to_numpy())
        )

    rng = np.random.default_rng(SEED)
    samples = np.empty((draws, len(frames)))
    accepted = 0
    attempts = 0
    while accepted < draws and attempts < draws * 10:
        attempts += 1
        counts = np.bincount(
            rng.integers(len(speakers), size=len(speakers)), minlength=len(speakers)
        )
        estimates = []
        for a, b, same, labels, values in prepared:
            weights = counts[a] * counts[b]
            weights[same] = counts[a[same]]
            if not weights[labels == 0].any() or not weights[labels == 1].any():
                break
            fpr, tpr, _ = roc_curve(labels, values, sample_weight=weights)
            fnr = 1 - tpr
            index = int(np.argmin(abs(fpr - fnr)))
            estimates.append((fpr[index] + fnr[index]) / 2)
        if len(estimates) == len(frames):
            samples[accepted] = estimates
            accepted += 1
    if accepted != draws:
        raise ValueError("Too many degenerate joint speaker bootstrap resamples")
    return samples


def evaluate_sluar(scale_data, cache_dir):
    import torch

    torch.set_num_threads(4)
    bundle = sluar.load_sluar_model(device="cpu", local_files_only=True)
    rows = []
    stats = {}
    for scale, (_, prefixes, _, _) in scale_data.items():
        trials = build_trials(scale_data[scale][0])
        vectors_by_prefix, info = sluar_prefixes.embed(
            bundle,
            prefixes,
            cache_dir,
            batch_size=32,
            dynamic_padding=True,
        )
        vectors = {
            episode: vectors_by_prefix[prefix] for episode, prefix in prefixes.items()
        }
        scored = score_cosines(trials, vectors)
        scored["scale"] = str(scale)
        rows.append(scored)
        stats[str(scale)] = info
        print("SLUAR", scale, measures(scored), info, flush=True)
    return pd.concat(rows, ignore_index=True), stats


def evaluate_styledistance(scale_data):
    model = sd.load_model()
    rows = []
    stats = {}
    for scale, (_, prefixes, _, _) in scale_data.items():
        trials = build_trials(scale_data[scale][0])
        vectors_by_prefix, counts, info = sd.embed(model, prefixes, batch_size=32)
        vectors = {
            episode: vectors_by_prefix[prefix] for episode, prefix in prefixes.items()
        }
        scored = score_cosines(trials, vectors)
        scored["scale"] = str(scale)
        rows.append(scored)
        stats[str(scale)] = {
            **info,
            "episodes": len(counts),
            "multi_chunk_episodes": sum(value > 1 for value in counts.values()),
        }
        print("StyleDistance", scale, measures(scored), stats[str(scale)], flush=True)
    return pd.concat(rows, ignore_index=True), stats


def evaluate_stylospeaker(partitions, scale_data, dest):
    import torch
    from threadpoolctl import threadpool_limits

    torch.set_num_threads(4)
    official = ss.load_official()
    rows = []
    timings = {}
    for scale in SCALES:
        entries, _, docs_text, _ = scale_data[scale]
        train_entries = [row for row in entries if partitions[row["speaker"]] == "train"]
        dev_entries = [row for row in entries if partitions[row["speaker"]] == "development"]
        train_trials = build_trials(train_entries)
        dev_trials = build_trials(dev_entries)
        train_sides = sorted(set(train_trials.episode_a) | set(train_trials.episode_b))
        dev_sides = sorted(set(dev_trials.episode_a) | set(dev_trials.episode_b))
        start = perf_counter()
        text_for_side = {side: docs_text[side] for side in [*train_sides, *dev_sides]}
        feature_cache_path = _cached_stylo_features(official, text_for_side, dest)
        with feature_cache_path.open() as stream:
            feature_cache = {key: (tags, vec) for key, tags, vec in map(json.loads, stream)}
        fitted, matrices = ss.fit_documents(
            [text_for_side[key] for key in train_sides],
            [text_for_side[key] for key in dev_sides],
            feature_cache,
        )
        documents = {
            key: matrices[text_for_side[key]] for key in [*train_sides, *dev_sides]
        }
        train_matrix = ss.pair_matrix(train_trials, documents, ss.PRIMARY)
        ref = official.build_pairwise_matrix(
            list(zip(train_trials.episode_a[:8], train_trials.episode_b[:8], strict=True)),
            documents,
            ss.PRIMARY,
        )
        if (train_matrix[:8] != ref).nnz:
            raise ValueError("StyloSpeaker pair representation differs from official helper")
        classifier = official.LogisticRegression(max_iter=1000, random_state=19)
        with threadpool_limits(limits=1):
            classifier.fit(train_matrix, train_trials.label)
            if classifier.n_iter_.max() >= 1000 or list(classifier.classes_) != [0, 1]:
                raise ValueError("Invalid StyloSpeaker fit")
            scored = ss.predict(dev_trials, documents, classifier, ss.PRIMARY)
        scored["scale"] = str(scale)
        rows.append(scored)
        timings[str(scale)] = {
            "train_speakers": len(set(row["speaker"] for row in train_entries)),
            "development_speakers": len(set(row["speaker"] for row in dev_entries)),
            "train_pairs": len(train_trials),
            "development_pairs": len(dev_trials),
            "features": int(train_matrix.shape[1]),
            "fit_predict_seconds": perf_counter() - start,
        }
        print("StyloSpeaker", scale, measures(scored), timings[str(scale)], flush=True)
        del fitted, matrices, documents, train_matrix, classifier
    return pd.concat(rows, ignore_index=True), timings


def _cached_stylo_features(official, text_for_side, dest):
    path = dest / "features.jsonl"
    expected = {ss.digest(text) for text in text_for_side.values()}
    existing = set()
    if path.exists():
        with path.open() as stream:
            existing = {json.loads(line)[0] for line in stream}
    if not expected.issubset(existing):
        ss.preprocess(official, text_for_side, dest)
    return path


def metric_rows(scored_by_model):
    rows = []
    for name, scored in scored_by_model.items():
        for scale, frame in scored.groupby("scale", sort=False):
            eer, auc = measures(frame)
            pos_gap = frame.loc[frame.label.eq(1)].apply(
                lambda row: relative_gap(row.words_a, row.words_b), axis=1
            )
            neg_gap = frame.loc[frame.label.eq(0)].apply(
                lambda row: relative_gap(row.words_a, row.words_b), axis=1
            )
            side_words = pd.concat([frame.words_a, frame.words_b], ignore_index=True)
            side_utterances = pd.concat(
                [frame.utterances_a, frame.utterances_b], ignore_index=True
            )
            rows.append(
                {
                    "model": MODEL_NAMES[name],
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
                    "utterance_count_mean": float(side_utterances.mean()),
                    "positive_relative_word_gap_mean": float(pos_gap.mean()),
                    "negative_relative_word_gap_mean": float(neg_gap.mean()),
                    "relative_gap_mean_difference": float(abs(pos_gap.mean() - neg_gap.mean())),
                    "max_relative_gap_cdf_difference": float(
                        max(abs((pos_gap <= cut).mean() - (neg_gap <= cut).mean()) for cut in np.arange(0.1, 1, 0.1))
                    ),
                }
            )
    return pd.DataFrame(rows)


def bootstrap_report(scored_by_model, draws=BOOTSTRAP_DRAWS):
    rows = []
    curves = {}
    boot_by_model = {}
    for name, scored in scored_by_model.items():
        frames = [scored[scored.scale.eq(str(scale))] for scale in SCALES]
        joint_samples = joint_speaker_bootstrap(frames, draws)
        scale_samples = {}
        for index, scale in enumerate(map(str, SCALES)):
            samples = joint_samples[:, index]
            scale_samples[scale] = samples
            low, high = np.quantile(samples, [0.025, 0.975])
            rows.append(
                {
                    "model": MODEL_NAMES[name],
                    "scale": scale,
                    "eer_ci_low": float(low),
                    "eer_ci_high": float(high),
                    "bootstrap_draws": len(samples),
                }
            )
        curves[name] = scale_samples
        matrix = joint_samples
        x = np.arange(len(SCALES), dtype=float)
        slopes = matrix @ (x - x.mean()) / np.sum((x - x.mean()) ** 2)
        adjacent_decreases = (matrix[:, 1:] < matrix[:, :-1]).sum(axis=1)
        boot_by_model[name] = {
            "slope_low": float(np.quantile(slopes, 0.025)),
            "slope_high": float(np.quantile(slopes, 0.975)),
            "observed_slope": float(
                np.polyfit(
                    x,
                    [
                        measures(scored[scored.scale.eq(str(scale))])[0]
                        for scale in SCALES
                    ],
                    1,
                )[0]
            ),
            "adjacent_decreases": int(
                sum(
                    measures(scored[scored.scale.eq(str(SCALES[i]))])[0]
                    > measures(scored[scored.scale.eq(str(SCALES[i + 1]))])[0]
                    for i in range(len(SCALES) - 1)
                )
            ),
            "bootstrap_fraction_at_least_3_decreases": float(
                np.mean(adjacent_decreases >= 3)
            ),
        }
    return pd.DataFrame(rows), boot_by_model, curves


def read_switchboard_curves():
    files = {
        "SLUAR": (SLUAR_D, "eer"),
        "StyleDistance": (STYLEDISTANCE_D, "eer"),
        "StyloSpeaker": (STYLO_D, "eer"),
    }
    curves = {}
    for model, (path, column) in files.items():
        if not path.is_file():
            raise FileNotFoundError(f"Switchboard comparison missing: {path}")
        frame = pd.read_csv(path, dtype={"scale": str})
        if model == "StyloSpeaker":
            frame = frame[frame["mode"].eq(ss.PRIMARY)]
        curves[model] = frame.set_index("scale").reindex(list(map(str, SCALES)))[column].to_numpy()
    return curves


def plot_curves(dest, metrics, intervals, switchboard_curves):
    import matplotlib.pyplot as plt

    colors = {"SLUAR": "#334c9d", "StyleDistance": "#b05122", "StyloSpeaker": "#007568"}
    labels = list(map(str, SCALES))
    fig, ax = plt.subplots(figsize=(11.5, 6), layout="constrained")
    for model, color in colors.items():
        frame = metrics[metrics.model.eq(model)].set_index("scale").reindex(labels)
        ci = intervals[intervals.model.eq(model)].set_index("scale").reindex(labels)
        ax.plot(labels, frame.eer, marker="o", color=color, linewidth=2, label=f"MonoTED · {model}")
        ax.fill_between(
            labels,
            ci.eer_ci_low.to_numpy(float),
            ci.eer_ci_high.to_numpy(float),
            color=color,
            alpha=0.15,
        )
        ax.plot(
            labels,
            switchboard_curves[model],
            marker="x",
            linestyle="--",
            color=color,
            alpha=0.65,
            label=f"Switchboard D · {model}",
        )
    ax.axhline(0.45, color="#666666", linestyle=":", linewidth=1.5, label="45% criterion")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Equal error rate (lower is better)")
    ax.set_xlabel("Non-overlapping transcript utterances per side")
    ax.set_title("MonoTED preliminary within-recording pilot vs Switchboard D")
    ax.text(
        0.01,
        0.02,
        "Shaded bands: speaker-bootstrap 95% CI. Positives share one recording; negatives do not.\n"
        "This is not cross-recording verification; topic and recording conditions are confounded.",
        transform=ax.transAxes,
        fontsize=9,
        va="bottom",
    )
    ax.grid(axis="y", alpha=0.18)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncol=2, fontsize=8, loc="upper right")
    path = dest / "eer_curves.png"
    fig.savefig(path, dpi=170)
    plt.close(fig)
    return path


def run():
    import mlflow
    import torch

    started = perf_counter()
    torch.set_num_threads(4)
    metadata, units, corpus_exclusions = load_corpus()
    speakers = sorted(value["speaker"] for value in units.values())
    rng = np.random.default_rng(SEED)
    shuffled = np.array(speakers, dtype=object)[rng.permutation(len(speakers))]
    dev_count = max(1, round(len(speakers) * STYLO_DEV_FRACTION))
    dev_speakers = set(shuffled[:dev_count])
    partitions = {
        speaker: ("development" if speaker in dev_speakers else "train")
        for speaker in speakers
    }
    if set(speakers) != set(partitions) or set(
        speaker for speaker, part in partitions.items() if part == "train"
    ) & dev_speakers:
        raise ValueError("StyloSpeaker speaker partition leakage")

    scale_data = {}
    exclusion_rows = list(corpus_exclusions)
    coverage_rows = []
    for scale in SCALES:
        entries, prefixes, document_text, excluded = make_scale_data(units, scale)
        if len(entries) < 3:
            raise ValueError(f"Insufficient eligible recordings at {scale}")
        scale_data[scale] = (entries, prefixes, document_text, excluded)
        exclusion_rows.extend(
            {"scale": str(scale), **row} for row in excluded
        )
        coverage_rows.append(
            {
                "scale": str(scale),
                "eligible_recordings": len(entries),
                "eligible_speakers": len({row["speaker"] for row in entries}),
                "train_recordings": sum(partitions[row["speaker"]] == "train" for row in entries),
                "development_recordings": sum(
                    partitions[row["speaker"]] == "development" for row in entries
                ),
                "excluded_insufficient_units": len(excluded),
                "mean_words_per_side": float(
                    np.mean([word for row in entries for word in (row["words_a"], row["words_b"])])
                ),
                "mean_units_per_side": float(
                    np.mean([count for row in entries for count in (row["utterances_a"], row["utterances_b"])])
                ),
            }
        )
    coverage = pd.DataFrame(coverage_rows)
    print("MonoTED eligible coverage\n", coverage.to_string(index=False), flush=True)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    dest = RESULTS_DIR / "monoted_within_recording" / stamp
    dest.mkdir(parents=True, exist_ok=False)
    coverage.to_csv(dest / "coverage.csv", index=False)
    pd.DataFrame(exclusion_rows).to_csv(dest / "exclusions.csv", index=False)

    scored_by_model = {}
    sluar_cache = DATA_DIR / "cache" / "sluar_monoted_within_recording"
    scored_by_model["sluar"], sluar_cost = evaluate_sluar(scale_data, sluar_cache)
    scored_by_model["styledistance"], style_cost = evaluate_styledistance(scale_data)
    scored_by_model["stylospeaker"], stylo_cost = evaluate_stylospeaker(
        partitions, scale_data, dest
    )

    for name, frame in scored_by_model.items():
        frame.to_csv(dest / f"{name}_scores.csv", index=False)
    metrics = metric_rows(scored_by_model)
    intervals, trends, _ = bootstrap_report(scored_by_model)
    metrics = metrics.merge(intervals, on=["model", "scale"], validate="one_to_one")
    metrics.to_csv(dest / "metrics.csv", index=False)
    pd.DataFrame(
        [{"model": MODEL_NAMES[name], **trend} for name, trend in trends.items()]
    ).to_csv(dest / "trend.csv", index=False)
    switchboard_curves = read_switchboard_curves()
    plot_curves(dest, metrics, intervals, switchboard_curves)

    decisions = []
    for model in MODEL_NAMES.values():
        curve = metrics[metrics.model.eq(model)].set_index("scale")
        trend_row = pd.DataFrame(
            [{"model": MODEL_NAMES[name], **value} for name, value in trends.items()]
        ).set_index("model").loc[model]
        trend_ok = trend_row.slope_high < 0 and trend_row.adjacent_decreases >= 3
        long_scale = None
        for scale in ("75", "full"):
            row = curve.loc[scale]
            if row.eer < 0.45 and row.eer_ci_high < 0.45:
                long_scale = scale
                break
        decisions.append(
            {
                "model": model,
                "decreasing_trend_supported": bool(trend_ok),
                "qualifying_75_or_full_scale": long_scale,
                "metric_criterion_met": bool(trend_ok and long_scale),
            }
        )
    report = {
        "experiment": "MonoTED within-recording transcript-style pilot",
        "interpretation": "PRELIMINARY_ONLY_NOT_CROSS_RECORDING_VERIFICATION",
        "additional_candidate_talks_used": 0,
        "additional_candidate_transcripts_accessed": 0,
        "source": "Existing MonoTED local transcripts; CC BY-NC-ND 4.0; non-commercial research only",
        "data_handling": (
            "Speaker names masked; first two sentence-like units omitted uniformly; "
            "derived text/features remain local and are not logged or distributed."
        ),
        "positive_definition": "Two sequential non-overlapping chunks from the same recording",
        "negative_definition": "Chunk A from one recording and chunk B from a different speaker/recording",
        "length_matching": (
            "One trial per recording per class; every A and B endpoint appears once in each class; "
            "Hungarian assignment minimizes mismatch between positive and negative relative word-gap."
        ),
        "topic_control": "Not available across the full corpus; topic and recording conditions remain confounded.",
        "stylo_split": {
            "seed": SEED,
            "train_speakers": sum(value == "train" for value in partitions.values()),
            "development_speakers": sum(value == "development" for value in partitions.values()),
            "speaker_disjoint": True,
            "fit": "Training-only per scale; EER on development speakers only",
        },
        "license_caveat": (
            "MonoTED is described by its source as CC BY-NC-ND 4.0 and intended for non-commercial "
            "research. No transcript excerpts or adapted text are shared. This is not a legal opinion; "
            "any distribution of derivatives or other use requires separate review."
        ),
        "model_cost": {
            "cpu_threads": 4,
            "sluar": sluar_cost,
            "styledistance": style_cost,
            "stylospeaker": stylo_cost,
        },
        "exclusions": {
            "corpus_level": len(corpus_exclusions),
            "by_scale": {
                str(scale): len(scale_data[scale][3]) for scale in SCALES
            },
        },
        "decision": decisions,
        "recommendation": "Do not infer cross-recording identity performance from this pilot.",
        "elapsed_seconds": perf_counter() - started,
        "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2),
    }
    (dest / "manifest.json").write_text(json.dumps(report, indent=2))

    mlflow.set_tracking_uri(f"sqlite:///{dest / 'mlflow.db'}")
    experiment_name = "MonoTED preliminary within-recording"
    if mlflow.get_experiment_by_name(experiment_name) is None:
        mlflow.create_experiment(
            experiment_name,
            artifact_location=(dest / "mlartifacts").as_uri(),
        )
    mlflow.set_experiment(experiment_name)
    for name in MODEL_NAMES:
        with mlflow.start_run(run_name=f"{MODEL_NAMES[name]} · within-recording"):
            mlflow.log_params(
                {
                    "corpus": "MonoTED",
                    "protocol": "within-recording preliminary",
                    "device": "cpu",
                    "scale_set": ",".join(map(str, SCALES)),
                    "seed": SEED,
                    "bootstrap_draws": BOOTSTRAP_DRAWS,
                    "speaker_name_redaction": "exact full name",
                    "opening_units_omitted": 2,
                    "topic_control": "unavailable",
                    "stylo_train_dev_speaker_disjoint": name == "stylospeaker",
                }
            )
            for row in metrics[metrics.model.eq(MODEL_NAMES[name])].to_dict("records"):
                scale = row.pop("scale")
                row.pop("model")
                mlflow.log_metrics(
                    {f"{key}_{scale}": float(value) for key, value in row.items()}
                )
            for filename in (
                "metrics.csv",
                "trend.csv",
                "coverage.csv",
                "eer_curves.png",
                "manifest.json",
            ):
                mlflow.log_artifact(str(dest / filename))

    print("Results:", dest, flush=True)
    print(metrics[["model", "scale", "eer", "eer_ci_low", "eer_ci_high", "trials", "speakers", "word_count_p50"]].to_string(index=False))
    print(pd.DataFrame(decisions).to_string(index=False))
    print("Elapsed seconds", report["elapsed_seconds"], "peak MiB", report["peak_rss_mib"])
    return dest


if __name__ == "__main__":
    run()
