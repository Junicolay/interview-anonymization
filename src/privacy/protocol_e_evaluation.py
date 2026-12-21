"""Frozen Protocol E evaluation for three Switchboard attackers."""

import hashlib
import json
import resource
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from src.privacy import protocol_e as e
from src.privacy import stylospeaker as ss
from src.privacy import switchboard_baseline as baseline

SCALES = tuple(map(str, baseline.SCALES))
PRIOR = ss.ROOT / "styledistance" / "20261221T113957Z"
STYLO_PRIOR = ss.ROOT / "stylospeaker" / "20261221T115608Z"
NAMES = {"sluar": "SLUAR", "styledistance": "StyleDistance", "stylospeaker": "StyloSpeaker"}


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def e_prefixes(split, trials, ep):
    """Build exact frozen normalized prefixes from the pinned D source snapshot."""
    directory = ss.ROOT / ss.baseline.FROZEN["D"][0]
    source = pd.read_csv(
        directory / "source_segments.csv",
        keep_default_na=False,
        usecols=["episode", "partition", "position", "cleaned", "normalized"],
    )
    selected = source[
        source.partition.eq(split) & source.episode.isin(baseline.sides(trials))
    ].sort_values(["episode", "position"])
    prefixes = {}
    used = set(baseline.sides(trials))
    for episode, frame in selected.groupby("episode", sort=True):
        texts = tuple(map(baseline.normalize_trial, frame.cleaned))
        if texts != tuple(frame.normalized):
            raise ValueError(f"Source mismatch: {episode}")
        if list(frame.position) != list(range(1, len(texts) + 1)):
            raise ValueError(f"Position mismatch: {episode}")
        for scale in baseline.SCALES:
            prefixes[episode, scale] = texts if scale == "full" else texts[:scale]
    if set(prefixes).difference((k, n) for k in used for n in baseline.SCALES):
        raise ValueError("Unexpected prefix key")
    if any((k, n) not in prefixes for k in used for n in baseline.SCALES):
        raise ValueError("Missing E source prefix")
    if pd.Index(sorted(used)).difference(selected.episode.unique()).any():
        raise ValueError("Missing E inventory source")
    return prefixes


def eer(y, score, weights=None):
    fpr, tpr, _ = roc_curve(y, score, sample_weight=weights)
    fnr = 1 - tpr
    i = int(np.argmin(abs(fpr - fnr)))
    return float((fpr[i] + fnr[i]) / 2), float(baseline.script("evaluate_matched_trials").auc_eer(y, score)[0])


def cached_embedding_scores(trials, ep, prefixes, name):
    folder = PRIOR / name
    with np.load(folder / "embeddings.npz", allow_pickle=False) as data:
        episodes = data["episodes"].tolist()
    episode_index = {episode: i for i, episode in enumerate(episodes)}
    used = baseline.sides(trials)
    missing = used.difference(episodes)
    extras = {}
    if missing:
        if name == "sluar":
            from tempfile import TemporaryDirectory
            from src.privacy import sluar, sluar_prefixes
            bundle = sluar.load_sluar_model(device="cpu", local_files_only=True)
            subset = {
                (episode, scale): prefixes[episode, scale]
                for episode in missing
                for scale in baseline.SCALES
            }
            with TemporaryDirectory() as cache:
                values, _ = sluar_prefixes.embed(
                    bundle, subset, Path(cache), 64, dynamic_padding=True
                )
            extras = {
                (episode, scale): values[episode, scale]
                for episode in missing
                for scale in baseline.SCALES
            }
        else:
            from src.privacy import styledistance as sd
            model = sd.load_model()
            subset = {
                (episode, scale): prefixes[episode, scale]
                for episode in missing
                for scale in baseline.SCALES
            }
            values, _, _ = sd.embed(model, subset)
            extras = {
                (episode, scale): values[episode, scale]
                for episode in missing
                for scale in baseline.SCALES
            }
    rows = []
    for scale in baseline.SCALES:
        n = str(scale)
        with np.load(folder / "embeddings.npz", allow_pickle=False) as data:
            matrix = data[n]
        vectors = {
            episode: matrix[episode_index[episode]]
            for episode in used.intersection(episodes)
        }
        if missing:
            vectors.update(
                {episode: extras[episode, scale] for episode in missing}
            )
        a = np.stack([vectors[k] for k in trials.episode_a])
        b = np.stack([vectors[k] for k in trials.episode_b])
        score = np.einsum("ij,ij->i", a, b)
        rows.append(trials.assign(scale=n, cosine=score))
    result = pd.concat(rows, ignore_index=True)
    return result


def stylospeaker_scores(trials, ep, prefixes):
    import torch
    from threadpoolctl import threadpool_limits

    torch.set_num_threads(4)
    official = ss.load_official()
    train_trials, train_ep = e.verify()["train"]
    train_prefixes = e_prefixes("train", train_trials, train_ep)
    train_ids = sorted(baseline.sides(train_trials))
    dev_ids = sorted(baseline.sides(trials))
    text = {}
    for episode in [*train_ids, *dev_ids]:
        source = train_prefixes if episode in train_ep.index else prefixes
        for scale in baseline.SCALES:
            text[episode, scale] = " ".join(source[episode, scale])
    with (STYLO_PRIOR / "features.jsonl").open() as f:
        cache = {key: (tags, vec) for key, tags, vec in map(json.loads, f)}
    cache_text = {t for (k, n), t in text.items()}
    # E development and training texts must already be present in the reusable extraction cache.
    missing_texts = {
        key: value
        for key, value in text.items()
        if ss.digest(value) not in cache
    }
    if missing_texts:
        ss.preprocess(official, missing_texts, STYLO_PRIOR)
        with (STYLO_PRIOR / "features.jsonl").open() as f:
            cache = {key: (tags, vec) for key, tags, vec in map(json.loads, f)}
    if not set(ss.digest(t) for t in cache_text).issubset(cache):
        raise ValueError("Incomplete StyloSpeaker feature cache")

    rows = []
    for scale in baseline.SCALES:
        fitted, matrix_by_text = ss.fit_documents(
            [text[k, scale] for k in train_ids],
            [text[k, scale] for k in dev_ids],
            cache,
        )
        docs = {
            k: matrix_by_text[text[k, scale]]
            for k in [*train_ids, *dev_ids]
        }
        clf = official.LogisticRegression(max_iter=1000, random_state=19)
        matrix = ss.pair_matrix(train_trials, docs, ss.PRIMARY)
        clf.fit(matrix, train_trials.label)
        if clf.n_iter_.max() >= 1000 or list(clf.classes_) != [0, 1]:
            raise ValueError("Invalid E StyloSpeaker fit")
        with threadpool_limits(limits=1):
            scored = ss.predict(trials, docs, clf, ss.PRIMARY)
        rows.append(scored.assign(scale=str(scale)))
    return pd.concat(rows, ignore_index=True)


def speaker_bootstrap(trials, ep, scores, draws=5000):
    """Resample speakers, weighting E quartet trials by the two speaker counts."""
    speakers = np.array(sorted(ep.speaker.unique()))
    speaker_index = dict(zip(speakers, range(len(speakers)), strict=True))
    sa = trials.episode_a.map(ep.speaker).map(speaker_index).to_numpy()
    sb = trials.episode_b.map(ep.speaker).map(speaker_index).to_numpy()
    y = trials.label.to_numpy()
    rng = np.random.default_rng(42)
    boot = {name: [] for name in scores}
    identity = {name: [] for name in scores}
    curves = {name: [] for name in scores}

    quartet_speakers = []
    winners = {}
    for name, frame in scores.items():
        winners[name] = {}
        for scale in baseline.SCALES:
            n = str(scale)
            subset = frame[frame.scale.eq(n)].reset_index(drop=True)
            winners[name][n] = np.array([
                (
                    (g.iloc[:2].score if "score" in g else g.iloc[:2].cosine).sum()
                    >
                    (g.iloc[2:].score if "score" in g else g.iloc[2:].cosine).sum()
                ) + 0.5 * (
                    (g.iloc[:2].score if "score" in g else g.iloc[:2].cosine).sum()
                    ==
                    (g.iloc[2:].score if "score" in g else g.iloc[2:].cosine).sum()
                )
                for _, g in subset.groupby("quartet", sort=False)
            ], dtype=float)
    for _, g in trials.groupby("quartet", sort=False):
        a = speaker_index[g.iloc[0].episode_a and ep.at[g.iloc[0].episode_a, "speaker"]]
        b = speaker_index[g.iloc[0].episode_b and ep.at[g.iloc[0].episode_b, "speaker"]]
        quartet_speakers.append((a, b))
    quartet_speakers = np.array(quartet_speakers)

    for _ in range(draws):
        counts = np.bincount(rng.integers(len(speakers), size=len(speakers)), minlength=len(speakers))
        weights = counts[sa] * counts[sb]
        if not weights[y == 0].any() or not weights[y == 1].any():
            continue
        quartet_weights = counts[quartet_speakers[:, 0]] * counts[quartet_speakers[:, 1]]
        for name, frame in scores.items():
            curve = []
            for scale in baseline.SCALES:
                n = str(scale)
                subset = frame[frame.scale.eq(n)].reset_index(drop=True)
                value = subset.score.to_numpy() if "score" in subset else subset.cosine.to_numpy()
                fpr, tpr, _ = roc_curve(y, value, sample_weight=weights)
                fnr = 1 - tpr
                i = int(np.argmin(abs(fpr - fnr)))
                sample_eer = (fpr[i] + fnr[i]) / 2
                boot[name].append((n, sample_eer))
                curve.append(sample_eer)
                if n in ("75", "full"):
                    identity[name].append((n, np.average(winners[name][n], weights=quartet_weights)))
            curves[name].append(curve)
    rows = []
    for name, values in boot.items():
        temp = pd.DataFrame(values, columns=["scale", "eer"])
        for scale, group in temp.groupby("scale"):
            low, high = np.quantile(group.eer, [0.025, 0.975])
            rows.append({"model": NAMES[name], "scale": scale, "eer_low": low, "eer_high": high})
    identity_rows = []
    for name, values in identity.items():
        temp = pd.DataFrame(values, columns=["scale", "win_rate"])
        for scale, group in temp.groupby("scale"):
            lo = np.quantile(group.win_rate, 1 - 0.05 / 6)
            identity_rows.append({"model": NAMES[name], "scale": scale, "win_low_bonf": lo, "win_mean": group.win_rate.mean()})
    trend_rows = []
    x = np.arange(len(baseline.SCALES), dtype=float)
    for name, values in curves.items():
        matrix = np.asarray(values)
        slopes = matrix @ (x - x.mean()) / np.sum((x - x.mean()) ** 2)
        decreases = np.mean(matrix[:, 1:] < matrix[:, :-1], axis=0)
        clear = np.mean(np.sum(matrix[:, 1:] < matrix[:, :-1], axis=1) >= 3)
        trend_rows.append({
            "model": NAMES[name],
            "slope_low": np.quantile(slopes, 0.025),
            "slope_high": np.quantile(slopes, 0.975),
            "decrease_rates": json.dumps(decreases.tolist()),
            "clear_trend_boot_fraction": float(clear),
            "boot_samples": len(slopes),
        })
    return pd.DataFrame(rows), pd.DataFrame(identity_rows), pd.DataFrame(trend_rows)


def plot(dest, metrics, dmetrics):
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    fig = Figure(figsize=(12, 5), layout="constrained")
    ax = fig.subplots()
    colors = {"SLUAR": "#334c9d", "StyleDistance": "#b05122", "StyloSpeaker": "#007568"}
    for name in ("SLUAR", "StyleDistance", "StyloSpeaker"):
        values = metrics[metrics["model"].eq(name)].set_index("scale").reindex(list(SCALES))
        ax.plot(SCALES, values.eer, marker="o", label=name, color=colors[name], lw=2)
    for name, values in dmetrics.items():
        ax.plot(SCALES, values, marker="x", ls="--", alpha=0.45, label=f"D · {name}")
    ax.axhline(0.45, color="#7e8796", ls=":", lw=1.5)
    ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
    ax.set_xlabel("Utterances / dialogue acts")
    ax.set_ylabel("Equal error rate")
    ax.set_title("Switchboard E development  ·  topic-matched")
    ax.legend(frameon=False, ncol=2)
    ax.grid(axis="y", alpha=0.15)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(dest / "eer_curves.png", dpi=160)


def run(dest=None, draws=5000):
    import mlflow

    start = perf_counter()
    datasets = e.verify()
    trials, ep = datasets["development"]
    prefixes = e_prefixes("development", trials, ep)

    cached = {}
    for name in ("sluar", "styledistance"):
        frame = cached_embedding_scores(trials, ep, prefixes, name)
        frame = frame.rename(columns={"cosine": "score"})
        cached[name] = frame
    cached["stylospeaker"] = stylospeaker_scores(trials, ep, prefixes)
    for name, frame in cached.items():
        frame["scale"] = frame.scale.astype(str)

    metrics = []
    for name, frame in cached.items():
        for scale, group in frame.groupby("scale", sort=False):
            value = group.score.to_numpy() if "score" in group else group.cosine.to_numpy()
            auc, eer_value = baseline.script("evaluate_matched_trials").auc_eer(
                group.label.to_numpy(), value
            )
            metrics.append({
                "model": NAMES[name], "scale": scale, "eer": eer_value,
                "roc_auc": auc,
                "trials": len(group), "positives": int(group.label.sum()),
            })
    metrics = pd.DataFrame(metrics)

    boot, identity, trend = speaker_bootstrap(trials, ep, cached)
    metrics = metrics.merge(boot, on=["model", "scale"], validate="one_to_one")

    if dest is None:
        dest = ss.ROOT / "protocol_e" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    dest.mkdir(parents=True, exist_ok=False)
    metrics.to_csv(dest / "metrics.csv", index=False)
    identity.to_csv(dest / "identity.csv", index=False)
    trend.to_csv(dest / "trend.csv", index=False)
    decisions = []
    for name in NAMES.values():
        curve = trend[trend["model"].eq(name)]
        trend_ok = bool(
            not curve.empty
            and curve.iloc[0]["slope_high"] < 0
            and curve.iloc[0]["clear_trend_boot_fraction"] >= 0.5
        )
        qualifying = []
        for scale in ("75", "full"):
            row = metrics[(metrics["model"].eq(name)) & (metrics["scale"].eq(scale))]
            ident = identity[(identity["model"].eq(name)) & (identity["scale"].eq(scale))]
            threshold_ok = bool(
                not row.empty
                and row.iloc[0]["eer"] < 0.45
                and row.iloc[0]["eer_high"] < 0.45
            )
            identity_ok = bool(
                not ident.empty
                and ident.iloc[0]["win_low_bonf"] > 0.5
            )
            if threshold_ok and identity_ok:
                qualifying.append(scale)
        decisions.append({
            "model": name,
            "trend_ok": trend_ok,
            "qualifying_long_scales": qualifying,
            "go": trend_ok and bool(qualifying),
        })
    decision = {
        "recommendation": "GO" if any(x["go"] for x in decisions) else "NO-GO",
        "criterion": "trend + EER < 45% at 75/full + identity evidence",
        "attacker_decisions": decisions,
    }
    (dest / "decision.json").write_text(json.dumps(decision, indent=2))

    dmetrics = {}
    for label, file in [
        ("SLUAR", PRIOR / "sluar" / "metrics.csv"),
        ("StyleDistance", PRIOR / "styledistance" / "metrics.csv"),
    ]:
        d = pd.read_csv(file, dtype={"scale": str})
        dmetrics[label] = d.set_index("scale").reindex(list(SCALES))["eer"].to_numpy()
    dstylo = pd.read_csv(STYLO_PRIOR / "metrics.csv")
    dmetrics["StyloSpeaker"] = (
        dstylo[dstylo["mode"].eq(ss.PRIMARY)]
        .set_index("scale")
        .reindex(list(SCALES))["eer"]
        .to_numpy()
    )
    plot(dest, metrics, dmetrics)

    manifest = {
        "protocol": "E",
        "protocol_sha256": _digest(e.PIN),
        "attacker_code_sha256": _digest(Path(__file__)),
        "prior_embedders": str(PRIOR),
        "prior_stylospeaker": str(STYLO_PRIOR),
        "splits": ["development"],
        "scales": SCALES,
        "bootstrap_draws": draws,
        "device": "cpu",
        "elapsed_s": perf_counter() - start,
        "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        / (1024**2 if sys.platform == "darwin" else 1024),
    }
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2))

    tracking = ss.ROOT / "mlflow.db"
    mlflow.set_tracking_uri(f"sqlite:///{tracking}")
    experiment = "Switchboard E development · Topic-matched"
    if mlflow.get_experiment_by_name(experiment) is None:
        mlflow.create_experiment(experiment, artifact_location=(ss.ROOT / "artifacts").as_uri())
    mlflow.set_experiment(experiment)
    for name in NAMES:
        with mlflow.start_run(run_name=f"{NAMES[name]} · Protocol E"):
            mlflow.log_params({
                "protocol": "E",
                "evaluation": "development",
                "device": "cpu",
                "bootstrap": draws,
                "protocol_sha256": manifest["protocol_sha256"],
            })
            for row in metrics[metrics.model.eq(NAMES[name])].to_dict("records"):
                scale = row.pop("scale")
                mlflow.log_metrics({f"{k}_{scale}": float(v) for k, v in row.items() if isinstance(v, (int, float))})
            for file in ("metrics.csv", "identity.csv", "trend.csv", "decision.json", "eer_curves.png", "manifest.json"):
                mlflow.log_artifact(str(dest / file))

    return dest, metrics, identity


if __name__ == "__main__":
    run()
