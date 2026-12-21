"""Fit and evaluate StyloSpeaker on D train/development. See Notebook 17c."""

import hashlib
import json
from datetime import datetime, timezone
from importlib.metadata import version
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from src.privacy import stylospeaker as ss

PRIOR = ss.ROOT / "styledistance" / "20261221T113957Z"
SCALES = list(map(str, ss.baseline.SCALES))
NAMES = {
    ss.PRIMARY: "StyloSpeaker",
    "diffabs": "StyloSpeaker · abs only",
    "sluar": "SLUAR",
    "styledistance": "StyleDistance",
}


def compare(dest, metrics, prior=PRIOR):
    """Assert trial parity and score the same balanced auxiliary pairs for all three attackers."""
    dev, ep, _ = ss.load_data("development")
    matched = ss.match_training(dev, ep)
    manifest = json.loads((prior / "manifest.json").read_text())
    local = hashlib.sha256(
        (ss.ROOT / ss.baseline.FROZEN["D"][0] / "config.json").read_bytes()
    ).hexdigest()
    scores = {}
    rows = []

    def check(frame):
        pd.testing.assert_frame_equal(
            frame[dev.columns].reset_index(drop=True), dev.reset_index(drop=True)
        )

    for row in metrics.itertuples():
        n = str(row.scale)
        frame = pd.read_csv(dest / f"{row.mode}_{n}_scores.csv")
        check(frame)
        extra = pd.read_csv(dest / f"{row.mode}_{n}_controlled.csv")
        pd.testing.assert_frame_equal(extra[matched.columns], matched)
        np.testing.assert_allclose(ss.measures(frame), [row.eer, row.roc_auc], atol=1e-8)
        np.testing.assert_allclose(
            ss.measures(extra), [row.controlled_eer, row.controlled_auc], atol=1e-8
        )
        rows.append([row.mode, n, row.eer, row.roc_auc, row.controlled_eer, row.controlled_auc])
        if n == "75":
            scores[row.mode] = frame.score.to_numpy()
    for name in ("sluar", "styledistance"):
        if manifest[name]["params"]["config_sha256"] != local:
            raise ValueError("Different D snapshot in prior run")
        frozen = pd.read_csv(prior / name / "scores.csv", dtype={"scale": str})
        with np.load(prior / name / "embeddings.npz", allow_pickle=False) as data:
            np.testing.assert_array_equal(data["episodes"], ep.index.to_numpy())
            for n in SCALES:
                frame = frozen[frozen.scale.eq(n)].rename(columns={"cosine": "score"})
                check(frame)
                vectors = data[n]

                def cosine(pairs):
                    return np.einsum(
                        "ij,ij->i",
                        vectors[ep.index.get_indexer(pairs.episode_a)],
                        vectors[ep.index.get_indexer(pairs.episode_b)],
                    )

                np.testing.assert_allclose(cosine(frame), frame.score, atol=1e-6, rtol=0)
                extra = matched.assign(score=cosine(matched))
                rows.append([name, n, *ss.measures(frame), *ss.measures(extra)])
                if n == "75":
                    scores[name] = frame.score.to_numpy()
    result = pd.DataFrame(
        rows, columns=["model", "scale", "eer", "roc_auc", "controlled_eer", "controlled_auc"]
    )
    result.to_csv(dest / "comparison.csv", index=False)
    return result, dev, ep, scores


def speaker_bootstrap(dev, ep, scores, draws=2000):
    """Resample speakers jointly across attackers while holding fitted models fixed."""
    speakers, idx = np.unique(ep.speaker, return_inverse=True)
    index = dict(zip(ep.index, idx, strict=True))
    a = dev.episode_a.map(index).to_numpy()
    b = dev.episode_b.map(index).to_numpy()
    y = dev.label.to_numpy()
    rng = np.random.default_rng(42)
    boot = []
    for _ in range(draws):
        counts = np.bincount(
            rng.integers(len(speakers), size=len(speakers)), minlength=len(speakers)
        )
        weights = np.where(a == b, counts[a], counts[a] * counts[b])
        if not weights[y == 0].any() or not weights[y == 1].any():
            continue
        row = {}
        for name, values in scores.items():
            fpr, tpr, _ = roc_curve(y, values, sample_weight=weights)
            fnr = 1 - tpr
            k = np.argmin(abs(fpr - fnr))
            row[name] = (fpr[k] + fnr[k]) / 2
        boot.append(row)
    estimates = pd.DataFrame(boot)
    estimates["primary_minus_sluar"] = estimates[ss.PRIMARY] - estimates.sluar
    estimates["primary_minus_styledistance"] = estimates[ss.PRIMARY] - estimates.styledistance
    return estimates.quantile([0.025, 0.975]).T.set_axis(["low", "high"], axis=1)


def plot(dest, results):
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    fig = Figure(figsize=(12.5, 5.2), layout="constrained")
    axes = fig.subplots(1, 2, sharey=True)
    for ax, key, title in zip(
        axes,
        ["eer", "controlled_eer"],
        ["Frozen hard trials  ·  1,430", "Matched cross-topic controls  ·  594"],
        strict=True,
    ):
        ax.axhline(0.5, color="#7e8796", ls=":", lw=1.4)
        ax.axhline(0.3, color="#a8b2c1", ls="--", lw=1)
        for name, color in zip(NAMES, ["#007568", "#68a79d", "#b05122", "#334c9d"], strict=True):
            vals = results[results.model.eq(name)].set_index("scale").loc[SCALES, key]
            ax.plot(
                SCALES,
                vals,
                marker="o",
                label=NAMES[name],
                color=color,
                ls="--" if name == "diffabs" else "-",
                lw=2.7 if name == ss.PRIMARY else 1.7,
            )
        ax.set_title(title, loc="left")
        ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.set_ylim(min(0.26, results[key].min() - 0.03), max(0.7, results[key].max() + 0.03))
        ax.set_xlabel("Dialogue acts per side")
        ax.grid(axis="y", alpha=0.15)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Equal error rate  ·  lower is better")
    axes[0].legend(frameon=False, loc="lower left", ncol=2, fontsize=9)
    fig.suptitle(
        "Switchboard D development   /   Speaker verification by transcript length", weight="bold"
    )
    fig.savefig(dest / "eer.png", dpi=160)


def report(dest, metrics, prior=PRIOR):
    import mlflow

    ss.load_official()
    recognition = ss.controlled_recognition(dest)
    (dest / "recognition75.json").write_text(json.dumps(recognition, indent=2))
    comparison, dev, ep, scores = compare(dest, metrics, prior)
    plot(dest, comparison)
    intervals = speaker_bootstrap(dev, ep, scores)
    intervals.to_csv(dest / "bootstrap75.csv")
    output = dest.parent.resolve()
    mlflow.set_tracking_uri(f"sqlite:///{output / 'mlflow.db'}")
    experiment = "Switchboard D development · StyloSpeaker"
    if mlflow.get_experiment_by_name(experiment) is None:
        mlflow.create_experiment(experiment, artifact_location=(output / "artifacts").as_uri())
    mlflow.set_experiment(experiment)
    coverage = json.loads((dest / "coverage.json").read_text())
    config = (ss.ROOT / ss.baseline.FROZEN["D"][0] / "config.json").read_bytes()
    info = {}
    for mode in ss.VARIANTS:
        with mlflow.start_run(run_name=f"{mode} · {dest.name}") as run:
            params = dict(
                **coverage,
                attacker="StyloSpeaker",
                source_revision=ss.REVISION,
                pairing=mode,
                primary=mode == ss.PRIMARY,
                protocol="D",
                train="train",
                evaluation="development",
                config_sha256=hashlib.sha256(config).hexdigest(),
                device="cpu",
                stanza=version("stanza"),
                pos="combined_nocharlm",
                textstat=version("textstat"),
                sklearn=version("scikit-learn"),
                normalization="frozen normalized dialogue acts, space joined",
                min_df=0.1,
                max_features_per_family=2000,
                ngrams="char 3-6, token and POS 1-3",
                classifier="logistic L2 C=1 max_iter=1000 seed=19",
                topic_control="within exact topic pairs, maximum endpoint-preserving reassignment",
                prior_run=prior.name,
                scales=SCALES,
            )
            mlflow.log_params(params)
            if mode == ss.PRIMARY:
                mlflow.log_metrics({"recognition75_" + k: float(v) for k, v in recognition.items()})
                mlflow.log_artifact(str(dest / "recognition75.json"))
            for row in metrics[metrics["mode"] == mode].to_dict("records"):
                scale = row.pop("scale")
                row.pop("mode")
                mlflow.log_metrics({f"{k}_{scale}": float(v) for k, v in row.items()})
            mlflow.log_metrics({f"eer75_{k}": v for k, v in intervals.loc[mode].items()})
            for file in [
                "eer.png",
                "metrics.csv",
                "coverage.json",
                "comparison.csv",
                "bootstrap75.csv",
            ]:
                mlflow.log_artifact(str(dest / file))
            info[mode] = dict(run_id=run.info.run_id, params=params)
    (dest / "manifest.json").write_text(json.dumps(info, indent=2))
    print(comparison.to_string(index=False))
    print(intervals)


def run(prior=PRIOR):
    import torch

    start = perf_counter()
    torch.set_num_threads(4)
    dest = ss.ROOT / "stylospeaker" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    dest.mkdir(parents=True)
    print(dest, flush=True)
    ss.preprocess(ss.load_official(), ss.cohort()[-1], dest)
    metrics = ss.fit_all(dest)
    report(dest, metrics, prior)
    print("Elapsed seconds", perf_counter() - start)
    return dest


if __name__ == "__main__":
    run()
