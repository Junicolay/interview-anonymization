"""Run the D development smoke check before the two full CPU workers."""

import json
import resource
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from scripts.diagnose_switchboard_sluar import diagnostic_directory, audit_scores
from src.paths import RESULTS_DIR
from src.privacy import sluar, sluar_prefixes, styledistance as sd, switchboard_baseline as baseline

ROOT = RESULTS_DIR / "switchboard"


def development(smoke=False):
    # Frozen CSVs are shared across partitions. Project development rows before parsing.
    directory = diagnostic_directory(ROOT)
    with TemporaryDirectory() as temp:
        d = Path(temp) / directory.name
        d.mkdir()
        for name in ("trials.csv", "episodes.csv", "source_segments.csv"):
            with (directory / name).open("rb") as src, (d / name).open("wb") as dst:
                dst.write(next(src))
                for line in src:
                    partition = (
                        line.split(b",", 2)[1] if name == "trials.csv" else line.rsplit(b",", 2)[-2]
                    )
                    if partition == b"development":
                        dst.write(line)
        trials, scales, prefixes = baseline.prepare(Path(temp), full_cohort=not smoke)
        episodes = (
            pd.read_csv(d / "episodes.csv")
            .set_index("episode", drop=False)
            .loc[sorted(baseline.sides(trials))]
        )
    if len(trials) != (4 if smoke else 1430) or not episodes.partition.eq("development").all():
        raise ValueError("Unexpected D development sample")
    if not smoke:
        if trials.label.sum() != 715 or len(episodes) != 354:
            raise ValueError("Unexpected D development coverage")
        for key, count in episodes.segments.items():
            if len(prefixes[key, "full"]) != count:
                raise ValueError("Incomplete development source")
    return trials, scales, prefixes, episodes


def worker(name, dest):
    torch.set_num_threads(4)
    smoke = name == "smoke"
    trials, scales, prefixes, episodes = development(smoke)
    start = perf_counter()
    if name == "sluar":
        bundle = sluar.load_sluar_model(device="cpu", local_files_only=True)
        loaded = perf_counter()
        with TemporaryDirectory() as cache:
            vectors, stats = sluar_prefixes.embed(
                bundle, prefixes, Path(cache), 64, dynamic_padding=True
            )
        counts = {key: len(p) for key, p in prefixes.items()}
    else:
        model = sd.load_model()
        loaded = perf_counter()
        vectors, counts, stats = sd.embed(model, prefixes)
        if smoke:
            from sentence_transformers.util import cos_sim

            direct = model.encode(
                [" ".join(p) for p in prefixes.values()], batch_size=1, device="cpu"
            )
            matrix = np.stack([vectors[p] for p in prefixes.values()])
            error = np.max(abs(cos_sim(direct, direct).numpy() - matrix @ matrix.T))
            print("Native cosine max error", error)
            np.testing.assert_allclose(error, 0, atol=1e-5)
    end = perf_counter()
    stats.update(
        load_s=loaded - start,
        inference_s=end - loaded,
        peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        / (1024**2 if sys.platform == "darwin" else 1024),
    )
    print(name, stats, flush=True)
    scores, metrics = baseline.score(trials, scales, prefixes, vectors)
    audit_scores(trials, episodes, prefixes, vectors, scores)
    print(metrics, flush=True)
    if not smoke:
        folder = dest / name
        folder.mkdir()
        np.savez_compressed(
            folder / "embeddings.npz",
            episodes=episodes.episode.to_numpy(dtype=str),
            **{
                str(n): np.stack([vectors[prefixes[key, n]] for key in episodes.episode])
                for n in scales
            },
        )
        scores.to_csv(folder / "scores.csv", index=False)
        metrics.to_csv(folder / "metrics.csv", index=False)
        pd.DataFrame(
            [(key, n, c) for (key, n), c in counts.items()], columns=["episode", "scale", "inputs"]
        ).to_csv(folder / "inputs.csv", index=False)
        (folder / "cost.json").write_text(json.dumps(stats, indent=2))


MODELS = ("sluar", "styledistance")
LABELS = {"sluar": "SLUAR", "styledistance": "StyleDistance"}


def paired_bootstrap(ranks, draws=10000):
    """Equal anchor-speaker weight, common draws across methods. Candidate pool fixed."""
    if ranks.empty or ranks.isna().any().any():
        raise ValueError("Unpaired ranks")
    means = ranks.groupby(level="speaker").mean()
    values = means.to_numpy()
    samples = np.random.default_rng(42).integers(len(means), size=(draws, len(means)))
    boot = values[samples].mean(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975], axis=0)
    rates = values.mean(axis=0)
    delta_lo, delta_hi = np.quantile(boot - boot[:, [0]], [0.025, 0.975], axis=0)
    return pd.DataFrame(
        dict(
            anchors=len(means),
            rank_pairs=len(ranks),
            win_rate=rates,
            win_low=lo,
            win_high=hi,
            delta=rates - rates[0],
            delta_low=delta_lo,
            delta_high=delta_hi,
        ),
        index=means.columns,
    )


def topic_auc(episodes, matrix):
    """Rank same-topic vs different-topic pairs among unrelated speakers and calls."""
    from sklearn.metrics import roc_auc_score

    i, j = np.triu_indices(len(matrix), 1)

    def same(field):
        x = episodes[field].to_numpy()
        return x[i] == x[j]

    keep = ~same("speaker") & ~same("conversation")
    return roc_auc_score(same("topic")[keep], (matrix @ matrix.T)[i[keep], j[keep]])


def evaluate(dest):
    from scripts.diagnose_switchboard_sluar import controls, matched_controls
    from scripts.experiment_switchboard_segmentation import matched_ranks

    trials, scales, prefixes, episodes = development()
    rows = []
    ranks = {n: {} for n in scales}
    scores_by_model = {}
    for name in MODELS:
        folder = dest / name
        scores = pd.read_csv(folder / "scores.csv", dtype={"scale": str})
        scores_by_model[name] = scores
        counts = pd.read_csv(folder / "inputs.csv", dtype={"scale": str})
        with np.load(folder / "embeddings.npz", allow_pickle=False) as data:
            np.testing.assert_array_equal(data["episodes"], episodes.episode.to_numpy())
            for n in scales:
                matrix = data[str(n)]
                np.testing.assert_allclose(np.linalg.norm(matrix, axis=1), 1, atol=1e-5)
                vectors = {
                    prefixes[key, n]: v for key, v in zip(episodes.episode, matrix, strict=True)
                }
                group = scores[scores.scale.eq(str(n))].copy()
                group["scale"] = n
                audit_scores(trials, episodes, prefixes, vectors, group)
                auc, eer = baseline.script("evaluate_matched_trials").auc_eer(
                    group.label.values, group.cosine.values
                )
                inputs = counts[counts.scale.eq(str(n))].inputs
                pos = group[group.label.eq(1)].cosine
                neg = group[group.label.eq(0)].cosine
                ranks[n][name] = matched_ranks(episodes, matrix)
                rows.append(
                    dict(
                        model=name,
                        scale=str(n),
                        roc_auc=auc,
                        eer=eer,
                        positive_mean=pos.mean(),
                        negative_mean=neg.mean(),
                        positive_sd=pos.std(),
                        negative_sd=neg.std(),
                        multi_input=int((inputs > 1).sum()),
                        max_inputs=int(inputs.max()),
                        topic_auc=topic_auc(episodes, matrix),
                        **controls(episodes, prefixes, vectors, n),
                        **matched_controls(episodes, prefixes, vectors, n),
                    )
                )
    rates = pd.concat(
        [
            paired_bootstrap(pd.concat(ranks[n], axis=1))
            .rename_axis("model")
            .reset_index()
            .assign(scale=str(n))
            for n in scales
        ]
    )
    comparison = pd.DataFrame(rows).merge(rates, on=["model", "scale"], validate="one_to_one")
    comparison.to_csv(dest / "comparison.csv", index=False)
    plot(dest, comparison, scores_by_model)
    return comparison


def plot(dest, metrics, scores):
    from matplotlib.figure import Figure
    from sklearn.metrics import roc_curve
    from matplotlib.ticker import PercentFormatter

    colors = ["#ac4c23", "#006c79"]
    scales = metrics.scale.unique()
    fig = Figure(figsize=(13, 7), layout="constrained")
    axes = fig.subplots(2, 3, sharex=True, sharey=True)
    for ax, n in zip(axes.flat, scales, strict=True):
        ax.plot([0, 1], [0, 1], ls="--", lw=1, color="#9ba3b1")
        for name, c in zip(MODELS, colors, strict=True):
            g = scores[name].query("scale == @n")
            fpr, tpr, _ = roc_curve(g.label, g.cosine)
            auc = metrics.query("model == @name and scale == @n").roc_auc.item()
            ax.plot(fpr, tpr, color=c, label=f"{LABELS[name]}  {auc:.3f}", lw=1.7)
        ax.set_title(f"{n} dialogue acts" if n != "full" else "Full side", loc="left")
        ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.supxlabel("False positive rate")
    fig.supylabel("True positive rate")
    fig.suptitle("D development   /   Hard-trial ROC curves and AUC", weight="bold")
    fig.savefig(dest / "roc.png", dpi=150)
    fig = Figure(figsize=(14, 8), layout="constrained")
    axes = fig.subplots(4, 3)
    for row, name in enumerate(MODELS):
        frame = scores[name]
        bins = np.linspace(frame.cosine.min() - 1e-6, frame.cosine.max() + 1e-6, 34)
        for ax, n in zip(axes[row * 2 : row * 2 + 2].flat, scales, strict=True):
            g = frame[frame.scale.eq(n)]
            for label, c in enumerate(["#8050a2", "#087b6a"]):
                x = g.loc[g.label.eq(label), "cosine"]
                ax.hist(
                    x,
                    bins=bins,
                    color=c,
                    histtype="stepfilled",
                    alpha=0.48,
                    weights=np.full(len(x), 1 / len(x)),
                    label=["Different", "Same"][label],
                )
                ax.axvline(x.mean(), color=c, lw=1.2)
            ax.set_title(f"{LABELS[name]}   /   {n}", loc="left", fontsize=10)
            ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
            if n == "5":
                ax.legend(frameon=False, fontsize=8)
    fig.suptitle(
        "Cosine distributions by speaker identity   /   Vertical lines mark means", weight="bold"
    )
    fig.supxlabel("Cosine similarity (common bins within each model)")
    fig.supylabel("Share of class")
    fig.savefig(dest / "distributions.png", dpi=150)
    fig = Figure(figsize=(13, 4.4), layout="constrained")
    axes = fig.subplots(1, 3)
    for ax, (field, title) in zip(
        axes,
        [
            ("cross_topic_auc", "Cross-topic speaker AUC"),
            ("topic_auc", "Topic AUC across speakers"),
            ("win_rate", "Topic-controlled recognition"),
        ],
        strict=True,
    ):
        ax.axhline(0.5, color="#9ba3b1", ls="--")
        for i, (name, c) in enumerate(zip(MODELS, colors, strict=True)):
            g = metrics[metrics.model.eq(name)]
            x = np.arange(len(g)) + (i - 0.5) * 0.13
            ax.plot(x, g[field], color=c, marker="o", label=LABELS[name])
            if field == "win_rate":
                ax.vlines(x, g.win_low, g.win_high, color=c)
        ax.set_xticks(range(len(scales)), scales)
        ax.set_title(title, loc="left", fontsize=11)
        ax.grid(axis="y", alpha=0.2)
    axes[0].legend(frameon=False)
    fig.supxlabel(
        "Dialogue acts per side   /   Recognition bars show 95% speaker bootstrap intervals",
        fontsize=10,
    )
    fig.savefig(dest / "diagnostics.png", dpi=150)


def track(dest, metrics):
    """Keep sensitive per-pair scores and vectors out of MLflow."""
    import hashlib
    import platform
    import mlflow
    from importlib.metadata import version

    output = dest.parent.resolve()
    mlflow.set_tracking_uri(f"sqlite:///{output / 'mlflow.db'}")
    experiment = "Switchboard D development · StyleDistance comparison"
    if mlflow.get_experiment_by_name(experiment) is None:
        mlflow.create_experiment(experiment, artifact_location=(output / "artifacts").as_uri())
    mlflow.set_experiment(experiment)
    directory = diagnostic_directory(ROOT)
    config = hashlib.sha256((directory / "config.json").read_bytes()).hexdigest()
    common = dict(
        protocol="D",
        split="development",
        config_sha256=config,
        trials=1430,
        positive=715,
        device="cpu",
        threads=4,
        platform=platform.machine(),
        python=platform.python_version(),
        torch_version=torch.__version__,
        transformers_version=version("transformers"),
        sentence_transformers=version("sentence-transformers"),
        preprocessing="frozen Switchboard normalized dialogue acts, first N or all if shorter",
        scales=list(baseline.SCALES),
        max_length=512,
        bootstrap="10000 paired anchor speakers, seed 42",
        run_directory=dest.name,
    )
    manifests = {}
    for name in MODELS:
        style = name == "styledistance"
        params = dict(
            **common,
            attacker=name,
            model_id=sd.MODEL_ID if style else sluar.SLUAR_MODEL_ID,
            revision=sd.REVISION if style else sluar.SLUAR_MODEL_REVISION,
            tokenizer_revision=sd.REVISION if style else sluar.TOKENIZER_REVISION,
            pooling="native RoBERTa mean"
            if style
            else "reconstructed masked mean, attention, max, linear",
            aggregation=sd.AGGREGATION
            if style
            else "independent acts, dynamic right padding, episode head, L2",
            batch_size=8 if style else 64,
        )
        if style:
            params["weights_sha256"] = sd.WEIGHTS
        else:
            params["implementation"] = sluar.EMBEDDING_VERSION
            params["backbone_revision"] = sluar.BACKBONE_REVISION
        with mlflow.start_run(run_name=f"{name} · {dest.name}") as run:
            mlflow.log_params(params)
            cost = json.loads((dest / name / "cost.json").read_text())
            mlflow.log_metrics(cost)
            for row in metrics[metrics.model.eq(name)].to_dict("records"):
                scale = row.pop("scale")
                row.pop("model")
                mlflow.log_metrics({f"{key}_{scale}": float(value) for key, value in row.items()})
            for file in ("comparison.csv", "distributions.png", "roc.png", "diagnostics.png"):
                mlflow.log_artifact(str(dest / file))
            mlflow.log_artifact(str(dest / name / "cost.json"))
            manifests[name] = dict(run_id=run.info.run_id, params=params, cost=cost)
    (dest / "manifest.json").write_text(json.dumps(manifests, indent=2))


def run():
    import subprocess
    from datetime import datetime, timezone
    from src.paths import PROJECT_ROOT

    dest = ROOT / "styledistance" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    dest.mkdir(parents=True)
    for name in ("smoke", "styledistance", "sluar"):
        subprocess.run(
            [
                sys.executable,
                "-m",
                "scripts.evaluate_switchboard_styledistance",
                "--worker",
                name,
                str(dest),
            ],
            check=True,
            cwd=PROJECT_ROOT,
        )
    track(dest, evaluate(dest))
    return dest


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", choices=["smoke", *MODELS])
    parser.add_argument("directory", nargs="?", type=Path)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker, args.directory)
    else:
        print(run())
