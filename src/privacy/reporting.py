"""Publication figures and measured trial data for the locked MonoTED cohort."""

import hashlib
import importlib.metadata
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from src.content.anonymization_io import save_json
from src.privacy.generation import GEMMA3_REVISION, MODELS
from src.privacy.reference import SCALES, SCRIPTS, UPSTREAM_REVISION

NAMES = {"Original": "Original", "gemma3_4b": "Gemma 3 4B", "gemma4_31b": "Gemma 4 31B"}
STYLE = {
    "Original": ("#273548", "o", "--"),
    "gemma3_4b": ("#007E79", "s", "-"),
    "gemma4_31b": ("#BB4A12", "^", "-"),
}
LEVELS = [str(s) for s in SCALES]


def export(root, verified, protocol):
    """Only include conditions whose inputs and matrices were verified this run."""
    metrics, counts, trials = [], [], []
    matrices = {}
    for key, (rows, available) in verified.items():
        metrics.extend(rows)
        counts.extend(available)
        for scale in SCALES:
            with np.load(root / key / f"{scale}.npz") as data:
                matrix = data["scores"]
                keys = data["speaker_keys"]
                labels = data["labels"].astype(bool)
            if matrix.shape != (30, 30) or not np.array_equal(labels, np.eye(30)):
                raise ValueError("Unexpected trial layout")
            matrices[key, str(scale)] = matrix
            trials.append(
                pd.DataFrame(
                    dict(
                        condition=key,
                        scale=scale,
                        enrollment=np.repeat(keys, 30),
                        test=np.tile(keys, 30),
                        target=labels.ravel(),
                        cosine=matrix.ravel(),
                    )
                )
            )
    pd.concat(trials).to_csv(root / "trials.csv", index=False)
    pd.DataFrame(counts).to_csv(root / "attacker_inputs.csv", index=False)
    table = pd.DataFrame(index=pd.Index(LEVELS, name="N_utt"))
    for key, name in NAMES.items():
        values = {str(m["scale"]): m for m in metrics if m["condition"] == key}
        for field, label in [("eer", "EER"), ("auc", "ROC-AUC")]:
            table[f"{name} {label}"] = [values.get(s, {}).get(field, np.nan) for s in LEVELS]
        if key != "Original":
            table[f"{name} ΔEER (pp)"] = 100 * (table[f"{name} EER"] - table["Original EER"])
    table.to_csv(root / "comparison.csv", na_rep="Pending")
    files = [*Path(__file__).parent.glob("*.py"), *SCRIPTS.glob("*.py")]
    save_json(
        dict(
            **protocol,
            conditions={k: ("verified" if k in verified else "pending") for k in NAMES},
            scales=SCALES,
            models=MODELS,
            gemma3_revision=GEMMA3_REVISION,
            temperature=0.0,
            top_p=1.0,
            max_new_tokens=512,
            segment=16,
            context=8,
            upstream_revision=UPSTREAM_REVISION,
            recipe="gemma-conservative",
            pii_instruction="monoted-preserve-pii",
            sluar_forward="local-reconstruction",
            separator="##",
            enrollment=75,
            gap=16,
            minimum_test=75,
            max_tokens_per_utterance=512,
            counts="Normalized whitespace words before SLUAR truncation. Counts are per speaker, side and scale.",
            sluar_metadata="Original/results.json",
            source_hashes={f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
            packages={
                n: importlib.metadata.version(n)
                for n in ("torch", "transformers", "numpy", "scikit-learn", "matplotlib")
            },
        ),
        root / "protocol.json",
    )
    figures = root / "figures"
    figures.mkdir(exist_ok=True)
    with plt.rc_context(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#B7C3CC",
            "axes.labelcolor": "#243449",
            "text.color": "#243449",
            "pdf.fonttype": 42,
            "axes.axisbelow": True,
            "legend.frameon": False,
        }
    ):
        curves(table, figures)
        distributions(matrices, figures)
        heatmaps(matrices, figures)
    return table


def save(fig, dest):
    for suffix in (".png", ".pdf"):
        fig.savefig(dest.with_suffix(suffix), dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def curves(table, folder):
    for field, file in [("EER", "eer"), ("ROC-AUC", "auc"), ("ΔEER (pp)", "eer_change")]:
        fig, ax = plt.subplots(figsize=(6.4, 3.75), layout="constrained")
        ax.grid(axis="y", color="#DEE4EA", lw=0.7)
        delta = file == "eer_change"
        if delta:
            ax.axhline(0, lw=0.8, color="#8896A2")
        else:
            ax.axhline(0.5, lw=1, ls=":", color="#8793A0")
        for key, name in NAMES.items():
            if delta and key == "Original":
                continue
            values = table[f"{name} {field}"]
            color, marker, ls = STYLE[key]
            pending = values.isna().all()
            ax.plot(
                range(6),
                values,
                lw=1.9,
                marker=marker,
                ms=6,
                ls=ls,
                color="#A5AFB7" if pending else color,
                label=name + (" (pending)" if pending else ""),
            )
        if delta and table.filter(like="ΔEER").isna().all().all():
            ax.text(0.5, 0.64, "Awaiting anonymized trials", transform=ax.transAxes, ha="center")
            ax.set_yticks([0])
        if not delta:
            ax.set_ylim(
                (0, max(0.55, table.filter(regex=" EER$").max().max() + 0.04))
                if field == "EER"
                else (0, 1.02)
            )
        ax.set_xticks(range(6), LEVELS)
        ax.set(
            xlabel="Number of utterances",
            ylabel="EER change vs. original (percentage points)" if delta else field,
        )
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncol=3, fontsize=8)
        save(fig, folder / file)


def empty(ax):
    ax.set_facecolor("#F2F5F7")
    ax.text(0.5, 0.5, "Pending", color="#667785", ha="center", va="center", transform=ax.transAxes)


def distributions(matrices, folder):
    fig, axes = plt.subplots(6, 3, figsize=(10, 11), sharex=True, sharey=True, layout="constrained")
    mask = np.eye(30, dtype=bool)
    floor = np.floor(min(m.min() for m in matrices.values()) * 10) / 10
    bins = np.linspace(floor, 1, 51)
    colors = ["#526990", "#CF5724"]
    for i, s in enumerate(LEVELS):
        for j, (key, name) in enumerate(NAMES.items()):
            ax = axes[i, j]
            if not i:
                ax.set_title(name)
            if not j:
                ax.set_ylabel(f"N = {s}")
            m = matrices.get((key, s))
            if m is None:
                empty(ax)
                continue
            for data, color in zip([m[~mask], m[mask]], colors):
                freq, _ = np.histogram(np.clip(data, -1, 1), bins)
                ax.stairs(freq / data.size, bins, fill=True, color=color, alpha=0.25)
                ax.stairs(freq / data.size, bins, color=color, lw=1.3)
    fig.supxlabel("Cosine similarity")
    fig.supylabel("Fraction of trials within each class")
    fig.legend(
        [Line2D([], [], color=c, lw=3) for c in colors],
        ["Non-target (870)", "Target (30)"],
        loc="lower center",
        bbox_to_anchor=(0.5, 1),
        ncol=2,
    )
    save(fig, folder / "distributions")


def heatmaps(matrices, folder):
    floor = np.floor(min(m.min() for m in matrices.values()) * 10) / 10
    for s in LEVELS:
        fig, axes = plt.subplots(1, 3, figsize=(10.7, 3.7), layout="constrained")
        fig.suptitle(f"Cosine similarity   /   N = {s}", fontweight="bold")
        for ax, (key, name) in zip(axes, NAMES.items()):
            ax.set_title(name)
            ax.set_box_aspect(1)
            if (key, s) in matrices:
                im = ax.imshow(
                    matrices[key, s], vmin=floor, vmax=1, cmap="viridis", interpolation="nearest"
                )
            else:
                empty(ax)
                ax.set(xlim=(-0.5, 29.5), ylim=(29.5, -0.5))
            for setter in (ax.set_xticks, ax.set_yticks):
                setter([0, 9, 19, 29], [1, 10, 20, 30])
        axes[0].set_ylabel("Enrollment speaker")
        fig.supxlabel("Test speaker in baseline order")
        fig.colorbar(im, ax=axes, shrink=0.78)
        save(fig, folder / f"heatmap_{s}")


def observations(table):
    """Describe measured changes without inferring significance."""
    notes = []
    for name in list(NAMES.values())[1:]:
        change = table[f"{name} ΔEER (pp)"]
        if change.isna().any():
            notes.append(f"**{name}** is pending.")
            continue
        closer = (table[f"{name} ROC-AUC"] - 0.5).abs() < (table["Original ROC-AUC"] - 0.5).abs()
        joint = int(((change > 0) & closer).sum())
        notes.append(
            f"**{name}** has higher EER and ROC-AUC closer to chance at {joint} of 6 scales. "
            f"EER changes by {change['5']:+.2f} points at five utterances, "
            f"{change['75']:+.2f} at 75 and {change['full']:+.2f} at full."
        )
    if not table.isna().any().any():
        diff = table["Gemma 4 31B EER"] - table["Gemma 3 4B EER"]
        notes.append(
            f"Gemma 4 has higher EER at {(diff > 0).sum()} scales and lower EER at {(diff < 0).sum()}. "
            f"The full-scale difference (Gemma 4 minus Gemma 3) is {100 * diff['full']:+.2f} percentage points."
        )
    return "\n\n".join(notes)
