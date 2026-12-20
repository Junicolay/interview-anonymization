"""Audit a completed D development run. Never score test or replace baseline weights.

python -m scripts.diagnose_switchboard_sluar RUN_ID [--compare FILE]
FILE is noandrews/sluar model.safetensors at revision 34148c48.
"""

import argparse
import hashlib
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from safetensors.torch import load_file
from sklearn.metrics import roc_auc_score

from src.paths import RESULTS_DIR
from src.privacy import sluar, sluar_prefixes, switchboard_baseline as baseline


def controls(episodes, prefixes, vectors, scale):
    """Exploratory all-pairs comparison, separate from official hard trials."""
    matrix = np.stack([vectors[prefixes[key, scale]] for key in episodes.episode])
    i, j = np.triu_indices(len(matrix), 1)
    cosine = (matrix @ matrix.T)[i, j]

    def same(field):
        values = episodes[field].to_numpy()
        return values[i] == values[j]

    speaker, topic, call = map(same, ["speaker", "topic", "conversation"])
    return dict(
        same_speaker_other_topic=cosine[speaker & ~topic].mean(),
        other_speaker_other_topic=cosine[~speaker & ~topic].mean(),
        other_speaker_same_topic_other_call=cosine[~speaker & topic & ~call].mean(),
        same_call=cosine[call].mean(),
        cross_topic_auc=roc_auc_score(speaker[~topic], cosine[~topic]),
    )


def compare_weights(bundle, path, trials, prefixes, saved):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != "af986b6a30909fc804dbd3cb5f7ff5eeeb0c426e4c518e47609a529647715abf":
        raise ValueError("Unexpected noandrews/sluar digest")
    state = load_file(str(path))
    original = bundle.model.state_dict()
    print(
        "Matching tensors after BF16 cast",
        sum(torch.equal(original[k].bfloat16(), v) for k, v in state.items()),
        "of",
        len(state),
    )
    # This is the final operation in this isolated process. Keep the same tokenizer
    # and reconstructed FP32 forward, changing only the parameters in memory.
    bundle.model.load_state_dict(state, strict=True)
    probe = replace(
        bundle, model_id="noandrews/sluar", revision="34148c4846950d7fadca6c798f10515115224c02"
    )
    sample = trials.groupby("label").sample(n=24, random_state=42)
    ids = baseline.sides(sample)
    with TemporaryDirectory() as cache:
        for n in [5, 15]:
            subset = {k: v for k, v in prefixes.items() if k[1] == n and k[0] in ids}
            vectors, _ = sluar_prefixes.embed(probe, subset, Path(cache), 16)
            _, metrics = baseline.score(sample, [n], subset, vectors)
            old = saved[saved.trial_id.isin(sample.trial_id) & saved.scale.eq(str(n))]
            auc, eer = baseline.script("evaluate_matched_trials").auc_eer(
                old.label.values, old.cosine.values
            )
            print(n, "D development sample, 24 pairs per class")
            print("c-aggazzotti AUC/EER", auc, eer)
            print("noandrews AUC/EER", metrics.roc_auc.iloc[0], metrics.eer.iloc[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    parser.add_argument("--compare", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    root = RESULTS_DIR / "switchboard"
    out = root / "original_baseline"
    baseline.verify(root)
    trials, scales, prefixes = baseline.prepare(root, full_cohort=True)
    saved = pd.read_csv(out / args.run_id / "scores.csv", dtype={"scale": str})
    directory = root / baseline.FROZEN["D"][0]
    episodes = pd.read_csv(directory / "episodes.csv")
    episodes = episodes[episodes.episode.isin(baseline.sides(trials))].set_index(
        "episode", drop=False
    )
    for field, expected in [("speaker", trials.label.eq(1)), ("topic", trials.label.eq(0))]:
        if (
            not trials.episode_a.map(episodes[field])
            .eq(trials.episode_b.map(episodes[field]))
            .equals(expected)
        ):
            raise ValueError(f"Invalid {field} pairing")
    bundle = sluar.load_sluar_model(device="cpu", local_files_only=True)
    with patch.object(sluar_prefixes, "_encode", side_effect=RuntimeError("Incomplete cache")):
        vectors, _ = sluar_prefixes.embed(bundle, prefixes, out / "utterances", 16)
    scores, metrics = baseline.score(trials, scales, prefixes, vectors)
    keys = ["scale", "trial_id", "label", "episode_a", "episode_b"]
    pd.testing.assert_frame_equal(scores.astype({"scale": str})[keys], saved[keys])
    np.testing.assert_allclose(scores.cosine, saved.cosine, atol=1e-6, rtol=0)
    print("Maximum absolute score error", abs(scores.cosine - saved.cosine).max())
    rows = []
    for n in scales:
        group = scores[scores.scale == n]
        call = episodes.conversation
        diff = group[group.episode_a.map(call) != group.episode_b.map(call)]
        rows.append(
            dict(
                scale=n,
                hard_auc=metrics.loc[metrics.scale == n, "roc_auc"].iloc[0],
                hard_auc_excluding_same_call=roc_auc_score(diff.label, diff.cosine),
                **controls(episodes, prefixes, vectors, n),
            )
        )
    print(pd.DataFrame(rows).to_string(index=False))
    if args.compare:
        compare_weights(bundle, args.compare, trials, prefixes, saved)


if __name__ == "__main__":
    main()
