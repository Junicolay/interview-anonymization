"""Audit D development. Omit RUN_ID to rebuild in scratch space. Never score test or replace baseline weights.

python -m scripts.diagnose_switchboard_sluar [RUN_ID] [--legacy] [--compare FILE] [--reference] [--encoders]
FILE is noandrews/sluar model.safetensors at revision 34148c48.
"""

import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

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


def matched_controls(episodes, prefixes, vectors, scale):
    """Average over alternatives per directed positive, then over positives.

    Match the impostor to the target topic for identity and to the anchor
    topic for topic lift. Exclude both original calls and the target speaker.
    """
    matrix = np.stack([vectors[prefixes[key, scale]] for key in episodes.episode])
    scores = matrix @ matrix.T
    speaker, topic, call = (episodes[k].to_numpy() for k in ("speaker", "topic", "conversation"))
    same = speaker[:, None] == speaker
    different_topic = topic[:, None] != topic
    rows = []
    for i, j in zip(*np.nonzero(same & different_topic), strict=True):
        eligible = ~same[i] & (call != call[i]) & (call != call[j])
        target = eligible & (topic == topic[j])
        anchor = eligible & (topic == topic[i])
        if target.any() and anchor.any():
            rows.append((scores[i, j], scores[i, target].mean(), scores[i, anchor].mean()))
    if not rows:
        raise ValueError("No eligible matched topic controls")
    positive, cross, hard = np.asarray(rows).mean(axis=0, dtype=np.float64)
    return dict(directed_pairs=len(rows), speaker_lift=positive - cross, topic_lift=hard - cross)


def audit_scores(trials, episodes, prefixes, vectors, scores):
    """Check ordered side mapping and cosine independently of the upstream scorer."""
    if not trials.trial_id.is_unique or not trials.label.isin([0, 1]).all():
        raise ValueError("Invalid D trial identifiers or labels")
    for field, expected in [("speaker", trials.label.eq(1)), ("topic", trials.label.eq(0))]:
        values = episodes[field]
        a, b = trials.episode_a.map(values), trials.episode_b.map(values)
        if a.isna().any() or b.isna().any() or not a.eq(b).equals(expected):
            raise ValueError(f"Invalid {field} pairing")
    for n, group in scores.groupby("scale", sort=False):
        pd.testing.assert_frame_equal(
            group[trials.columns].reset_index(drop=True), trials.reset_index(drop=True)
        )
        a, b = [
            np.stack([vectors[prefixes[key, n]] for key in side])
            for side in (trials.episode_a, trials.episode_b)
        ]
        np.testing.assert_allclose(group.cosine, np.einsum("ij,ij->i", a, b), atol=1e-6, rtol=0)


def report(trials, episodes, prefixes, vectors, scales):
    scores, metrics = baseline.score(trials, scales, prefixes, vectors)
    audit_scores(trials, episodes, prefixes, vectors, scores)
    rows = []
    for n, group in scores.groupby("scale", sort=False):
        call = episodes.conversation
        same = group.episode_a.map(call) == group.episode_b.map(call)
        positive = group.label.eq(1)

        def auc(mask):
            return roc_auc_score(group.label[mask], group.cosine[mask])

        rows.append(
            dict(
                scale=n,
                same_call_negatives=int((same & ~positive).sum()),
                same_call_negative_mean=group.cosine[same & ~positive].mean(),
                other_call_negative_mean=group.cosine[~same & ~positive].mean(),
                hard_auc_excluding_same_call=auc(~same),
                hard_auc_same_call_negatives=auc(positive | same),
                **controls(episodes, prefixes, vectors, n),
                **matched_controls(episodes, prefixes, vectors, n),
            )
        )
    print(metrics.merge(pd.DataFrame(rows), on="scale").to_string(index=False))
    return scores


def compare_weights(bundle, path, trials, prefixes, episodes, scales):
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
    report(trials, episodes, prefixes, diagnostic_vectors(probe, prefixes), scales)


def diagnostic_vectors(bundle, prefixes):
    """Use right padding to batch maximum in an isolated CPU scratch cache."""

    def tokenize(texts, **kwargs):
        kwargs["padding"] = True
        return bundle.tokenizer(texts, **kwargs)

    if bundle.tokenizer.padding_side != "right":
        raise ValueError("Dynamic padding requires right padding")
    with TemporaryDirectory() as cache:
        vectors, _ = sluar_prefixes.embed(
            replace(bundle, tokenizer=tokenize), prefixes, Path(cache), 64
        )
    return vectors


def check_reference(bundle, trials, prefixes, vectors):
    sample = trials.groupby("label").sample(n=12, random_state=42)
    ids = sorted(baseline.sides(sample))
    subset = {(key, n): prefixes[key, n] for key in ids for n in (5, 15, 25)}
    with TemporaryDirectory() as cache:
        fixed, _ = sluar_prefixes.embed(bundle, subset, Path(cache), 16)
    for n in (5, 15, 25):
        episodes = [subset[key, n] for key in ids]
        reference = sluar.embed_utterance_sets(bundle, episodes, episode_batch_size=1)
        for name, source in [("fixed", fixed), ("diagnostic", vectors)]:
            actual = np.stack([source[x] for x in episodes])
            np.testing.assert_allclose(reference, actual, atol=1e-6, rtol=0)
            print(name, n, len(ids), "max absolute error", abs(reference - actual).max())


@torch.inference_mode()
def compare_encoders(bundle, trials, episodes, prefixes):
    """Hold the 25-segment trial set fixed for two external controls."""
    from huggingface_hub import snapshot_download
    from transformers import AutoConfig, AutoModel, RobertaTokenizerFast

    subset = {key: v for key, v in prefixes.items() if key[1] == 25}
    texts = sorted({x for v in subset.values() for x in v}, key=lambda x: (len(x), x))

    def evaluate(model, tokenizer, *, sbert):
        pooled = {}
        for i in range(0, len(texts), 32):
            batch = texts[i : i + 32]
            tokens = tokenizer(
                batch,
                truncation=True,
                max_length=256 if sbert else 512,
                padding=True,
                return_tensors="pt",
            )
            output = model.transformer(**tokens)
            means = model.mean_pooling(output.last_hidden_state, tokens.attention_mask)
            pooled.update(zip(batch, means, strict=True))
        vectors = {}
        for episode in set(subset.values()):
            x = torch.stack([pooled[t] for t in episode])
            vector = (
                torch.nn.functional.normalize(x).mean(0) if sbert else model.aggregate(x[None])[0]
            )
            vectors[episode] = torch.nn.functional.normalize(vector, dim=0).numpy()
        report(trials, episodes, subset, vectors, [25])

    print("SBERT all-MiniLM-L6-v2")
    backbone = AutoModel.from_pretrained(
        "sentence-transformers/all-MiniLM-L6-v2",
        revision=sluar.BACKBONE_REVISION,
        use_safetensors=True,
    )
    evaluate(sluar.ReconstructedSLUAR(backbone).eval(), bundle.tokenizer, sbert=True)

    print("LUAR-MUD")
    path = Path(
        snapshot_download(
            "rrivera1849/LUAR-MUD",
            revision="a811e5b7bc7d9f623f49536c18fe6d96bec26ae1",
            allow_patterns=[
                "config.json",
                "model.safetensors",
                "tokenizer.json",
                "merges.txt",
                "vocab.json",
            ],
        )
    )
    cfg = json.loads((path / "config.json").read_text())
    if cfg["use_memory_efficient_attention"]:
        raise ValueError("Expected standard LUAR attention")
    backbone = AutoModel.from_config(AutoConfig.for_model(**cfg["backbone_config"]))
    model = sluar.ReconstructedSLUAR(backbone, embedding_dim=cfg["embedding_size"])
    model.load_state_dict(load_file(str(path / "model.safetensors")), strict=True)
    evaluate(model.eval(), RobertaTokenizerFast.from_pretrained(path), sbert=False)


def diagnostic_directory(root):
    """Validate D alone. Never authorize a baseline from a diagnostic snapshot."""
    folder, expected = baseline.FROZEN["D"]
    directory = root / folder
    raw = (directory / "config.json").read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != expected:
        if digest != "01b12b0c11e62c9a2d4355803f7085cab4bb68cd705a345fb88c17371f444e3d":
            raise ValueError("Unknown D snapshot")
        print("Diagnostic snapshot only, differs from frozen D", digest)
    config = json.loads(raw)
    for filename, checksum in config["manifest_sha256"].items():
        if hashlib.sha256((directory / filename).read_bytes()).hexdigest() != checksum:
            raise ValueError(f"Unexpected D file {filename}")
    return directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id", nargs="?")
    parser.add_argument("--compare", type=Path)
    parser.add_argument("--encoders", action="store_true")
    parser.add_argument("--reference", action="store_true")
    parser.add_argument(
        "--legacy",
        action="store_true",
        help="Read original v1 cache for saved score verification only",
    )
    args = parser.parse_args()
    if args.legacy and not args.run_id:
        parser.error("--legacy requires a saved run")
    torch.set_num_threads(4)
    root = RESULTS_DIR / "switchboard"
    out = root / "original_baseline"
    directory = diagnostic_directory(root)
    trials, scales, prefixes = baseline.prepare(root, full_cohort=True)
    episodes = (
        pd.read_csv(directory / "episodes.csv")
        .set_index("episode", drop=False)
        .loc[sorted(baseline.sides(trials))]
    )
    from src.datasets.switchboard import clean_utterance

    source = pd.read_csv(directory / "source_segments.csv", keep_default_na=False)
    source = source[source.partition.eq("development") & source.episode.isin(episodes.index)]
    if not source.raw.map(clean_utterance).equals(source.cleaned):
        raise ValueError("Source cleaning mismatch")
    for field in ("speaker", "topic", "conversation"):
        if not source[field].equals(source.episode.map(episodes[field])):
            raise ValueError(f"Source {field} mismatch")
    if not episodes.segments.equals(episodes.episode.map(source.groupby("episode").size())):
        raise ValueError("Source length mismatch")
    bundle = sluar.load_sluar_model(device="cpu", local_files_only=bool(args.run_id))
    if args.run_id:
        saved = pd.read_csv(out / args.run_id / "scores.csv", dtype={"scale": str})
        vectors, _ = sluar_prefixes.embed(
            bundle, prefixes, out / "utterances", legacy=args.legacy, read_only=True
        )
    else:
        vectors = diagnostic_vectors(bundle, prefixes)
    scores = report(trials, episodes, prefixes, vectors, scales)
    if args.run_id:
        keys = ["scale", "trial_id", "label", "episode_a", "episode_b"]
        pd.testing.assert_frame_equal(scores.astype({"scale": str})[keys], saved[keys])
        np.testing.assert_allclose(scores.cosine, saved.cosine, atol=1e-6, rtol=0)
        print("Maximum absolute score error", abs(scores.cosine - saved.cosine).max())
    if args.reference:
        check_reference(bundle, trials, prefixes, vectors)
    if args.encoders:
        compare_encoders(bundle, trials, episodes, prefixes)
    if args.compare:
        compare_weights(bundle, args.compare, trials, prefixes, episodes, scales)


if __name__ == "__main__":
    main()
