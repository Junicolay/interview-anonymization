"""Small offline D development benchmark. Run each path in a fresh Python process.

    python -m scripts.benchmark_sluar_prefixes reference 4
    python -m scripts.benchmark_sluar_prefixes reuse 4
    python -m scripts.benchmark_sluar_prefixes reuse 8
    python -m scripts.benchmark_sluar_prefixes reuse 2

The reference always uses one episode per batch. Reuse runs compare to the
four-thread reference. Linux peak RSS includes imports, data and model loading.
"""

import argparse
import json
import resource
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from src.paths import RESULTS_DIR
from src.privacy import sluar, switchboard_baseline as baseline


def sample(root):
    baseline.verify(root)
    trials, scales, prefixes = baseline.prepare(root, full_cohort=True)
    # Keep one positive and one negative with a common side and distinct 75/full.
    ids = {key for (key, n), texts in prefixes.items() if n == "full" and 76 <= len(texts) <= 110}
    eligible = trials[trials.episode_a.isin(ids) & trials.episode_b.isin(ids)]
    common = baseline.sides(eligible[eligible.label == 1]) & baseline.sides(
        eligible[eligible.label == 0]
    )
    key = sorted(common)[0]
    pairs = (
        eligible[(eligible.episode_a == key) | (eligible.episode_b == key)].groupby("label").head(1)
    )
    used = baseline.sides(pairs)
    return pairs, scales, {k: v for k, v in prefixes.items() if k[0] in used}


def compare(reference, embeddings, scores, keys):
    """Fail on sample drift or numerical disagreement, including either trial label."""
    with np.load(reference, allow_pickle=False) as original:
        np.testing.assert_array_equal(keys, original["keys"])
        np.testing.assert_allclose(embeddings, original["embeddings"], atol=1e-6, rtol=0)
        np.testing.assert_allclose(scores.cosine.to_numpy(), original["cosine"], atol=1e-6, rtol=0)
        differences = {}
        for n in baseline.SCALES:
            rows = keys[:, 1] == str(n)
            differences[str(n)] = dict(
                embedding=float(np.abs(embeddings[rows] - original["embeddings"][rows]).max()),
                cosine=float(
                    np.abs(
                        scores.loc[scores.scale == n, "cosine"].to_numpy()
                        - original["cosine"][scores.scale == n]
                    ).max()
                ),
            )
        return differences


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["reference", "reuse"])
    parser.add_argument("threads", type=int)
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()
    if args.mode == "reference" and args.batch != 16:
        parser.error("--batch controls utterance reuse only")
    torch.set_num_threads(args.threads)
    root = RESULTS_DIR / "switchboard"
    trials, scales, prefixes = sample(root)
    dest = root / "original_baseline" / "benchmark"
    dest.mkdir(exist_ok=True, parents=True)
    bundle = sluar.load_sluar_model(device="cpu", local_files_only=True)
    sluar.embed_utterance_sets(bundle, [["warmup"]])
    print("Lengths", [len(t) for (_, n), t in prefixes.items() if n == "full"], flush=True)
    with TemporaryDirectory() as directory:
        start = perf_counter()
        if args.mode == "reference":
            vectors, stats = baseline.embed(bundle, prefixes, Path(directory), 1)
        else:
            from src.privacy.sluar_prefixes import embed

            vectors, stats = embed(bundle, prefixes, Path(directory), args.batch)
        seconds = perf_counter() - start
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        if sys.platform == "darwin":
            peak /= 1024
    scores, _ = baseline.score(trials, scales, prefixes, vectors)
    arr = np.stack([vectors[t] for t in prefixes.values()])
    result = dict(**vars(args), seconds=seconds, peak_mib=peak, **stats)
    result["batch"] = 1 if args.mode == "reference" else args.batch
    result["utterances_per_second"] = stats["computed_utterances"] / seconds
    path = dest / f"{args.mode}-{args.threads}-{result['batch']}"
    keys = np.array(list(prefixes), dtype=str)
    if args.mode == "reuse":
        reference = dest / "reference-4-1.npz"
        result["max_abs"] = compare(reference, arr, scores, keys)
    np.savez(path, embeddings=arr, cosine=scores.cosine.to_numpy(), keys=keys)
    print(result, flush=True)
    path.with_suffix(".json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
