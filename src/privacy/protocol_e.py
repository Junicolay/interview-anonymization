"""Construct Protocol E from D metadata and ordered transcript lengths only."""

import hashlib
import io
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import scipy
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from src.paths import PROJECT_ROOT
from src.privacy import stylospeaker as ss
from src.privacy.switchboard_baseline import SCALES

ROOT = ss.ROOT / "protocol_e"
PIN = PROJECT_ROOT / "protocols" / "switchboard_e.json"
SPLITS = ("train", "development")
LIMIT = 3
MEAN = 0.01
CDF = 0.05
CUTS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
EDGES = ((0, 1), (2, 3), (0, 3), (2, 1))
DECISION = {
    "budgets": ["75", "full"],
    "primary": "EER (same nearest ROC crossing as D), lower is better",
    "trend": "OLS slope on ordered scale index 0..5 negative with 95% bootstrap upper bound below zero and at least 3 of 5 adjacent EER decreases",
    "identity": "At the same qualifying long budget, true assignment must beat swapped assignment by summed score in more than half of quartets, ties half. Require one-sided Bonferroni bootstrap lower bound (alpha .05/6) above .5 and EER 95% upper bound below .50.",
    "threshold": "EER strictly below .45 at 75 or full, plus trend and identity for the same attacker. Otherwise NO-GO.",
    "bootstrap": "5000 speaker resamples, seed 42, same draws across scales and attackers. Whole E quartet weight = product of counts of its two speakers. Conditional on fitted models. D uses one count per distinct speaker per trial.",
    "attacks": "unchanged 17b SLUAR and StyleDistance. 17c primary absolute differences plus products with train-only fitting per scale on E train.",
    "length_control": "Report EER and assignment wins for negative absolute relative word and act gaps (closer lengths predict identity). No model selection.",
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inputs(split):
    if split not in SPLITS:
        raise ValueError("Invalid partition")
    trials, used, text = ss.load_data(split)
    file = ss.ROOT / "protocol_balanced" / "episodes.csv"
    with file.open("rb") as src:
        frame = io.BytesIO(
            next(src) + b"".join(row for row in src if row.rsplit(b",", 2)[-2] == split.encode())
        )
    ep = pd.read_csv(frame).set_index("episode").sort_index()
    if not ep.index.is_unique or not ep.partition.eq(split).all():
        raise ValueError("Bad D membership")
    for n in SCALES:
        ep[f"words_{n}"] = [
            len(text[k, n].split()) if k in used.index else np.nan for k in ep.index
        ]
        ep[f"acts_{n}"] = ep.segments if n == "full" else ep.segments.clip(upper=n)
    return trials, ep


def candidates(trials, ep):
    """Enumerate all exact topic-pair transpositions, including both crossed negatives."""
    groups = defaultdict(list)
    expected = {
        tuple(sorted((a, b)))
        for _, group in ep.groupby("speaker")
        for a, b in combinations(group.index, 2)
        if ep.at[a, "topic"] != ep.at[b, "topic"]
        and ep.at[a, "conversation"] != ep.at[b, "conversation"]
    }
    positives = trials.loc[trials.label.eq(1), ["episode_a", "episode_b"]]
    if expected != {tuple(sorted(p)) for p in positives.values} or len(positives) != len(expected):
        raise ValueError("Incomplete parent positives")
    for a, b in sorted(expected):
        a, b = sorted((a, b), key=lambda k: ep.at[k, "topic"])
        groups[ep.at[a, "topic"], ep.at[b, "topic"]].append((a, b))
    quads = []
    for items in groups.values():
        for (a, b), (c, d) in combinations(items, 2):
            if (
                ep.at[a, "speaker"] != ep.at[c, "speaker"]
                and len({ep.at[x, "conversation"] for x in (a, b, c, d)}) == 4
            ):
                quads.append((a, b, c, d))
    return sorted(quads)


def gaps(ep, quads):
    fields = [f"{unit}_{n}" for unit in ("words", "acts") for n in SCALES]
    values = ep.loc[np.asarray(quads).ravel(), fields].to_numpy(float).reshape(-1, 4, len(fields))
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Invalid length")
    left = values[:, [i for i, j in EDGES]]
    right = values[:, [j for i, j in EDGES]]
    return abs(left - right) / (left + right)


def eligible(g):
    return g[:, :, [5, 11]].max(axis=(1, 2)) <= (LIMIT - 1) / (LIMIT + 1)


def optimize(ep, quads, g):
    """Exact binary set packing with lexicographic speaker, side and quartet coverage."""
    covers = defaultdict(set)
    edges = defaultdict(list)
    for i, q in enumerate(quads):
        for k in q:
            covers["speaker", ep.at[k, "speaker"]].add(i)
            covers["episode", k].add(i)
        for a, b in EDGES:
            edges[q[a], q[b]].append(i)
    n = len(quads)
    m = n + len(covers)
    row, col, data, upper = [], [], [], []

    def add(ids, coeff, bound):
        row.extend([len(upper)] * len(ids))
        col.extend(ids)
        data.extend(coeff)
        upper.append(bound)

    for ids in edges.values():
        if len(ids) > 1:
            add(ids, [1] * len(ids), 1)
    flags = defaultdict(list)
    for j, ((kind, _), ids) in enumerate(covers.items(), n):
        flags[kind].append(j)
        add([j, *ids], [1] + [-1] * len(ids), 0)
    for bound, values in [(MEAN, g)] + [(CDF, g <= cut) for cut in CUTS]:
        diff = values[:, :2].mean(axis=1) - values[:, 2:].mean(axis=1)
        for v in diff.T:
            if abs(v).max() > bound:
                add(range(n), v - bound, 0)
                add(range(n), -v - bound, 0)
    objectives = []
    for ids in (flags["speaker"], flags["episode"], list(range(n))):
        obj = np.zeros(m)
        obj[ids] = -1
        mat = coo_matrix((data, (row, col)), shape=(len(upper), m)).tocsr()
        result = milp(
            obj,
            integrality=np.ones(m),
            bounds=Bounds(0, 1),
            constraints=LinearConstraint(mat, -np.inf, upper),
            options={"mip_rel_gap": 0.0},
        )
        if not result.success:
            raise ValueError(result.message)
        optimum = round(-result.fun)
        objectives.append(optimum)
        print("Certified coverage", objectives, flush=True)
        add(ids, [-1] * len(ids), -optimum)
    return np.flatnonzero(result.x[:n] > 0.5), objectives


def construct(split, parent, ep):
    all_q = candidates(parent, ep)
    gap = gaps(ep, all_q)
    mask = eligible(gap)
    valid = [q for q, ok in zip(all_q, mask, strict=True) if ok]
    chosen, objectives = optimize(ep, valid, gap[mask])
    selected = [valid[i] for i in chosen]
    rows = []
    for i, q in enumerate(selected):
        quartet = f"{split}-{i:04d}"
        for j, (a, b) in enumerate(EDGES):
            rows.append((split, quartet, f"{quartet}-{j}", q[a], q[b], int(j < 2)))
    trials = pd.DataFrame(
        rows, columns=["partition", "quartet", "trial_id", "episode_a", "episode_b", "label"]
    )
    counts = pd.concat([trials.episode_a, trials.episode_b]).value_counts()
    inventory = ep[["speaker", "conversation", "topic", "segments", "words", "partition"]].copy()
    inventory["exposures"] = counts.reindex(ep.index, fill_value=0)
    inventory["status"] = "no cross-topic positive"
    for reason, keys in [
        (
            "no compatible second speaker on two other calls",
            ss.baseline.sides(parent[parent.label == 1]),
        ),
        ("full-length caliper", set(np.ravel(all_q))),
        ("packing or gap balance", set(np.ravel(valid))),
        ("selected", set(counts.index)),
    ]:
        inventory.loc[list(keys), "status"] = reason
    used = inventory.loc[counts.index]
    summary = dict(
        partition=split,
        available_speakers=ep.speaker.nunique(),
        available_episodes=len(ep),
        available_calls=ep.conversation.nunique(),
        speakers=used.speaker.nunique(),
        episodes=len(used),
        calls=used.conversation.nunique(),
        topics=used.topic.nunique(),
        candidates=len(all_q),
        within_caliper=len(valid),
        quartets=len(selected),
        trials=len(trials),
        max_side_exposures=int(counts.max()),
    )
    if [summary[k] for k in ("speakers", "episodes", "quartets")] != objectives:
        raise ValueError("Coverage mismatch")
    return trials, inventory.reset_index(), summary


def verify_quartets(trials, ep):
    if not trials.trial_id.is_unique or trials.duplicated(["episode_a", "episode_b"]).any():
        raise ValueError("Repeated trial")
    if not ss.baseline.sides(trials) <= set(ep.index):
        raise ValueError("Unknown episode")
    ss.verify_pairs(trials, ep)
    quads = []
    for _, frame in trials.groupby("quartet", sort=False):
        if frame.label.tolist() != [1, 1, 0, 0]:
            raise ValueError("Invalid quartet order")
        a, b, c, d = frame[["episode_a", "episode_b"]].iloc[:2].to_numpy().ravel()
        if (
            len({ep.at[k, "conversation"] for k in (a, b, c, d)}) != 4
            or ep.at[a, "topic"] != ep.at[c, "topic"]
            or ep.at[b, "topic"] != ep.at[d, "topic"]
            or ep.at[a, "topic"] >= ep.at[b, "topic"]
            or frame.episode_a.tolist() != [a, c, a, c]
            or frame.episode_b.tolist() != [b, d, d, b]
        ):
            raise ValueError("Invalid quartet")
        quads.append((a, b, c, d))
    g = gaps(ep, quads)
    if not eligible(g).all():
        raise ValueError("Length caliper violated")
    for limit, values in [(MEAN, g)] + [(CDF, g <= cut) for cut in CUTS]:
        if abs(values[:, :2].mean((0, 1)) - values[:, 2:].mean((0, 1))).max() > limit + 1e-8:
            raise ValueError("Length gap distribution imbalance")
    return g


def describe(split, trials, ep):
    g = verify_quartets(trials, ep)
    rows = []
    for i, (unit, n) in enumerate((u, n) for u in ("words", "acts") for n in SCALES):
        vals = ep.loc[sorted(ss.baseline.sides(trials)), f"{unit}_{n}"]
        pos = g[:, :2, i].ravel()
        neg = g[:, 2:, i].ravel()
        row = dict(
            partition=split,
            scale=n,
            unit=unit,
            mean_positive=pos.mean(),
            mean_negative=neg.mean(),
            mean_difference=pos.mean() - neg.mean(),
            max_bin_diff=max(abs((pos <= c).mean() - (neg <= c).mean()) for c in CUTS),
        )
        for key, data in [("side", vals), ("positive_gap", pos), ("negative_gap", neg)]:
            for q in (0, 10, 50, 90, 100):
                row[f"{key}_p{q}"] = np.percentile(data, q)
        rows.append(row)
    return pd.DataFrame(rows)


def parent_hash():
    return sha(ss.ROOT / ss.baseline.FROZEN["D"][0] / "config.json")


def freeze():
    """Exclusive creation. No existing run may be replaced or regenerated in place."""
    from datetime import datetime, timezone

    if ROOT.exists() or PIN.exists():
        raise FileExistsError("Protocol E already exists. Use verify().")
    tables = defaultdict(list)
    for split in SPLITS:
        parent, ep = inputs(split)
        trials, inventory, summary = construct(split, parent, ep)
        tables["trials"].append(trials)
        tables["inventory"].append(inventory)
        tables["coverage"].append(pd.DataFrame([summary]))
        tables["lengths"].append(describe(split, trials, ep))
    sides = tables["inventory"]
    for key in ("episode", "speaker", "conversation"):
        if set(sides[0][key]) & set(sides[1][key]):
            raise ValueError(f"Partition leakage: {key}")
    tables = {name: pd.concat(frames, ignore_index=True) for name, frames in tables.items()}
    tables["excluded"] = tables["inventory"].query("status!='selected'")
    PIN.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=ROOT.parent) as tmp:
        folder = Path(tmp)
        for name, df in tables.items():
            df.to_csv(folder / f"{name}.csv", index=False, float_format="%.12g")
        manifest = dict(
            protocol="E",
            utc=datetime.now(timezone.utc).isoformat(),
            parent_config_sha256=parent_hash(),
            splits=SPLITS,
            scales=SCALES,
            code_sha256=sha(Path(__file__)),
            scipy=scipy.__version__,
            numpy=np.__version__,
            pandas=pd.__version__,
            design="Two speakers x two topics, four calls, all four cross-topic edges once. No repeated trials.",
            optimization="Maximize unique speakers then unique episodes then quartets using exact binary MILP. First certified optimum with sorted candidates.",
            length=dict(
                full_max_ratio=LIMIT,
                gap="abs(x-y)/(x+y), normalized words and actual dialogue acts",
                mean_gap_tolerance=MEAN,
                cdf_tolerance=CDF,
                cutoffs=CUTS,
            ),
            decision=DECISION,
            files={f.name: sha(f) for f in folder.glob("*.csv")},
        )
        (folder / "config.json").write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
        folder.rename(ROOT)
    with PIN.open("xb") as target:
        target.write((ROOT / "config.json").read_bytes())
    print("Frozen", sha(PIN))
    return verify()


def verify():
    if PIN.read_bytes() != (ROOT / "config.json").read_bytes():
        raise ValueError("Changed Protocol E manifest")
    meta = json.loads(PIN.read_text())
    if (
        meta["code_sha256"] != sha(Path(__file__))
        or meta["parent_config_sha256"] != parent_hash()
        or meta["decision"] != DECISION
    ):
        raise ValueError("Changed code, parent or decision")
    for name, expected in meta["files"].items():
        if sha(ROOT / name) != expected:
            raise ValueError(f"Digest mismatch: {name}")
    trials = pd.read_csv(ROOT / "trials.csv")
    if set(trials.partition) != set(SPLITS):
        raise ValueError("Unexpected partition")
    datasets = {}
    for split in SPLITS:
        _, ep = inputs(split)
        subset = trials[trials.partition == split].reset_index(drop=True)
        verify_quartets(subset, ep)
        datasets[split] = (subset, ep)
    for field in ("speaker", "conversation"):
        if set(datasets["train"][1][field]) & set(datasets["development"][1][field]):
            raise ValueError(f"Shared {field}")
    return datasets


if __name__ == "__main__":
    freeze()
