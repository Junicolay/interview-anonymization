"""Explore a separate length-balanced speaker allocation on complete SwDA calls."""

import numpy as np
import pandas as pd

from src.paths import RESULTS_DIR
from src.privacy.switchboard import PARTITIONS, build_trials, partition_calls

ROOT = RESULTS_DIR / "switchboard"


def optimize(rows, assignment, seed=42, steps=500):
    """Swap non-neighbor speakers, scoring retained sides at corpus quantiles."""
    rng = np.random.default_rng(seed)
    ids = sorted(assignment)
    group = np.array([PARTITIONS.index(assignment[s]) for s in ids])
    rows = rows.sort_values(["conversation", "speaker"])
    if (
        not rows.groupby("conversation").speaker.nunique().eq(2).all()
        or rows.duplicated(["conversation", "speaker"]).any()
    ):
        raise ValueError("Expected two distinct speakers per call")
    who = pd.Index(ids).get_indexer(rows.speaker)
    if (who < 0).any():
        raise ValueError("Missing speaker assignment")
    partner = who.reshape(-1, 2)[:, ::-1].ravel()
    adjacent = np.zeros((len(ids), len(ids)), bool)
    adjacent[who, partner] = True
    features = []
    for name in ["segments", "words"]:
        values = rows[name].to_numpy()
        cuts = np.unique(np.quantile(values, np.arange(1, 10) / 10))
        features.append(((values - values.mean()) / max(values.std(), 1))[:, None])
        features.append(values[:, None] <= cuts)
    x = np.column_stack(features).astype(float)
    x -= x.mean(axis=0)
    # Changes to an internal call affect both sides.
    x = np.column_stack([np.ones(len(x)), x])
    pair = x + x[np.arange(len(x)) ^ 1]
    expected = np.bincount(group, minlength=3) / len(ids)
    for step in range(steps):
        connections = np.zeros((len(ids), 3, x.shape[1]))
        np.add.at(connections, (who, group[partner]), pair)
        totals = np.zeros((3, x.shape[1]))
        np.add.at(totals, group[who], x * (group[who] == group[partner])[:, None])
        a, b = rng.integers(len(ids), size=(2, 3000))
        keep = (group[a] != group[b]) & ~adjacent[a, b]
        a, b = a[keep], b[keep]
        if not len(a):
            continue
        weight = min(1.0, (step + 1) / 240)

        def cost(t, g):
            n = t[:, 0]
            skew = (t[:, 1:] ** 2).sum(axis=1) / np.maximum(n, 1)
            return -n + weight * (
                2.5 * skew + 1.5 * (n - expected[g] * totals[:, 0].sum()) ** 2 / np.maximum(n, 1)
            )

        def delta(i, j):
            g = group[i]
            return cost(totals[g] + connections[j, g] - connections[i, g], g) - cost(totals[g], g)

        change = delta(a, b) + delta(b, a)
        k = change.argmin()
        if change[k] < -1e-9:
            i, j = a[k], b[k]
            group[i], group[j] = group[j], group[i]
    return {s: PARTITIONS[g] for s, g in zip(ids, group)}


def main():
    base = ROOT / "protocol_aggazzotti"
    rows = pd.read_csv(base / "episodes.csv", dtype={"speaker": str})
    table = pd.read_csv(base / "assignments.csv", dtype=str).set_index("speaker")
    callers = rows.groupby("conversation").speaker.agg(tuple).to_dict()
    attempts = []
    best = None
    for seed in range(42, 54):
        assignment = optimize(rows, table.partition.to_dict(), seed)
        episodes = partition_calls(rows.drop(columns="strict_status"), callers, assignment).query(
            "status=='retained'"
        )
        if (
            episodes.groupby("conversation").size().ne(2).any()
            or episodes.groupby("speaker").partition.nunique().gt(1).any()
        ):
            raise ValueError("Partition isolation failed")
        trials = build_trials(episodes, callers, table.sex.to_dict()).query("primary")
        sides = episodes.set_index("episode").loc[pd.concat([trials.episode_a, trials.episode_b])]
        record = dict(seed=seed, calls=len(episodes) // 2, trials=len(trials))
        for unit, df in [("episode", episodes), ("trial", sides)]:
            for name in ["segments", "words"]:
                med = df.groupby("partition")[name].median()
                record[f"{unit}_{name}"] = med.max() / med.min() - 1
        attempts.append(record)
        if max(list(record.values())[3:]) <= 0.05 and (
            best is None or record["calls"] > best[0]["calls"]
        ):
            best = record, assignment, episodes, trials
    print(pd.DataFrame(attempts).to_string(index=False))
    if best is None:
        raise ValueError("No feasible allocation")
    record, assignment, episodes, trials = best
    print(record)
    out = ROOT / "experimental_balanced"
    out.mkdir(exist_ok=True)
    table["partition"] = pd.Series(assignment)
    for name, frame in {
        "assignments": table.reset_index(),
        "episodes": episodes,
        "trials": trials,
        "search": pd.DataFrame(attempts),
    }.items():
        frame.to_csv(out / f"{name}.csv", index=False)


if __name__ == "__main__":
    main()
