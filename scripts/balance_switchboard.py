"""Build and verify the frozen Switchboard D and D-long protocols."""

import hashlib
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

from src.paths import PROJECT_ROOT, RESULTS_DIR
from src.privacy.reference import SCALES, SCRIPTS, script
from src.privacy.switchboard import PARTITIONS, build_trials, partition_calls

ROOT = RESULTS_DIR / "switchboard"


SEEDS = range(42, 54)
STEPS = 500
GAP = 0.05


def cost(totals, expected, weight):
    """Global objective for one allocation or a batch of candidate allocations."""
    n = totals[..., 0]
    target = n.sum(axis=-1, keepdims=True) * expected
    skew = (totals[..., 1:] ** 2).sum(axis=-1)
    penalty = (2.5 * skew + 1.5 * (n - target) ** 2) / np.maximum(n, 1)
    return (-n + weight * penalty).sum(axis=-1)


def swap_delta(totals, connections, group, a, b, expected, weight):
    """Nonadjacent swaps change two feature sums and all three volume targets."""
    after = np.repeat(totals[None], len(a), axis=0)
    for i, j in ((a, b), (b, a)):
        g = group[i]
        after[np.arange(len(a)), g] = totals[g] + connections[j, g] - connections[i, g]
    return cost(after, expected, weight) - cost(totals, expected, weight)


def optimize(rows, assignment, seed=42, steps=STEPS):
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

        change = swap_delta(totals, connections, group, a, b, expected, weight)
        k = change.argmin()
        if change[k] < -1e-9:
            i, j = a[k], b[k]
            group[i], group[j] = group[j], group[i]
    return {s: PARTITIONS[g] for s, g in zip(ids, group)}


def search(rows, table, callers):
    attempts = []
    for seed in SEEDS:
        assignment = optimize(rows, table.partition.to_dict(), seed)
        episodes = partition_calls(rows, callers, assignment).query("status=='retained'")
        trials = build_trials(episodes, callers, table.sex.to_dict()).query("primary")
        sides = episodes.set_index("episode").loc[pd.concat([trials.episode_a, trials.episode_b])]
        record = dict(seed=seed, calls=len(episodes) // 2, trials=len(trials))
        for unit, df in [("episode", episodes), ("trial", sides)]:
            for name in ["segments", "words"]:
                med = df.groupby("partition")[name].median().reindex(PARTITIONS)
                if med.isna().any():
                    raise ValueError("Missing partition")
                record[f"{unit}_{name}"] = med.max() / med.min() - 1
        attempts.append(record)
    runs = pd.DataFrame(attempts)
    runs["worst"] = runs.filter(regex="^(episode|trial)_").max(axis=1)
    runs["eligible"] = runs.worst <= GAP
    eligible = runs[runs.eligible]
    if eligible.empty:
        raise ValueError("No feasible allocation")
    return runs, int(eligible.loc[eligible.calls.idxmax(), "seed"])


def verify_matcher(sources, trials, sex):
    """Replay notebook 16 against the pinned upstream matcher."""
    with (
        patch.object(sys, "path", [str(SCRIPTS), *sys.path]),
        patch.dict(sys.modules, {"utils": script("utils")}),
    ):
        matcher = script("match_trials")
    lines = {}
    for (call, speaker), group in sources.groupby(["conversation", "speaker"]):
        lines.setdefault(call, {})[speaker] = group.cleaned.tolist()
    expected = sources.groupby("episode").normalized.agg(list)
    assert trials.trial_id.is_unique
    for start in range(0, len(trials), 500):
        check = trials.iloc[start : start + 500].sort_values("label", ascending=False)
        pos, neg = [], []
        for r in check.itertuples():
            a, b = (
                [sex[r.speaker_a], r.conversation_a, "", r.topic_a],
                [sex[r.speaker_b], r.conversation_b, "", r.topic_b],
            )
            if r.label:
                pos.append({"PIN": r.speaker_a, "call 1": a, "call 2": b})
            else:
                neg.append([[r.speaker_a, *a], [r.speaker_b, *b]])
        with TemporaryDirectory() as tmp:
            p, q = Path(tmp) / "pos.json", Path(tmp) / "neg.json"
            p.write_text(json.dumps(pos))
            q.write_text(json.dumps(neg))
            for scale in SCALES:
                limit = None if scale == "full" else scale
                matched = matcher._build_matched_trials_from_info(p, q, lines, lines, limit)
                assert len(matched) == len(check)
                for pair, r in zip(matched, check.itertuples()):
                    assert pair["label"] == r.label
                    assert pair["call 1"] == expected[r.episode_a][:limit]
                    assert pair["call 2"] == expected[r.episode_b][:limit]

    print("Verified", len(trials), "pairs at", SCALES)


def summarize(protocols):
    coverage_rows, exposure_rows = [], []
    for protocol, (episodes_frame, pool, primary) in protocols.items():
        for split in ("all", *PARTITIONS):
            ep, pairs, selected = [
                frame if split == "all" else frame.loc[frame.partition.eq(split)]
                for frame in (episodes_frame, pool, primary)
            ]
            positive_ids = set(ep.groupby("speaker").topic.nunique().loc[lambda x: x >= 2].index)
            assert positive_ids == set(selected.loc[selected.label.eq(1), "speaker_a"])
            coverage_rows.append(
                dict(
                    protocol=protocol,
                    split=split,
                    episodes=len(ep),
                    used_episodes=len(set(selected.episode_a) | set(selected.episode_b)),
                    topics=ep.topic.nunique(),
                    speakers=ep.speaker.nunique(),
                    positive_eligible=len(positive_ids),
                    calls=ep.conversation.nunique(),
                    candidates=len(pairs),
                    used_speakers=len(set(selected.speaker_a) | set(selected.speaker_b)),
                    used_calls=len(set(selected.conversation_a) | set(selected.conversation_b)),
                    positive=selected.label.sum(),
                    negative=selected.label.eq(0).sum(),
                    trials=len(selected),
                    positive_pct=100 * selected.label.mean(),
                )
            )
            a = selected.episode_a.map(episodes_frame.set_index("episode").segments)
            b = selected.episode_b.map(episodes_frame.set_index("episode").segments)
            for scale in SCALES:
                limit = None if scale == "full" else scale
                short_a, short_b = a.lt(limit or 0), b.lt(limit or 0)
                for unit, values in [("episode", ep.segments), ("trial side", pd.concat([a, b]))]:
                    exposed = values if limit is None else values.clip(upper=limit)
                    exposure_rows.append(
                        dict(
                            protocol=protocol,
                            split=split,
                            scale=scale,
                            unit=unit,
                            count=len(values),
                            minimum=exposed.min(),
                            p10=exposed.quantile(0.1),
                            p25=exposed.quantile(0.25),
                            median=exposed.median(),
                            mean=exposed.mean(),
                            p75=exposed.quantile(0.75),
                            p90=exposed.quantile(0.9),
                            maximum=exposed.max(),
                            short_units=values.lt(limit or 0).sum(),
                            short_trials=(short_a | short_b).sum(),
                            both_short=(short_a & short_b).sum(),
                        )
                    )
    return pd.DataFrame(coverage_rows), pd.DataFrame(exposure_rows)


def save_protocol(directory, exports, metadata):
    directory.mkdir(exist_ok=True)
    payload = {
        name: frame.to_csv(index=False, lineterminator="\n").encode()
        for name, frame in exports.items()
    }
    metadata = dict(
        metadata, manifest_sha256={k: hashlib.sha256(v).hexdigest() for k, v in payload.items()}
    )
    payload["config.json"] = json.dumps(metadata, indent=2, sort_keys=True).encode()
    for name, data in payload.items():
        path = directory / name
        if path.exists() and path.read_bytes() != data:
            raise FileExistsError(f"Version changed outputs separately for {name}")
    for name, data in payload.items():
        path = directory / name
        if not path.exists():
            with path.open("xb") as f:
                f.write(data)
        assert path.read_bytes() == data
    print("Verified", directory.name)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_files(directory):
    metadata = json.loads((directory / "config.json").read_text())
    for name, checksum in metadata["manifest_sha256"].items():
        if digest(directory / name) != checksum:
            raise ValueError(f"Manifest mismatch: {directory.name}/{name}")
    return metadata


def validate(episodes, candidates, trials, sources, table, callers):
    lookup = episodes.set_index("episode", verify_integrity=True)
    assignment = table.partition.to_dict()
    for r in episodes.itertuples():
        assert all(assignment[s] == r.partition for s in callers[r.conversation])
    assert episodes.groupby("conversation").partition.nunique().eq(1).all()
    assert episodes.groupby("speaker").partition.nunique().eq(1).all()
    assert sources.position.eq(sources.groupby("episode").cumcount() + 1).all()
    assert sources.groupby("episode").size().to_dict() == lookup.segments.to_dict()
    assert sources.groupby("episode").n_words.sum().to_dict() == lookup.words.to_dict()
    for col in ["speaker", "conversation", "partition"]:
        assert sources.episode.map(lookup[col]).equals(sources[col])
    assert candidates.trial_id.is_unique and candidates.label.isin([0, 1]).all()
    assert (
        not candidates.apply(lambda row: tuple(sorted((row.episode_a, row.episode_b))), axis=1)
        .duplicated()
        .any()
    )
    for side in ["a", "b"]:
        for col in ["speaker", "conversation", "topic", "partition"]:
            expected = candidates[col if col == "partition" else f"{col}_{side}"]
            assert candidates[f"episode_{side}"].map(lookup[col]).equals(expected)
    pos = candidates.label.eq(1)
    assert candidates.speaker_a.eq(candidates.speaker_b).equals(pos)
    assert candidates.topic_a.ne(candidates.topic_b).equals(pos)
    assert candidates.loc[pos, "conversation_a"].ne(candidates.loc[pos, "conversation_b"]).all()
    assert candidates.loc[pos, "primary"].all()
    pd.testing.assert_frame_equal(candidates[candidates.primary], trials)
    verify_matcher(sources, trials, table.sex.to_dict())


def diagnostics(episodes, trials, reference):
    sides = episodes.set_index("episode").loc[pd.concat([trials.episode_a, trials.episode_b])]
    rows = []
    for unit, frame in [("episode", episodes), ("trial side", sides)]:
        for split, group in frame.groupby("partition"):
            other = frame[frame.partition != split]
            shares = group.topic.value_counts(normalize=True).reindex(reference.index, fill_value=0)
            for col in ["segments", "words"]:
                stats = group[col].describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9]).to_dict()
                distances = {
                    f"w1_{p}": wasserstein_distance(group[col], g[col])
                    for p, g in other.groupby("partition")
                }
                rows.append(
                    dict(
                        unit=unit,
                        split=split,
                        measure=col,
                        topics=group.topic.nunique(),
                        topic_tv=(shares - reference).abs().sum() / 2,
                        **stats,
                        **distances,
                    )
                )
    return pd.DataFrame(rows).fillna(0)


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to enable integrity checks")
    base = ROOT / "protocol_aggazzotti"
    parent = verify_files(base)
    assert list(SCALES) == parent["scales"]
    rows = pd.read_csv(base / "episodes.csv", dtype={"speaker": str}).drop(columns="strict_status")
    table = pd.read_csv(base / "assignments.csv", dtype=str).set_index(
        "speaker", verify_integrity=True
    )
    callers = rows.groupby("conversation").speaker.agg(tuple).to_dict()
    assert set(rows.speaker) == set(table.index)
    runs, seed = search(rows, table, callers)
    print(runs.to_string(index=False))
    assignment = optimize(rows, table.partition.to_dict(), seed)
    assert (
        pd.Series(assignment).value_counts().to_dict() == table.partition.value_counts().to_dict()
    )
    table["partition"] = pd.Series(assignment)
    episodes = partition_calls(rows, callers, assignment).query("status=='retained'")
    assert episodes.groupby("conversation").size().eq(2).all()
    candidates = build_trials(episodes, callers, table.sex.to_dict())
    trials = candidates[candidates.primary]
    sources = pd.read_csv(
        base / "source_segments.csv", dtype={"speaker": str}, keep_default_na=False
    )
    sources = sources[sources.episode.isin(episodes.episode)].copy()
    sources["partition"] = sources.speaker.map(assignment)
    prefix = sources[sources.position <= 75].groupby("episode").n_words.sum()
    long = episodes.assign(prefix_words=episodes.episode.map(prefix)).query(
        "segments>=75 and prefix_words>=300"
    )

    def subset(frame):
        return frame[frame.episode_a.isin(long.episode) & frame.episode_b.isin(long.episode)]

    configs = dict(
        scales=list(SCALES),
        seed=42,
        search_seed=seed,
        search_seeds=list(SEEDS),
        steps=STEPS,
        proposals=3000,
        ramp=240,
        weights=[2.5, 1.5],
        max_gap=GAP,
        selection="Max calls then earliest feasible seed, episode and trial-side word and segment median gaps",
        packages={
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "python": sys.version.split()[0],
        },
        code_sha256={
            name: digest(PROJECT_ROOT / name)
            for name in [
                "scripts/balance_switchboard.py",
                "src/privacy/switchboard.py",
                "src/privacy/reference.py",
                "external/speech-attribution/scripts/create_trials.py",
                "external/long-form-speech-anonymization/scripts/content_anonymization/match_trials.py",
                "external/long-form-speech-anonymization/scripts/content_anonymization/utils.py",
            ]
        },
    )
    for key in [
        "corpus",
        "positions",
        "labels",
        "sampling",
        "upstream_revision",
        "attribution_revision",
    ]:
        configs[key] = parent[key]
    for name, folder, ep, pool, primary in [
        ("D", "protocol_balanced", episodes, candidates, trials),
        ("D-long", "protocol_balanced_long", long, subset(candidates), subset(trials)),
    ]:
        src = sources[sources.episode.isin(ep.episode)]
        validate(ep, pool, primary, src, table, callers)
        coverage, exposure = summarize({name: (ep, pool, primary)})
        print(coverage.to_string(index=False))
        exports = {
            "episodes.csv": ep,
            "candidates.csv": pool,
            "trials.csv": primary,
            "source_segments.csv": src,
            "assignments.csv": table.reset_index(),
            "coverage.csv": coverage,
            "exposure.csv": exposure,
            "diagnostics.csv": diagnostics(ep, primary, rows.topic.value_counts(normalize=True)),
        }
        metadata = dict(
            configs,
            protocol=name,
            parent=base.name,
            parent_config_sha256=digest(base / "config.json"),
            input_sha256=parent["manifest_sha256"],
        )
        if name == "D":
            exports["search.csv"] = runs
        else:
            assert not exposure.short_trials.any()
            metadata.update(
                minimum_source_segments=75,
                minimum_words_in_prefix=300,
                rule="Filter both sides without changing D labels, orientation or sampling",
            )
        base = ROOT / folder
        save_protocol(base, exports, metadata)
        parent = verify_files(base)


if __name__ == "__main__":
    main()
