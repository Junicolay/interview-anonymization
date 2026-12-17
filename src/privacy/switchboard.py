"""Adapt SwDA metadata to the pinned speech-attribution scripts."""

import json
import random
from collections import defaultdict
from contextlib import redirect_stdout
from io import StringIO
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from src.paths import PROJECT_ROOT
from src.utils import load_module

ATTRIBUTION_REVISION = "0ac64dc12c621dc3973d559e9e29acf1a9991283"
SCRIPTS = PROJECT_ROOT / "external" / "speech-attribution" / "scripts"
split = load_module("speech_split", SCRIPTS / "split_datasets.py")
create = load_module("speech_trials", SCRIPTS / "create_trials.py")
PARTITIONS = ("train", "development", "test")


def allocate_speakers(callers, seed=42, validation_fraction=1 / 3):
    """Draw a quarter for test, then one third of the remainder for development."""
    pins = sorted({s for pair in callers.values() for s in pair})
    table = StringIO(pd.DataFrame({"PIN": pins}).to_csv(index=False))
    *sets, _ = split.split_datasets(validation_fraction, 0.25, seed, table)
    return {s: part for part, group in zip(PARTITIONS, sets) for s in group.PIN}


def reduce_crossings(eligible, callers, allocation):
    """Increase mean within-partition call retention, giving each speaker equal weight.

    Keep eligible group sizes fixed. Move auxiliary interlocutors freely and
    swap eligible speakers only for strict improvements. Visit IDs in sorted
    order and stop at a local optimum. No trial labels or model outputs enter.
    """
    assigned = allocation.copy()
    degree = eligible.speaker.value_counts()
    speakers = sorted(degree.index)
    others = sorted(set(assigned) - set(speakers))
    edges = defaultdict(lambda: defaultdict(float))
    for row in eligible.sort_values(["speaker", "conversation"]).itertuples():
        a, b = callers[row.conversation]
        weight = 1 / degree[row.speaker]
        edges[a][b] += weight
        edges[b][a] += weight

    def connections(s):
        totals = dict.fromkeys(PARTITIONS, 0.0)
        for partner, weight in edges[s].items():
            totals[assigned[partner]] += weight
        return totals

    while True:
        for s in others:
            scores = connections(s)
            best = max(scores, key=scores.get)
            if scores[best] > scores[assigned[s]]:
                assigned[s] = best

        scores = {s: connections(s) for s in speakers}
        best_gain, swap = 1e-12, None
        for a, b in combinations(speakers, 2):
            x, y = assigned[a], assigned[b]
            if x == y:
                continue
            # An edge between the swapped speakers remains a crossing.
            gain = (
                scores[a][y] - scores[a][x] + scores[b][x] - scores[b][y] - 2 * edges[a].get(b, 0)
            )
            if gain > best_gain:
                best_gain, swap = gain, (a, b)
        if swap is None:
            return assigned
        a, b = swap
        assigned[a], assigned[b] = assigned[b], assigned[a]


def partition_calls(episodes, callers, allocation):
    """Flag whole calls crossing the speaker split, including unscored partners."""
    if episodes.duplicated(["speaker", "conversation"]).any():
        raise ValueError("Duplicate speaker–conversation row")
    audit = episodes.copy()
    audit["episode"] = audit.speaker + ":" + audit.conversation
    audit["partition"] = audit.speaker.map(allocation)
    crossing = {c for c, (a, b) in callers.items() if allocation[a] != allocation[b]}
    audit["status"] = "retained"
    audit.loc[audit.conversation.isin(crossing), "status"] = "crossing"
    return audit


def build_trials(rows, callers, sex, seed=42):
    """Return upstream hard pairs and mark the negative subsample for primary use."""
    if not rows.episode.is_unique:
        raise ValueError("Duplicate episode")
    sides = ["episode", "speaker", "conversation", "topic"]
    columns = ["trial_id", "partition", "label", "primary"] + [
        f"{field}_{side}" for side in ("a", "b") for field in sides
    ]
    records = []
    with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
        src, dest = Path(tmp) / "calls.json", Path(tmp) / "pairs.json"
        for part, group in rows.sort_values("episode").groupby("partition"):
            by_pin = defaultdict(list)
            all_calls = []
            lookup = {}
            for row in group.sample(frac=1, random_state=seed).itertuples():
                s, c = row.speaker, row.conversation
                entry = [sex[s], c, "AB"[callers[c].index(s)], row.topic]
                by_pin[s].append(entry)
                all_calls.append([s, *entry])
                lookup[s, c] = (row.episode, s, c, row.topic)
            n = len(group)
            src.write_text(json.dumps(by_pin))
            create.match_hardpos_trials(n * n, "", src, dest)
            pos = json.loads(dest.read_text())
            src.write_text(json.dumps(all_calls))
            create.match_hardneg_trials(src, n, "", dest)
            neg = json.loads(dest.read_text())
            selected = neg
            if len(neg) > len(pos):
                state = random.getstate()
                try:
                    random.seed(seed)
                    create.match_hardneg_trials(src, n, len(pos), dest)
                    selected = json.loads(dest.read_text())
                finally:
                    random.setstate(state)
            sampled = {(a[0], a[2], b[0], b[2]) for a, b in selected}
            for pair in pos:
                s = pair["PIN"]
                a, b = (lookup[s, pair[k][1]] for k in ("call 1", "call 2"))
                records.append((1, True, a, b, part))
            for left, right in neg:
                a, b = (lookup[x[0], x[2]] for x in (left, right))
                records.append((0, (a[1], a[2], b[1], b[2]) in sampled, a, b, part))
    return pd.DataFrame.from_records(
        [
            ("/".join([part, *sorted([a[0], b[0]])]), part, label, primary, *a, *b)
            for label, primary, a, b, part in records
        ],
        columns=columns,
    )
