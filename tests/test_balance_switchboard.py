import numpy as np
import pandas as pd
import pytest

from scripts.balance_switchboard import save_protocol, swap_delta, verify_files


def test_swap_delta_matches_full_graph_recomputation():
    # Swapping 0 and 3 gains a call. The third partition keeps its sides but
    # its target volume changes. Other proposals exercise losses and ties.
    group = np.array([0, 0, 0, 1, 1, 2, 2])
    edges = [(0, 4), (3, 1), (0, 2), (1, 2), (5, 6), (2, 5)]
    x = np.array([[2.0, i - 2.0, 0.5 - i / 5] for i in range(len(edges))])
    expected = np.bincount(group) / len(group)
    connections = np.zeros((len(group), 3, 3))
    for (i, j), row in zip(edges, x):
        connections[i, group[j]] += row
        connections[j, group[i]] += row

    def recompute(labels):
        totals = np.zeros((3, 3))
        for (i, j), row in zip(edges, x):
            if labels[i] == labels[j]:
                totals[labels[i]] += row
        total = sum(totals[:, 0])
        score = 0.0
        for p, (n, u, v) in enumerate(totals):
            score += -n + 0.8 * (
                2.5 * (u * u + v * v) + 1.5 * (n - expected[p] * total) ** 2
            ) / max(n, 1)
        return totals, score

    totals, before = recompute(group)
    a, b = np.array([0, 1, 2, 3]), np.array([3, 5, 6, 5])
    estimate = swap_delta(totals, connections, group, a, b, expected, 0.8)
    for i, j, delta in zip(a, b, estimate):
        swapped = group.copy()
        swapped[i], swapped[j] = group[j], group[i]
        assert delta == pytest.approx(recompute(swapped)[1] - before)


def test_manifests_are_repeatable_and_refuse_changes(tmp_path):
    exports = {"episodes.csv": pd.DataFrame({"episode": ["a:1"]})}
    save_protocol(tmp_path, exports, {"seed": 42})
    original = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    save_protocol(tmp_path, exports, {"seed": 42})
    with pytest.raises(FileExistsError):
        save_protocol(tmp_path, exports, {"seed": 43})
    exports["episodes.csv"].loc[0, "episode"] = "b:1"
    with pytest.raises(FileExistsError):
        save_protocol(tmp_path, exports, {"seed": 42})
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == original
    (tmp_path / "episodes.csv").write_text("damaged")
    with pytest.raises(ValueError, match="Manifest mismatch"):
        verify_files(tmp_path)
