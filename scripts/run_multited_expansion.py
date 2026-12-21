"""Version 2, independent speeches only. Freeze before any attacker is loaded."""

import itertools
import json
import re
from collections import defaultdict

from scipy.optimize import milp, LinearConstraint, Bounds
import numpy as np
import pandas as pd

from scripts import run_multited_cross_recording_baseline as pilot
from scripts.prepare_multited_expansion import UNITS
from scripts.search_multited_commons import ROOT

REVIEW = ROOT / "protocols/multited_segments.csv"
OUT = pilot.EXPERIMENT_ROOT / "expanded_v2"
MIN_SPEAKERS = 50


def reviewed_records():
    df = pd.read_csv(REVIEW, keep_default_na=False)
    if df.isna().any().any() or not df.video_id.is_unique or df.event.duplicated().any():
        raise ValueError("Repeated video or event")
    records = []
    for row in df.itertuples(index=False):
        path = next(
            (
                UNITS / f"{src}-{row.video_id}.json"
                for src in ("common-pile", "pleias")
                if (UNITS / f"{src}-{row.video_id}.json").exists()
            ),
            None,
        )
        if path is None:
            raise FileNotFoundError(row.video_id)
        a = json.loads(path.read_text())
        if (
            a["language"] != "en"
            or a["id"] != row.video_id
            or row.speaker not in a["names"]
            or not 0 <= row.start < row.stop <= len(a["units"])
            or a["license"]
            not in {
                "Creative Commons Attribution license (reuse allowed)",
                "Creative Commons - Attribution - https://creativecommons.org/licenses/by/4.0/",
            }
        ):
            raise ValueError(f"Check source for {row.video_id}")
        names = pilot.NAME_ALIASES.get(
            row.speaker,
            (rf"\b{re.escape(row.speaker)}\b", rf"\b{re.escape(row.speaker.split()[-1])}\b"),
        )
        names = (*names, rf"\b{re.escape(row.speaker.split()[0])}\b")
        units = [
            re.sub("|".join(names), " ", s, flags=re.I).strip()
            for s in a["units"][row.start : row.stop]
        ]
        records.append(
            dict(
                record_id=row.video_id,
                speaker=row.speaker,
                topic_fine=row.topic,
                event=row.event,
                source=a["source"],
                method=a["method"],
                url=a["url"],
                title=a["title"],
                channel=a["channel"],
                license=a["license"],
                start=row.start,
                stop=row.stop,
                sha256=pilot.sha256_file(path),
                utterances=[s for s in units if len(s.split()) >= 3],
            )
        )
    inventory = pilot.audit_inventory()
    for row in pilot.read_candidates().itertuples():
        if row.page_id not in set(inventory.loc[inventory.eligible, "page_id"]):
            continue
        a = pilot.load_transcript(row)
        records.append(
            dict(
                record_id=f"commons-{row.page_id}",
                speaker=row.matched_monoTED_speaker,
                topic_fine="policy",
                event=row.page_title,
                source="commons",
                method="punctuation",
                title=row.page_title,
                url=row.commons_url,
                license=row.license_short_name,
                channel=str(row.author),
                sha256=pilot.sha256_file(pilot.asr_cache_path(row.page_id)),
                utterances=list(pilot.clean_units(a["segments"], row.matched_monoTED_speaker)),
            )
        )
    return records


def matched_trials(records):
    """Match independent positive pairs, then swap endpoints within each quartet."""
    groups = defaultdict(list)
    words = {}
    for a in records:
        if len(a["utterances"]) < 75:
            continue
        groups[a["speaker"]].append(a)
        words[a["record_id"]] = np.log(
            [pilot.count_words(a["utterances"][: None if s == "full" else s]) for s in pilot.SCALES]
        )

    def gap(a, b):
        return np.abs(words[a["record_id"]] - words[b["record_id"]])

    def key(a):
        return a["topic_fine"], a["source"], a["method"]

    options = []
    for x, y in itertools.combinations(sorted(groups), 2):
        for a, b in itertools.permutations(groups[x], 2):
            for c, d in itertools.permutations(groups[y], 2):
                if key(b) != key(d):
                    continue
                pairs = ((a, b), (c, d), (a, d), (c, b))
                if any(left["event"] == r["event"] for left, r in pairs):
                    continue
                publisher = np.array([left["channel"] == r["channel"] for left, r in pairs])
                g = np.array([gap(left, r) for left, r in pairs])
                imbalance = np.abs(g[:2].mean(0) - g[2:].mean(0))
                # Optimize all six log length gaps with equal endpoint exposure.
                cost = (
                    imbalance.mean()
                    + np.abs(np.sort(g[:2], axis=0) - np.sort(g[2:], axis=0)).mean()
                    + abs(publisher[:2].mean() - publisher[2:].mean())
                )
                options.append((x, y, pairs, cost, g[:2].sum(0) - g[2:].sum(0)))
    rows = []
    chosen = []
    if options:
        # Maximum coverage first. Penalize both within-quartet and pooled length imbalance.
        speakers = sorted(groups)
        m = len(options)
        k = len(pilot.SCALES)
        incidence = np.zeros((len(speakers), m + k))
        for i, (x, y, *_) in enumerate(options):
            incidence[speakers.index(x), i] = incidence[speakers.index(y), i] = 1
        delta = np.array([o[4] for o in options]).T
        cost = np.array([o[3] for o in options])
        constraints = [LinearConstraint(incidence, 0, 1)]
        for sign in [-1, 1]:
            constraints.append(LinearConstraint(np.hstack([sign * delta, -np.eye(k)]), -np.inf, 0))
        bounds = Bounds(0, np.r_[np.ones(m), np.full(k, np.inf)])
        integral = np.r_[np.ones(m), np.zeros(k)]
        first = milp(
            np.r_[-np.ones(m), np.zeros(k)],
            integrality=integral,
            bounds=bounds,
            constraints=constraints,
        )
        if not first.success:
            raise ValueError(first.message)
        count = round(-first.fun)
        constraints.append(LinearConstraint(np.r_[np.ones(m), np.zeros(k)], count, count))
        result = milp(
            np.r_[cost, np.full(k, 1 / k)],
            integrality=integral,
            bounds=bounds,
            constraints=constraints,
            options={"mip_rel_gap": 0.01, "time_limit": 45},
        )
        if result.x is None:
            raise ValueError(result.message)
        chosen = [options[i][2] for i in np.flatnonzero(result.x[:m] > 0.5)]
        if len(chosen) != count:
            raise ValueError("Coverage mismatch")
    for quartet in chosen:
        for left, r in quartet:
            rows.append(
                dict(
                    trial_id=len(rows),
                    recording_a=left["record_id"],
                    recording_b=r["record_id"],
                    speaker_a=left["speaker"],
                    speaker_b=r["speaker"],
                    label=int(left["speaker"] == r["speaker"]),
                    **{
                        f"gap_{s}": float(g)
                        for s, g in zip(pilot.SCALES, gap(left, r), strict=True)
                    },
                )
            )
    return pd.DataFrame(
        rows,
        columns=[
            "trial_id",
            "recording_a",
            "recording_b",
            "speaker_a",
            "speaker_b",
            "label",
            *[f"gap_{s}" for s in pilot.SCALES],
        ],
    )


def validate_trials(records, trials):
    lookup = {a["record_id"]: a for a in records}
    exposure = []
    for label in (0, 1):
        frame = trials[trials.label == label]
        ids = sorted([*frame.recording_a, *frame.recording_b])
        if ids != sorted(lookup):
            raise ValueError("Unequal recording exposure")
        pairs = []
        for t in frame.itertuples():
            a, b = lookup[t.recording_a], lookup[t.recording_b]
            if (
                a["speaker"] != t.speaker_a
                or b["speaker"] != t.speaker_b
                or (t.speaker_a == t.speaker_b) != label
                or a["event"] == b["event"]
                or min(len(a["utterances"]), len(b["utterances"])) < 75
            ):
                raise ValueError("Invalid trial")
            pairs.append(tuple(sorted((r["topic_fine"], r["method"], r["source"]) for r in (a, b))))
        exposure.append(sorted(pairs))
    if exposure[0] != exposure[1] or len(trials) != len(lookup):
        raise ValueError("Imbalanced trial design")


def freeze(records, trials):
    ids = set(trials.recording_a) | set(trials.recording_b)
    used = [a for a in records if a["record_id"] in ids]
    if len({a["speaker"] for a in used}) < MIN_SPEAKERS:
        raise ValueError("Fewer than 50 matched speakers")
    validate_trials(used, trials)
    for a, b in itertools.combinations(used, 2):
        if (
            pilot.shingle_similarity(
                *[re.findall(r"\w+", " ".join(x["utterances"]).lower()) for x in (a, b)]
            )
            >= 0.25
        ):
            raise ValueError(f"Review overlapping speeches {a['record_id']} and {b['record_id']}")
    protocol = dict(
        records=used,
        trials=trials.to_dict("records"),
        review=pilot.sha256_file(REVIEW),
        scales=list(pilot.SCALES),
        split="development",
    )
    digest = pilot.sha256_json(protocol)
    path = OUT / "frozen.json"
    OUT.mkdir(exist_ok=True, parents=True)
    if not path.exists():
        with path.open("x") as f:
            json.dump(dict(sha256=digest, protocol=protocol), f)
    stored = json.loads(path.read_text())
    if stored["sha256"] != digest or pilot.sha256_json(stored["protocol"]) != digest:
        raise ValueError("Frozen protocol mismatch")
    return stored


def bounded_prefixes(prefixes, tokenizer):
    """Split only after selecting the frozen utterance prefix. Never drop a word."""
    texts = list(dict.fromkeys(u for prefix in prefixes.values() for u in prefix))

    def lengths(batch):
        return list(map(len, tokenizer(batch, truncation=False, verbose=False)["input_ids"]))

    def split(text, size):
        if size <= 512:
            return (text,)
        words = text.split()
        if len(words) < 2:
            raise ValueError("Single word exceeds context")
        mid = len(words) // 2
        parts = [" ".join(words[:mid]), " ".join(words[mid:])]
        return tuple(u for t, n in zip(parts, lengths(parts), strict=True) for u in split(t, n))

    lookup = {t: split(t, n) for t, n in zip(texts, lengths(texts), strict=True)}
    result = {k: tuple(u for t in prefix for u in lookup[t]) for k, prefix in prefixes.items()}
    return result, sum(len(parts) > 1 for parts in lookup.values())


def evaluate(frozen):
    import mlflow
    import torch
    from datetime import datetime, timezone
    from time import perf_counter
    import matplotlib.pyplot as plt

    protocol = frozen["protocol"]
    if pilot.sha256_json(protocol) != frozen["sha256"] or frozen != json.loads(
        (OUT / "frozen.json").read_text()
    ):
        raise ValueError("Freeze verification failed")
    records = protocol["records"]
    trials = pd.DataFrame(protocol["trials"])
    torch.set_num_threads(4)
    prefixes = pilot.make_prefixes(records)
    dest = OUT / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    dest.mkdir(exist_ok=False)
    mlflow.set_tracking_uri(f"sqlite:///{pilot.EXPERIMENT_ROOT / 'mlflow.db'}")
    experiment = "MultiTED independent recordings v2"
    if mlflow.get_experiment_by_name(experiment) is None:
        mlflow.create_experiment(experiment, artifact_location=(OUT / "mlartifacts").as_uri())
    mlflow.set_experiment(experiment)
    tables = []
    with mlflow.start_run(run_name="SLUAR and StyleDistance CPU development"):
        costs = {}
        run_id = mlflow.active_run().info.run_id
        print("MLflow", run_id, dest, flush=True)
        mlflow.log_params(
            dict(
                protocol=frozen["sha256"],
                speakers=trials.speaker_a.nunique(),
                bootstrap=pilot.BOOTSTRAP_DRAWS,
                seed=pilot.SEED,
                sluar=pilot.sluar.SLUAR_MODEL_REVISION,
                styledistance=pilot.sd.REVISION,
                device="cpu",
                context="bisect overlength units by word count after prefix selection",
            )
        )
        trials.to_csv(dest / "trials.csv", index=False)
        fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
        for model in ("SLUAR", "StyleDistance"):
            start = perf_counter()
            if model == "SLUAR":
                bundle = pilot.sluar.load_sluar_model(device="cpu", local_files_only=True)
                bounded, over = bounded_prefixes(prefixes, bundle.tokenizer)
                vectors, stats = pilot.sluar_prefixes.embed(
                    bundle,
                    bounded,
                    pilot.DATA_DIR / "cache/sluar_multited_cross_recording",
                    batch_size=32,
                    dynamic_padding=True,
                )
                del bundle
            else:
                encoder = pilot.sd.load_model()
                bounded, over = bounded_prefixes(prefixes, encoder.tokenizer)
                vectors, _, stats = pilot.sd.embed(encoder, bounded, batch_size=16)
            vectors = {prefix: vectors[bounded[k]] for k, prefix in prefixes.items()}
            costs[model] = dict(stats, seconds=perf_counter() - start, overlength_unique_units=over)
            print(model, costs[model], flush=True)
            mlflow.log_metric(model + "_overlength", over)
            mlflow.log_metric(model + "_inference_seconds", perf_counter() - start)
            scored = pilot.score_trials(trials, records, vectors, prefixes)
            scored["model"] = model
            scored.to_csv(dest / f"{model}_scores.csv", index=False)
            metrics, _, trend, _ = pilot.summarize_metrics(scored)
            tables.append(metrics)
            trend.to_csv(dest / f"{model}_trend.csv", index=False)
            for row in metrics.itertuples():
                mlflow.log_metrics(
                    {
                        f"{model}_{k}_{row.scale}": float(getattr(row, k))
                        for k in ("eer", "eer_ci_low", "eer_ci_high", "roc_auc")
                    }
                )
            ax.plot(metrics.scale, metrics.eer, marker="o", label=model)
            ax.fill_between(metrics.scale, metrics.eer_ci_low, metrics.eer_ci_high, alpha=0.15)
        ax.set(
            xlabel="Utterances",
            ylabel="EER",
            title="MultiTED development · 95% speaker bootstrap intervals",
        )
        ax.legend()
        fig.savefig(dest / "eer.png", dpi=150)
        plt.close(fig)
        pd.concat(tables).to_csv(dest / "metrics.csv", index=False)
        pilot.atomic_json(
            dest / "metadata.json", dict(mlflow_run=run_id, sha256=frozen["sha256"], costs=costs)
        )
        for file in ("controls.csv", "coverage.csv"):
            if (OUT / file).exists():
                mlflow.log_artifact(str(OUT / file))
        mlflow.log_artifacts(str(dest))
    return dest


if __name__ == "__main__":
    if (OUT / "frozen.json").exists():
        frozen = json.loads((OUT / "frozen.json").read_text())
        pin = json.loads((ROOT / "protocols/multited_v2.json").read_text())
        if frozen["sha256"] != pin["sha256"]:
            raise ValueError("Protocol pin mismatch")
        print(evaluate(frozen))
    else:
        records = reviewed_records()
        trials = matched_trials(records)
        print(evaluate(freeze(records, trials)))
