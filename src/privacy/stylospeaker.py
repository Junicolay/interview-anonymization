"""Topic-matched StyloSpeaker training and frozen D development evaluation."""

import hashlib
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from src.paths import DATA_DIR, RESULTS_DIR
from src.privacy import switchboard_baseline as baseline

REVISION = "1944122dafce390ba977a7ab1d820d9e92097851"
CACHE = DATA_DIR / "cache" / "stylospeaker"
SOURCE = CACHE / "source"
ROOT = RESULTS_DIR / "switchboard"
FILES = {
    "stylometric_analysis.py": "701621ce0693be302bed40a9f7a8c08ea6046a62fe825e32c699ffa924f0343f",
    "stylometric_features.py": "d6b0e723fa5dc0dbd215e68bb118563c8ff7ee22fce5e8c6fd75c80107856150",
    "comparison_lists_augmented.json": "a623c56f93fcd67a30dc0ada2b02ab50609497af17faffeb8c0f5c508c2fe6c9",
    "function_words_augmented.json": "7a571ee8c5077107cbb346a84332e58e84da3ee103f08fd769e76ae46f4802c9",
    "config.yaml": "e3ba9ea6b101a35aaef47f8dc4a8d8ec3f646df72772cd8ec0a7dc767f6d4816",
}
MODELS = ("tokenize/combined", "mwt/combined", "pos/combined_nocharlm", "pretrain/conll17")


def load_data(split):
    if split not in ("train", "development"):
        raise ValueError("Only train and development are permitted")
    from scripts.diagnose_switchboard_sluar import diagnostic_directory

    directory = diagnostic_directory(ROOT)
    with TemporaryDirectory() as temp:
        d = Path(temp) / directory.name
        d.mkdir()
        for name in ("trials.csv", "episodes.csv", "source_segments.csv"):
            with (directory / name).open("rb") as src, (d / name).open("wb") as dst:
                dst.write(next(src))
                for line in src:
                    partition = (
                        line.split(b",", 2)[1] if name == "trials.csv" else line.rsplit(b",", 2)[-2]
                    )
                    if partition == split.encode():
                        dst.write(line)
        trials, scales, prefixes = baseline.prepare(Path(temp), split=split, full_cohort=True)
        ep = (
            pd.read_csv(d / "episodes.csv")
            .set_index("episode", drop=False)
            .loc[sorted(baseline.sides(trials))]
        )
    if (
        len(trials) != {"train": 5808, "development": 1430}[split]
        or not ep.partition.eq(split).all()
    ):
        raise ValueError("Unexpected coverage")
    for k, count in ep.segments.items():
        if len(prefixes[k, "full"]) != count:
            raise ValueError("Incomplete transcript")
    return trials, ep, {key: " ".join(v) for key, v in prefixes.items()}


def match_training(trials, ep):
    """Maximize retained positive edges in each topic pair via a partial derangement."""
    groups = {}
    for a, b in trials.loc[trials.label.eq(1), ["episode_a", "episode_b"]].itertuples(index=False):
        a, b = sorted((a, b), key=lambda k: ep.at[k, "topic"])
        topics = (ep.at[a, "topic"], ep.at[b, "topic"])
        if topics[0] == topics[1] or ep.at[a, "speaker"] != ep.at[b, "speaker"]:
            raise ValueError("Invalid cross-topic positive")
        groups.setdefault(topics, []).append((a, b))
    rows = []
    for pairs in groups.values():
        speakers = np.array([ep.at[a, "speaker"] for a, _ in pairs])
        cost = np.where(speakers[:, None] == speakers, np.inf, 0.0)
        np.fill_diagonal(cost, 1.0)
        left, right = linear_sum_assignment(cost)
        for i, j in zip(left, right, strict=True):
            if i != j:
                a, b = pairs[i]
                rows.extend([(a, b, 1), (a, pairs[j][1], 0)])
    result = pd.DataFrame(rows, columns=["episode_a", "episode_b", "label"])
    if result.empty:
        raise ValueError("No matchable training strata")
    for col in ("episode_a", "episode_b"):
        if sorted(result[col][result.label == 0]) != sorted(result[col][result.label == 1]):
            raise ValueError("Unbalanced endpoint exposure")
    return result


def load_official():
    for name, digest in FILES.items():
        if hashlib.sha256((SOURCE / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected StyloSpeaker resource {name}")
    for path in (SOURCE, CACHE / "packages"):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    import stylometric_analysis as official

    return official


def nlp_pipeline(official):
    return official.stanza.Pipeline(
        lang="en",
        dir=str(CACHE),
        package=None,
        processors={"tokenize": "combined", "mwt": "combined", "pos": "combined_nocharlm"},
        use_gpu=False,
        pos_batch_size=500,
        download_method=None,
    )


def extract(official, nlp, texts):
    # Reuse the authors' conversion exactly, substituting one persistent CPU pipeline.
    with patch.object(official.stanza, "Pipeline", return_value=nlp):
        docs = official.preprocess_texts(texts)
    if len(docs) != len(texts) or any(not doc["words"] for doc in docs):
        raise ValueError("Missing Stanza output or empty lexical document")
    features = official.get_stylo_features(docs, str(SOURCE))
    return [(doc["pos_tags"], vec) for doc, vec in zip(docs, features, strict=True)]


def cohort():
    train, te, tx = load_data("train")
    dev, de, dx = load_data("development")
    if set(te.speaker) & set(de.speaker) or set(te.conversation) & set(de.conversation):
        raise ValueError("Partitions overlap")
    pairs = match_training(train, te)
    used = baseline.sides(pairs)
    texts = {k: v for k, v in tx.items() if k[0] in used}
    texts.update(dx)
    return pairs, dev, te, de, texts


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def preprocess(official, texts, dest):
    """Cache compact POS and feature rows per exact input, without retaining Stanza graphs."""
    import torch
    from time import perf_counter

    start = perf_counter()
    path = dest / "features.jsonl"
    done = set()
    if path.exists():
        with path.open() as f:
            done = {json.loads(line)[0] for line in f}
    todo = sorted(
        (t for t in set(texts.values()) if digest(t) not in done), key=lambda t: (len(t), t)
    )
    print(len(todo), "unique documents remaining", flush=True)
    if not todo:
        return
    nlp = nlp_pipeline(official)
    with path.open("a") as file, torch.inference_mode():
        for i in range(0, len(todo), 32):
            batch = todo[i : i + 32]
            rows = extract(official, nlp, batch)
            for text, (pos, vec) in zip(batch, rows, strict=True):
                file.write(json.dumps([digest(text), pos, vec], allow_nan=False) + "\n")
            file.flush()
            if i % 320 == 0:
                print(i, len(batch[-1]), round(perf_counter() - start, 2), flush=True)
    print("Extraction seconds", perf_counter() - start, flush=True)


PRIMARY = "diffabsprod"
VARIANTS = (PRIMARY, "diffabs")


def verify_pairs(pairs, ep):
    """Assert the label, full topic-pair and endpoint balance of derived trials."""
    a, b = pairs.episode_a, pairs.episode_b
    if not a.map(ep.speaker).eq(b.map(ep.speaker)).equals(pairs.label.eq(1)):
        raise ValueError("Pair identity mismatch")
    if (
        a.map(ep.topic).eq(b.map(ep.topic)).any()
        or a.map(ep.conversation).eq(b.map(ep.conversation)).any()
    ):
        raise ValueError("Shared topic or call")
    strata = (
        pairs.assign(first=a.map(ep.topic), second=b.map(ep.topic))
        .groupby(["first", "second", "label"])
        .size()
        .unstack(fill_value=0)
    )
    if not strata[0].equals(strata[1]):
        raise ValueError("Topic imbalance")
    for col in (a, b):
        if sorted(col[pairs.label == 0]) != sorted(col[pairs.label == 1]):
            raise ValueError("Unbalanced endpoint exposure")
    return len(strata)


def fit_documents(train_texts, dev_texts, cache):
    """Reproduce the authors' FeatureUnion over deduplicated training documents."""
    from scipy.sparse import csr_matrix, hstack
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import StandardScaler
    import yaml

    config = yaml.safe_load((SOURCE / "config.yaml").read_text())
    train = sorted(set(train_texts))
    texts = train + sorted(set(dev_texts) - set(train))
    tags, stylo = zip(*(cache[digest(t)] for t in texts), strict=True)
    blocks = []
    fitted = {}
    for name, source, analyzer in [
        ("char", texts, "char"),
        ("tok", texts, "word"),
        ("pos", tags, "word"),
    ]:
        vec = TfidfVectorizer(
            analyzer=analyzer,
            ngram_range=tuple(config[name + "_ngram_range"]),
            lowercase=True,
            min_df=0.1,
            norm="l2",
            max_features=2000,
        )
        vec.fit(source[: len(train)])
        fitted[name] = vec
        blocks.append(vec.transform(source))
    scaler = StandardScaler().fit(stylo[: len(train)])
    fitted["stylo"] = scaler
    blocks.append(csr_matrix(scaler.transform(stylo)))
    matrix = hstack(blocks, format="csr")
    return fitted, {text: matrix[i] for i, text in enumerate(texts)}


def pair_matrix(pairs, docs, mode):
    """Sparse batch equivalent of official build_pairwise_matrix, checked during each fit."""
    from scipy.sparse import vstack, hstack

    left = vstack([docs[k] for k in pairs.episode_a], format="csr")
    right = vstack([docs[k] for k in pairs.episode_b], format="csr")
    delta = abs(left - right)
    if mode == "diffabs":
        return delta
    if mode == "diffabsprod":
        return hstack([delta, left.multiply(right)], format="csr")
    raise ValueError("Unknown feature combination")


def transform_documents(fitted, texts, cache):
    """Transform new texts using only previously fitted vocabularies, IDF and scaler."""
    from scipy.sparse import csr_matrix, hstack

    tags, stylo = zip(*(cache[digest(t)] for t in texts), strict=True)
    blocks = [
        fitted["char"].transform(texts),
        fitted["tok"].transform(texts),
        fitted["pos"].transform(tags),
        csr_matrix(fitted["stylo"].transform(stylo)),
    ]
    return hstack(blocks, format="csr")


def predict(frame, docs, clf, mode):
    chunks = []
    for i in range(0, len(frame), 128):
        chunks.append(clf.predict_proba(pair_matrix(frame.iloc[i : i + 128], docs, mode))[:, 1])
    return frame.assign(score=np.concatenate(chunks))


def controlled_recognition(dest):
    """Paired score diagnostics for the prespecified 75-act operating budget."""
    import joblib
    from threadpoolctl import threadpool_limits

    trials, ep, texts = load_data("development")
    with (dest / "features.jsonl").open() as f:
        cache = {key: (tags, vec) for key, tags, vec in map(json.loads, f)}
    # Only load the artifact produced by this experiment, never an external classifier.
    model = joblib.load(dest / f"{PRIMARY}_75.joblib")
    matrix = transform_documents(model["encoder"], [texts[k, 75] for k in ep.index], cache)
    docs = {k: matrix[i] for i, k in enumerate(ep.index)}
    candidates = {}
    requests = set()
    for a, b in trials.loc[trials.label.eq(1), ["episode_a", "episode_b"]].itertuples(index=False):
        for i, j in ((a, b), (b, a)):
            other = ep[
                (ep.speaker != ep.at[i, "speaker"])
                & ~ep.conversation.isin([ep.at[i, "conversation"], ep.at[j, "conversation"]])
            ]
            target = list(other.index[other.topic == ep.at[j, "topic"]])
            anchor = list(other.index[other.topic == ep.at[i, "topic"]])
            if target:
                candidates[i, j] = (target, anchor)
                requests.update((i, k) for k in target + anchor + [j])
    pairs = pd.DataFrame(sorted(requests), columns=["episode_a", "episode_b"])
    with threadpool_limits(limits=1):
        clf = model["classifier"]
        scores = (
            predict(pairs, docs, clf, PRIMARY).set_index(["episode_a", "episode_b"]).score.to_dict()
        )
        original = predict(trials, docs, clf, PRIMARY)
        saved = pd.read_csv(dest / f"{PRIMARY}_75_scores.csv")
        np.testing.assert_allclose(original.score, saved.score, atol=1e-10, rtol=0)
    wins = []
    effects = []
    for (i, j), (target, anchor) in candidates.items():
        positive = scores[i, j]
        ref = np.array([scores[i, k] for k in target])
        wins.append((ep.at[i, "speaker"], np.mean(positive > ref) + 0.5 * np.mean(positive == ref)))
        if anchor:
            effects.append(
                (positive - ref.mean(), np.mean([scores[i, k] for k in anchor]) - ref.mean())
            )
    means = pd.DataFrame(wins, columns=["speaker", "rate"]).groupby("speaker").rate.mean().values
    indices = np.random.default_rng(42).integers(len(means), size=(10000, len(means)))
    low, high = np.quantile(means[indices].mean(axis=1), [0.025, 0.975])
    speaker, topic = np.mean(effects, axis=0)
    return dict(
        anchors=len(means),
        directed_pairs=len(wins),
        win_rate=means.mean(),
        low=low,
        high=high,
        effect_pairs=len(effects),
        speaker_lift=speaker,
        topic_lift=topic,
    )


def measures(frame):
    auc, eer = baseline.script("evaluate_matched_trials").auc_eer(
        frame.label.to_numpy(), frame.score.to_numpy()
    )
    return float(eer), float(auc)


def evaluate_scale(official, n, train, dev, matched, de, texts, features, dest):
    import joblib
    from time import perf_counter

    start = perf_counter()
    ids = sorted(baseline.sides(train))
    fitted, rows = fit_documents(
        [texts[k, n] for k in ids], [texts[k, n] for k in de.index], features
    )
    docs = {k: rows[texts[k, n]] for k in [*ids, *de.index]}
    same_call = dev.episode_a.map(de.conversation) == dev.episode_b.map(de.conversation)
    results = []
    for mode in VARIANTS:
        tick = perf_counter()
        matrix = pair_matrix(train, docs, mode)
        ref = official.build_pairwise_matrix(
            list(zip(train.episode_a[:8], train.episode_b[:8], strict=True)), docs, mode
        )
        if (matrix[:8] != ref).nnz:
            raise ValueError("Pair features differ from official implementation")
        clf = official.LogisticRegression(max_iter=1000, random_state=19)
        clf.fit(matrix, train.label)
        if clf.n_iter_.max() >= 1000 or list(clf.classes_) != [0, 1]:
            raise ValueError("Invalid classifier fit")
        width = matrix.shape[1]
        del matrix
        joblib.dump(
            dict(encoder=fitted, classifier=clf, mode=mode, scale=n),
            dest / f"{mode}_{n}.joblib",
            compress=3,
        )

        scored = predict(dev, docs, clf, mode)
        controlled = predict(matched, docs, clf, mode)
        scored.to_csv(dest / f"{mode}_{n}_scores.csv", index=False)
        controlled.to_csv(dest / f"{mode}_{n}_controlled.csv", index=False)
        eer, auc = measures(scored)
        ceer, cauc = measures(controlled)
        result = dict(
            scale=str(n),
            mode=mode,
            eer=eer,
            roc_auc=auc,
            controlled_eer=ceer,
            controlled_auc=cauc,
            other_call_eer=measures(scored[~same_call])[0],
            same_call_negative_eer=measures(scored[same_call | scored.label.eq(1)])[0],
            positive_mean=scored.score[scored.label.eq(1)].mean(),
            negative_mean=scored.score[scored.label.eq(0)].mean(),
            features=width,
            iterations=int(clf.n_iter_[0]),
            fit_score_save_s=perf_counter() - tick,
        )
        results.append(result)
        print(result, flush=True)
    print("Scale seconds", n, perf_counter() - start, flush=True)
    return results


def fit_all(dest):
    from threadpoolctl import threadpool_limits

    official = load_official()
    pairs, dev, te, de, texts = cohort()
    matched = match_training(dev, de)
    strata = verify_pairs(pairs, te)
    diagnostic_strata = verify_pairs(matched, de)
    print(
        "Train",
        len(pairs),
        strata,
        "additional development",
        len(matched),
        diagnostic_strata,
        flush=True,
    )
    pairs.to_csv(dest / "training_pairs.csv", index=False)
    info = dict(
        train_pairs=len(pairs),
        train_episodes=len(baseline.sides(pairs)),
        train_topic_pairs=strata,
        dev_pairs=len(dev),
        controlled_pairs=len(matched),
        controlled_topic_pairs=diagnostic_strata,
    )
    (dest / "coverage.json").write_text(json.dumps(info, indent=2))
    with (dest / "features.jsonl").open() as f:
        features = {key: (tags, vec) for key, tags, vec in map(json.loads, f)}
    if set(features) != {digest(t) for t in texts.values()}:
        raise ValueError("Incomplete feature cache")
    rows = []
    with threadpool_limits(limits=1):
        for n in baseline.SCALES:
            rows.extend(evaluate_scale(official, n, pairs, dev, matched, de, texts, features, dest))
    result = pd.DataFrame(rows)
    result.to_csv(dest / "metrics.csv", index=False)
    return result
