"""Offline audit of frozen development trials. Does not select or reweight trials."""

import json

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import AutoTokenizer

from scripts.run_multited_expansion import OUT, REVIEW, pilot, validate_trials
from scripts.search_multited_commons import ROOT

PIN = ROOT / "protocols/multited_v2.json"


def load_verified():
    pin = json.loads(PIN.read_text())
    frozen = json.loads((OUT / "frozen.json").read_text())
    p = frozen["protocol"]
    if (
        pilot.sha256_json(p) != frozen["sha256"]
        or frozen["sha256"] != pin["sha256"]
        or pilot.sha256_file(REVIEW) != p["review"]
        or p["split"] != "development"
        or tuple(p["scales"]) != pilot.SCALES
    ):
        raise ValueError("Frozen protocol mismatch")
    trials = pd.DataFrame(p["trials"])
    validate_trials(p["records"], trials)
    return p["records"], trials


def controls(records, trials):
    lookup = {a["record_id"]: i for i, a in enumerate(records)}
    lidx = trials.recording_a.map(lookup).to_numpy()
    ridx = trials.recording_b.map(lookup).to_numpy()
    rows = []
    for s in pilot.SCALES:
        texts = [" ".join(a["utterances"][: None if s == "full" else s]) for a in records]
        x = TfidfVectorizer(stop_words="english", sublinear_tf=True).fit_transform(texts)
        sim = np.asarray(x[lidx].multiply(x[ridx]).sum(axis=1)).ravel()
        lengths = trials[f"gap_{s}"].to_numpy()
        result = dict(scale=str(s))
        for name, score in [("lexical", sim), ("length", -lengths)]:
            eer, auc = pilot.eer_auc(trials.assign(score=score))
            result.update({name + "_eer": eer, name + "_auc": auc})
        for label, side in [(1, "positive"), (0, "negative")]:
            mask = trials.label.to_numpy() == label
            result["log_gap_" + side] = lengths[mask].mean()
            result["tfidf_" + side] = sim[mask].mean()
        rows.append(result)
    return pd.DataFrame(rows)


def audit():
    records, trials = load_verified()
    tokenizer = AutoTokenizer.from_pretrained(
        pilot.sluar.TOKENIZER_ID, revision=pilot.sluar.TOKENIZER_REVISION, local_files_only=True
    )
    report = []
    for a in records:
        sizes = list(
            map(len, tokenizer(a["utterances"], truncation=False, verbose=False)["input_ids"])
        )
        report.append(
            dict(
                **{k: v for k, v in a.items() if k != "utterances"},
                utterance_count=len(sizes),
                words=pilot.count_words(a["utterances"]),
                over_512=sum(s > 512 for s in sizes),
                max_tokens=max(sizes),
            )
        )
    coverage = pd.DataFrame(report)
    coverage.to_csv(OUT / "coverage.csv", index=False)
    results = controls(records, trials)
    results.to_csv(OUT / "controls.csv", index=False)
    print(coverage.over_512.sum(), coverage.max_tokens.max())
    print(results.round(3).to_string(index=False))


if __name__ == "__main__":
    audit()
