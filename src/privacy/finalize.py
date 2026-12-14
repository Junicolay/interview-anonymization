"""Run generation and evaluation in separate GPU phases for Notebook 14."""

import gc
import os
from dataclasses import asdict

import torch

from src.privacy.anonymization import stable_fingerprint
from src.privacy.experiment import evaluate_condition, verify_condition
from src.privacy.generation import MODELS, anonymize, check_sources
from src.privacy.sluar import load_sluar_model


def prepare_tests(speakers, cache, generate=(), *, expected_partition=None):
    if not set(generate) <= set(MODELS):
        raise ValueError("Unknown model key")
    protocol = check_sources(speakers)
    protocol["partition_sha256"] = stable_fingerprint({"speakers": [asdict(p) for p in speakers]})
    protocol["source_test_lengths"] = {p.speaker_key: len(p.test_texts) for p in speakers}
    if expected_partition and protocol["partition_sha256"] != expected_partition:
        raise ValueError("Cohort or partition changed")
    tests = {}
    for key, model in MODELS.items():
        try:
            tests[key] = anonymize(
                speakers,
                cache,
                key,
                model,
                generate=key in generate,
                base_url=os.getenv("LLAMA_CPP_BASE_URL", "http://127.0.0.1:8000"),
            )
        except FileNotFoundError:
            if key in generate:
                raise
    return tests, protocol


def finish(speakers, root, tests, baseline, evaluate=False):
    verified = {"Original": baseline}
    bundle = None
    try:
        for key, texts in tests.items():
            model = MODELS[key]
            if evaluate:
                if bundle is None:
                    bundle = load_sluar_model(weights_file=os.getenv("SLUAR_WEIGHTS_FILE"))
                evaluate_condition(
                    bundle, speakers, root, condition=key, test_by_speaker=texts, model_id=model
                )
            if (root / key / "results.json").exists():
                verified[key] = verify_condition(speakers, root, key, texts, model)
    finally:
        del bundle
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return verified
