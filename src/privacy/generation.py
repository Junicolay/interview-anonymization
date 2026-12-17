"""Optional test-only generation. No backend is contacted on a cache hit."""

import json
import subprocess
import sys
import tempfile
import warnings
from dataclasses import replace
from pathlib import Path

import requests
from tqdm.auto import tqdm

from src.content.anonymization_io import load_jsonl
from src.paths import PROJECT_ROOT
from src.privacy import gemma, llamacpp
from src.privacy.anonymization import (
    build_test_only_prompts,
    reconstruct_test_only_outputs,
    speaker_response_cache_path,
    stable_fingerprint,
    validate_cached_responses,
    write_jsonl,
)


GEMMA3 = "google/gemma-3-4b-it"
GEMMA4 = "google/gemma-4-31B-it-qat-q4_0-gguf"
# Only the historical model revision uses the original unversioned key.
_LEGACY_GEMMA3_REVISION = "093f9f388b31de276ce2de164bdc2081324b9767"
GEMMA3_REVISION = _LEGACY_GEMMA3_REVISION
RUNNERS = {
    "gemma3_4b": ("local_hf", gemma),
    "gemma4_31b": ("llama_cpp", llamacpp),
}


def prompt_partition(partition):
    # generate_paraphrase_prompts.split_segments_by_utterances drops empty lines.
    keep = [i for i, t in enumerate(partition.test_texts) if t.strip()]
    if not keep:
        raise ValueError(f"No prompt text for {partition.speaker_key}")
    return replace(
        partition,
        test_ids=tuple(partition.test_ids[i] for i in keep),
        test_texts=tuple(partition.test_texts[i] for i in keep),
    )


def response_path(cache, key, model, speaker, prompts):
    # Preserve the previous raw-response key. Cleaning happens after cache lookup.
    fingerprint = stable_fingerprint(
        {
            "model_id": model,
            "runner": RUNNERS[key][0],
            "recipe": "aggazzotti-gemma-conservative-segment16-context8-v1",
            "context_prev_test_utterances": 8,
            "segment_size_utterances": 16,
            "separator": "##",
            "postprocessing": "split-separator-strip-empty-v1",
            "temperature": 0.0,
            "top_p": 1.0,
            "max_new_tokens": 512,
            "prompts": prompts,
        }
    )
    if model == GEMMA3 and GEMMA3_REVISION != _LEGACY_GEMMA3_REVISION:
        fingerprint = stable_fingerprint({"request": fingerprint, "revision": GEMMA3_REVISION})
    return speaker_response_cache_path(Path(cache) / "responses", key, speaker, fingerprint)


MODELS = {"gemma3_4b": GEMMA3, "gemma4_31b": GEMMA4}


def prepare(partitions, model):
    inputs = [prompt_partition(p) for p in partitions]
    prompts, sources = build_test_only_prompts(inputs, model_name=model)
    return inputs, prompts, sources


def check_sources(partitions):
    """The two backends must receive identical message bodies in identical order."""
    batches = []
    for model in MODELS.values():
        _, rows, sources = prepare(partitions, model)
        batches.append(
            [
                (r["custom_id"], r["body"]["messages"], sources[r["custom_id"]].source_segment_ids)
                for r in rows
            ]
        )
    if batches[0] != batches[1]:
        raise ValueError("Gemma prompt or source mismatch")
    return dict(blocks=len(batches[0]), prompt_sha256=stable_fingerprint({"blocks": batches[0]}))


def run_worker(work):
    """Run in a child process so local Gemma is released before SLUAR starts."""
    job = json.loads((work / "job.json").read_text())
    key = job["key"]
    model = MODELS[key]
    runner = RUNNERS[key][1]
    prompts = load_jsonl(work / "requests.jsonl")
    kwargs = {}
    if key == "gemma4_31b":
        url = job["url"].rstrip("/")
        response = requests.get(url + "/v1/models", timeout=10)
        response.raise_for_status()
        if model not in [r["id"] for r in response.json()["data"]]:
            raise ValueError(f"llama.cpp must serve {model}")
        kwargs["base_url"] = url
    else:
        kwargs["revision"] = GEMMA3_REVISION

    # Old workers already persisted the failed row. Inspect it here so even
    # an existing notebook kernel can resume via the fresh worker process.
    regular, retry = [], []
    for prompt in prompts:
        cid = prompt["custom_id"]
        path = Path(job["files"][cid])
        previous = read_or_empty(path) if path.is_file() else []
        row = previous[0] if len(previous) == 1 else {}
        body = (row.get("response") or {}).get("body") or {}
        choices = body.get("choices") or [{}]
        truncated = (
            model == GEMMA3
            and row.get("custom_id") == cid
            and body.get("model", model) == model
            and choices[0].get("finish_reason") == "length"
        )
        if truncated and row.get("max_new_tokens") == 1024:
            raise RuntimeError(
                f"{cid} still truncated at 1024 tokens. Inspect {path} before retrying."
            )
        (retry if truncated else regular).append(prompt)

    completed = 0
    by_id = {p["custom_id"]: p for p in prompts}

    def save(row):
        nonlocal completed
        completed += 1
        cid = row["custom_id"]
        row["max_new_tokens"] = limit
        write_jsonl(job["files"][cid], [row])
        reason = (
            row.get("response", {})
            .get("body", {})
            .get("choices", [{}])[0]
            .get("finish_reason", "failed")
        )
        if model == GEMMA3 and reason == "length" and limit == 512:
            retry.append(by_id[cid])
        print(f"{key} {completed}/{len(batch)} {cid} {reason} (limit {limit})", flush=True)

    for limit, batch in ((512, regular), (1024, retry)):
        if batch:
            completed = 0
            print(f"{key}: {len(batch)} blocks at max_new_tokens={limit}", flush=True)
            runner.run_model(model, batch, limit, 0.0, 1.0, on_response=save, **kwargs)


def launch(cache, key, url, missing, files):
    Path(cache).mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        work = Path(tmp).resolve()
        write_jsonl(work / "requests.jsonl", missing)
        (work / "job.json").write_text(json.dumps(dict(key=key, url=url, files=files)))
        with subprocess.Popen(
            [sys.executable, "-u", "-m", "src.privacy.generation", str(work)],
            cwd=PROJECT_ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        ) as proc:
            try:
                for line in proc.stdout:
                    tqdm.write(line.rstrip())
                if proc.wait():
                    raise RuntimeError("Generation stopped. Completed blocks are checkpointed.")
            except BaseException:
                proc.terminate()
                raise


def valid_rows(path, expected, model):
    if not path.is_file():
        return {}
    valid = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
            cid = row["custom_id"]
            if cid not in expected:
                raise ValueError("Unexpected response ID")
            validate_cached_responses([row], [cid])
            body = row["response"]["body"]
            if body.get("model", model) != model:
                raise ValueError("Response model mismatch")
            if model == GEMMA3 and body.get("revision", GEMMA3_REVISION) != GEMMA3_REVISION:
                raise ValueError("Gemma revision mismatch")
            if body["choices"][0].get("finish_reason", "stop") != "stop":
                raise ValueError("Incomplete generation")
            valid[cid] = row
        except (ValueError, KeyError, IndexError, TypeError, AttributeError, RuntimeError) as exc:
            warnings.warn(f"{path.name}: {exc}", stacklevel=2)
    return valid


def anonymize(partitions, cache, key, model, *, generate=False, base_url="http://127.0.0.1:8000"):
    if MODELS.get(key) != model:
        raise ValueError(f"Unexpected model for {key}")
    inputs, prompts, sources = prepare(partitions, model)
    grouped = {p.speaker_key: [] for p in inputs}
    for r in prompts:
        grouped[sources[r["custom_id"]].speaker_key].append(r)
    good, files, paths = {}, {}, {}
    for speaker, rows in grouped.items():
        path = response_path(cache, key, model, speaker, rows)
        paths[speaker] = path
        good.update(valid_rows(path, {r["custom_id"] for r in rows}, model))
        for row in rows:
            cid = row["custom_id"]
            part = path.with_suffix(".blocks") / f"{sources[cid].block_index}.jsonl"
            files[cid] = str(part.resolve())
            if cid not in good:
                good.update(valid_rows(part, {cid}, model))
    missing = [r for r in prompts if r["custom_id"] not in good]
    print(f"{key}: {len(good)}/{len(prompts)} valid blocks, {len(missing)} pending", flush=True)
    if missing and not generate:
        raise FileNotFoundError(f"{key}: {len(missing)} missing or invalid blocks")
    if missing:
        launch(cache, key, base_url, missing, files)
        for row in missing:
            cid = row["custom_id"]
            good.update(valid_rows(Path(files[cid]), {cid}, model))
    pending = set(sources) - set(good)
    if pending:
        raise RuntimeError(f"{key}: retry {len(pending)} blocks: {sorted(pending)}")
    for speaker, rows in grouped.items():
        ordered = [good[r["custom_id"]] for r in rows]
        if not paths[speaker].exists() or read_or_empty(paths[speaker]) != ordered:
            write_jsonl(paths[speaker], ordered)
    texts = validate_cached_responses(list(good.values()), list(sources))
    return reconstruct_test_only_outputs(texts, sources, inputs)[0]


def read_or_empty(path):
    try:
        return load_jsonl(path)
    except ValueError:
        return []


if __name__ == "__main__":
    run_worker(Path(sys.argv[1]))
