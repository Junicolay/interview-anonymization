from src.privacy.anonymization import (
    build_test_only_prompts,
    reconstruct_test_only_outputs,
)
from src.privacy.speaker_verification import SpeakerPartition


def test_prompt_builder_never_uses_enrollment_text(tmp_path):
    partition = SpeakerPartition(
        speaker_key="spk_0001",
        speaker_id="Speaker A",
        recording_id="Talk_A",
        gender="f",
        enrollment_ids=("enroll-0", "enroll-1"),
        enrollment_texts=("ENROLLMENT_ONLY_SENTINEL", "private enrollment"),
        gap_ids=("gap-0",),
        test_ids=tuple(f"test-{index}" for index in range(18)),
        test_texts=(
            "TEST_ONLY_SENTINEL",
            *(f"test utterance {index}" for index in range(1, 18)),
        ),
    )

    prompts, prompt_sources = build_test_only_prompts(
        [partition],
        model_name="test-model",
    )

    prompts_by_id = {prompt["custom_id"]: prompt for prompt in prompts}
    prompt_texts = {
        custom_id: "\n".join(message["content"] for message in prompt["body"]["messages"])
        for custom_id, prompt in prompts_by_id.items()
    }
    assert all(
        "ENROLLMENT_ONLY_SENTINEL" not in text and "private enrollment" not in text
        for text in prompt_texts.values()
    )
    assert len(prompts) == 2
    first_block = prompt_sources["spk_0001-speaker-0"]
    second_block = prompt_sources["spk_0001-speaker-1"]
    assert first_block.source_segment_ids == tuple(f"test-{i}" for i in range(16))
    assert second_block.source_segment_ids == ("test-16", "test-17")
    assert "TEST_ONLY_SENTINEL" in prompt_texts["spk_0001-speaker-0"]
    assert "test utterance 15" in prompt_texts["spk_0001-speaker-1"]
    assert "test utterance 7" not in prompt_texts["spk_0001-speaker-1"]


def test_reconstruction_keeps_block_provenance_without_utterance_alignment():
    partition = SpeakerPartition(
        speaker_key="spk_0001",
        speaker_id="Speaker A",
        recording_id="Talk_A",
        gender=None,
        enrollment_ids=("enroll-0",),
        enrollment_texts=("enrollment",),
        gap_ids=(),
        test_ids=tuple(f"test-{index}" for index in range(18)),
        test_texts=tuple(f"source text {index}" for index in range(18)),
    )
    prompts, prompt_sources = build_test_only_prompts(
        [partition],
        model_name="test-model",
    )
    response_texts = {
        prompts[0]["custom_id"]: "first paraphrase ## second paraphrase",
        prompts[1]["custom_id"]: "last block paraphrase",
    }

    reconstructed, provenance = reconstruct_test_only_outputs(
        response_texts,
        prompt_sources,
        [partition],
    )

    assert reconstructed["spk_0001"] == (
        "first paraphrase",
        "second paraphrase",
        "last block paraphrase",
    )
    assert [row["output_utterance_index"] for row in provenance] == [0, 1, 2]
    assert [row["block_index"] for row in provenance] == [0, 0, 1]
    assert provenance[0]["source_test_end_index"] == 16
    assert provenance[2]["source_test_start_index"] == 16


def test_raw_cache_is_recleaned_and_prompt_change_invalidates(tmp_path, monkeypatch):
    import pytest
    from dataclasses import replace
    from src.privacy import generation
    from src.privacy.anonymization import write_jsonl

    p = SpeakerPartition(
        "spk_0001", "a", "talk", None, ("1",), ("first",), (), ("2", "3"), ("", "hello")
    )
    prompts, _ = build_test_only_prompts(
        [generation.prompt_partition(p)],
        model_name=generation.GEMMA3,
    )
    path = generation.response_path(
        tmp_path, "gemma3_4b", generation.GEMMA3, p.speaker_key, prompts
    )
    choice = {"message": {"content": "Paraphrased utterance: HELLO! ## It’s Fine."}}
    row = {
        "custom_id": prompts[0]["custom_id"],
        "response": {"status_code": 200, "body": {"choices": [choice]}},
    }
    write_jsonl(path, [row])
    monkeypatch.setattr(
        generation.subprocess, "run", lambda *a, **kw: pytest.fail("unexpected generation")
    )

    def run(speaker):
        return generation.anonymize([speaker], tmp_path, "gemma3_4b", generation.GEMMA3)

    assert run(p)[p.speaker_key] == ("hello", "it's fine")
    with pytest.raises(FileNotFoundError):
        run(replace(p, test_texts=("", "changed")))
    choice["finish_reason"] = "length"
    write_jsonl(path, [row])
    with pytest.warns(UserWarning, match="Truncated"), pytest.raises(FileNotFoundError):
        run(p)


def test_resume_only_failed_blocks(tmp_path, monkeypatch):
    import pytest
    from src.privacy import generation as g

    p = SpeakerPartition(
        "spk_0001",
        "a",
        "talk",
        None,
        ("e",),
        ("first",),
        ("g",),
        tuple(map(str, range(34))),
        tuple(f"word {i}" for i in range(34)),
    )
    calls = []

    def launch(cache, key, url, missing, files):
        calls.append([r["custom_id"] for r in missing])
        for i, cid in enumerate(calls[-1]):
            reason = "length" if len(calls) == 1 and i == 1 else "stop"
            body = {
                "model": g.GEMMA3,
                "choices": [{"finish_reason": reason, "message": {"content": "Text"}}],
            }
            g.write_jsonl(
                files[cid], [{"custom_id": cid, "response": {"status_code": 200, "body": body}}]
            )

    monkeypatch.setattr(g, "launch", launch)

    def run():
        return g.anonymize([p], tmp_path, "gemma3_4b", g.GEMMA3, generate=True)

    with pytest.warns(UserWarning, match="Truncated"), pytest.raises(RuntimeError, match="retry 1"):
        run()
    with pytest.warns(UserWarning, match="Truncated"):
        assert run()[p.speaker_key] == ("text",) * 3
    run()
    assert len(calls) == 2 and calls[1] == [calls[0][1]]
    with pytest.raises(ValueError, match="Unexpected model"):
        g.anonymize([p], tmp_path, "gemma3_4b", g.GEMMA4)


def test_worker_rejects_other_server_model(tmp_path, monkeypatch):
    import json
    import pytest
    from types import SimpleNamespace
    from src.privacy import generation as g

    (tmp_path / "job.json").write_text(
        json.dumps(dict(key="gemma4_31b", url="http://localhost:8000"))
    )
    g.write_jsonl(tmp_path / "requests.jsonl", [{"custom_id": "abc"}])
    response = SimpleNamespace(
        raise_for_status=lambda: None, json=lambda: {"data": [{"id": "wrong"}]}
    )
    monkeypatch.setattr(g.requests, "get", lambda *a, **kw: response)
    with pytest.raises(ValueError, match="must serve"):
        g.run_worker(tmp_path)


def test_gemma3_worker_retries_only_truncations(tmp_path, monkeypatch):
    import json
    import pytest
    from src.privacy import generation as g

    files = {cid: str(tmp_path / f"{cid}.jsonl") for cid in ("cached", "fresh", "normal")}
    (tmp_path / "job.json").write_text(json.dumps(dict(key="gemma3_4b", files=files)))
    g.write_jsonl(tmp_path / "requests.jsonl", [{"custom_id": cid} for cid in files])

    def response(cid, reason):
        choice = {"finish_reason": reason, "message": {"content": "ok"}}
        return {"custom_id": cid, "response": {"status_code": 200, "body": {"choices": [choice]}}}

    g.write_jsonl(files["cached"], [response("cached", "length")])
    calls = []

    def fake(model, prompts, limit, temperature, top_p, on_response, revision):
        ids = [p["custom_id"] for p in prompts]
        calls.append((limit, ids))
        for cid in ids:
            on_response(response(cid, "length" if cid == "fresh" and limit == 512 else "stop"))

    monkeypatch.setattr(g.gemma, "run_model", fake)
    g.run_worker(tmp_path)
    assert calls == [(512, ["fresh", "normal"]), (1024, ["cached", "fresh"])]
    assert g.load_jsonl(files["cached"])[0]["max_new_tokens"] == 1024
    g.write_jsonl(files["cached"], [dict(response("cached", "length"), max_new_tokens=1024)])
    with pytest.raises(RuntimeError, match="still truncated"):
        g.run_worker(tmp_path)


def test_monoted_prompt_variant_is_isolated_from_upstream():
    from src.privacy.legacy_prompts import prompt_builder
    from src.privacy.reference import script

    original = script("generate_paraphrase_prompts")
    for name in ("GEMMA_USER_PROMPT", "GEMMA_CONSERVATIVE_USER_PROMPT"):
        template = getattr(original, name)
        assert "- Replace personally identifying information" in template
        assert getattr(prompt_builder, name) == template.replace(
            "- Replace personally", "- DO NOT replace personally"
        )


def test_content_and_trial_normalization_are_distinct():
    from src.content.anonymization_io import reconstruct_utterances
    from src.privacy.reference import conversion, normalize_trial

    assert reconstruct_utterances(["Hi! ## It’s Me.", "##"]) == ["Hi!", "It’s Me."]
    assert conversion.normalize_text("Utterances: It’s Me.") == "utterances it's me"
    assert normalize_trial("Utterances: It’s Me.") == "it's me"


def test_pinned_gemma_worker_distinguishes_eos_at_limit(monkeypatch):
    from unittest.mock import Mock

    import pytest
    import torch

    from src.privacy import gemma
    from src.privacy.reference import script

    pytest.importorskip("transformers")
    upstream = script("run_local_gemma_paraphrase")
    tokenizer = Mock()
    tokenizer.return_value.to.return_value = {"input_ids": torch.tensor([[1]])}
    tokenizer.decode.return_value = " text "
    model = Mock()
    model.generation_config.eos_token_id = [9, 10]
    model.generate.side_effect = [torch.tensor([[1, 2, 9]]), torch.tensor([[1, 2, 3]])]
    for factory, instance in (
        (upstream.AutoModelForCausalLM, model),
        (upstream.AutoTokenizer, tokenizer),
    ):

        def load(model_id, *, revision, instance=instance, **kwargs):
            assert (model_id, revision) == ("test", "pinned")
            return instance

        monkeypatch.setattr(factory, "from_pretrained", load)

    prompts = [dict(custom_id=str(i), body={"messages": []}) for i in range(2)]
    rows = []
    gemma.run_model("test", prompts, 2, 0.0, 1.0, revision="pinned", on_response=rows.append)
    bodies = [row["response"]["body"] for row in rows]
    assert [b["choices"][0]["finish_reason"] for b in bodies] == ["stop", "length"]
    assert all(b["revision"] == "pinned" for b in bodies)
    assert not model.generate.call_args.kwargs["do_sample"]


def test_cached_requests_cannot_change_pii_instruction_or_revision(tmp_path, monkeypatch):
    import json
    import pytest
    from src.privacy import generation as g
    from src.privacy.anonymization import ensure_prompt_file

    dataset = tmp_path / "source.json"
    dataset.write_text(json.dumps({"call": {"s": {"text": ["hello"]}}}))
    path = tmp_path / "sample_prompts.jsonl"
    ensure_prompt_file(dataset, path, g.GEMMA3, preserve_pii=True)
    original = path.read_bytes()
    with pytest.raises(ValueError, match="Different prompts"):
        ensure_prompt_file(dataset, path, g.GEMMA3, preserve_pii=False)
    assert path.read_bytes() == original
    args = (tmp_path, "gemma3_4b", g.GEMMA3, "speaker", g.load_jsonl(path))
    old_path = g.response_path(*args)
    monkeypatch.setattr(g, "GEMMA3_REVISION", "another-revision")
    assert g.response_path(*args) != old_path
    (tmp_path / "other_responses.jsonl").write_text("{}")
    with pytest.raises(ValueError, match="no matching prompt"):
        ensure_prompt_file(dataset, tmp_path / "other_prompts.jsonl", g.GEMMA3, preserve_pii=True)
