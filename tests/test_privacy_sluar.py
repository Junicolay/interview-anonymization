from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from src.privacy.sluar import (
    SLUARBundle,
    ReconstructedSLUAR,
    cached_embed_utterance_sets,
    embed_utterance_sets,
)


class TinyTokenizer:
    def __call__(
        self,
        texts,
        *,
        max_length,
        padding,
        truncation,
        return_tensors,
    ):
        assert padding == "max_length"
        assert truncation is True
        assert return_tensors == "pt"
        input_ids = torch.zeros((len(texts), max_length), dtype=torch.long)
        attention_mask = torch.zeros_like(input_ids)
        for row, text in enumerate(texts):
            tokens = [int(token) for token in text.split()][:max_length]
            input_ids[row, : len(tokens)] = torch.tensor(tokens)
            attention_mask[row, : len(tokens)] = 1
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "token_type_ids": torch.zeros_like(input_ids),
        }


class TinyBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=2)
        self.embedding = nn.Embedding(10, 2)
        with torch.no_grad():
            self.embedding.weight.copy_(
                torch.tensor(
                    [
                        [0.0, 0.0],
                        [1.0, 0.0],
                        [0.0, 1.0],
                        [1.0, 1.0],
                        [-1.0, 0.0],
                        [0.0, -1.0],
                        [-1.0, -1.0],
                        [0.5, 0.5],
                        [0.5, -0.5],
                        [-0.5, 0.5],
                    ]
                )
            )

    def forward(self, input_ids, attention_mask, return_dict):
        assert return_dict is True
        return SimpleNamespace(last_hidden_state=self.embedding(input_ids))


def make_bundle():
    torch.manual_seed(7)
    model = ReconstructedSLUAR(
        TinyBackbone(),
        embedding_dim=4,
        epsilon=1e-9,
    )
    with torch.no_grad():
        model.linear.weight.fill_(0.25)
        model.linear.bias.copy_(torch.tensor([0.1, -0.1, 0.2, -0.2]))
    model.eval()
    return SLUARBundle(
        model=model,
        tokenizer=TinyTokenizer(),
        device=torch.device("cpu"),
        model_id="test-model",
        revision="test-revision",
        embedding_dim=4,
    )


def test_mean_pooling_uses_attention_mask():
    model = make_bundle().model
    hidden = torch.tensor([[[1.0, 2.0], [9.0, 9.0]]])
    mask = torch.tensor([[1, 0]])

    pooled = model.mean_pooling(hidden, mask)

    assert torch.equal(pooled, torch.tensor([[1.0, 2.0]]))


def test_embedding_sets_are_batched_normalized_and_deterministic():
    bundle = make_bundle()
    episodes = [
        ["1 2", "3"],
        ["4", "5 6"],
        ["7 8 9", "2"],
    ]

    first = embed_utterance_sets(
        bundle,
        episodes,
        max_length=4,
        episode_batch_size=2,
    )
    second = embed_utterance_sets(
        bundle,
        episodes,
        max_length=4,
        episode_batch_size=2,
    )

    assert first.shape == (3, 4)
    assert np.isfinite(first).all()
    assert np.allclose(np.linalg.norm(first, axis=1), 1.0)
    assert np.array_equal(first, second)


def test_embedding_sets_reject_different_episode_lengths():
    with pytest.raises(ValueError, match="same utterance count"):
        embed_utterance_sets(
            make_bundle(),
            [["1"], ["2", "3"]],
            max_length=4,
        )


def test_cached_embeddings_are_content_addressed(tmp_path):
    bundle = make_bundle()
    episodes = [["1 2", "3"], ["4 5", "6"]]
    first, first_path = cached_embed_utterance_sets(
        bundle,
        episodes,
        tmp_path,
        cache_prefix="pilot_n2_r0",
        max_length=4,
        episode_batch_size=1,
    )
    second, second_path = cached_embed_utterance_sets(
        bundle,
        episodes,
        tmp_path,
        cache_prefix="pilot_n2_r0",
        max_length=4,
        episode_batch_size=1,
    )

    assert first_path == second_path
    assert np.array_equal(first, second)
    assert first_path.is_file()


def test_single_episode_matches_upstream_with_cpu_tensors():
    """Exercise the real CUDA-only helper with a device-neutral tokenizer stub."""
    import sys
    from dataclasses import replace

    if sys.version_info < (3, 10):
        pytest.skip("Unmodified upstream embedder uses Python 3.10 union annotations")

    class Tokens(dict):
        def to(self, device):
            assert device == "cuda"
            return self

    bundle = make_bundle()
    episode = [["1 2", "3 4 5"]]
    cpu = embed_utterance_sets(bundle, episode, max_length=6)
    upstream = replace(
        bundle,
        device=torch.device("cuda"),
        tokenizer=lambda *args, **kwargs: Tokens(bundle.tokenizer(*args, **kwargs)),
    )
    np.testing.assert_array_equal(embed_utterance_sets(upstream, episode, max_length=6), cpu)


def test_pre_cleanup_embedding_is_read_without_inference(tmp_path, monkeypatch):
    from src.privacy import sluar

    # Computed with the full sluar.py hash from commit 3f3e23c.
    key = "b7f3c3eb2f7cf10078810af15376e93fe551396d11cf340e35433dfe2c1bd03a"
    path = tmp_path / f"episode-{key[:20]}.npz"
    vector = np.array([[1, 0, 0, 0]], dtype=np.float32)
    np.savez_compressed(path, embeddings=vector, fingerprint=key)

    def miss(*args, **kwargs):
        raise LookupError("cache miss")

    monkeypatch.setattr(sluar, "embed_utterance_sets", miss)
    options = dict(cache_dir=tmp_path, cache_prefix="episode", max_length=4)
    found, source = cached_embed_utterance_sets(make_bundle(), [["1 2", "3"]], **options)
    assert source == path
    np.testing.assert_array_equal(found, vector)
    with pytest.raises(LookupError):
        cached_embed_utterance_sets(make_bundle(), [["3", "1 2"]], **options)


def test_reuse_before_attention_across_prefixes_and_runs(tmp_path):
    from dataclasses import replace

    from src.privacy.sluar_prefixes import embed

    bundle = make_bundle()
    episode = ("1 2", "3", "1 2", "4")
    prefixes = {n: episode[:n] for n in (2, 3, 4, 5)}
    references = {t: embed_utterance_sets(bundle, [t])[0] for t in prefixes.values()}
    calls = []
    bundle.model.transformer.register_forward_pre_hook(
        lambda module, args, kwargs: calls.append(len(kwargs["input_ids"])), with_kwargs=True
    )
    vectors, stats = embed(bundle, prefixes, tmp_path, 2)
    assert calls == [2, 1]
    assert stats["computed_utterances"] == 3 and stats["unique_prefixes"] == 3
    for t, expected in references.items():
        np.testing.assert_allclose(vectors[t], expected, atol=1e-6, rtol=0)
    warm, stats = embed(bundle, {"other": episode}, tmp_path, 1)
    assert calls == [2, 1] and stats["utterance_cache_hits"] == 3
    np.testing.assert_array_equal(warm[episode], vectors[episode])
    embed(replace(bundle, revision="new"), prefixes, tmp_path, 3)
    assert calls == [2, 1, 3]


def test_cache_rejects_valid_vector_from_another_text(tmp_path):
    import sqlite3
    from contextlib import closing

    from src.privacy.sluar_prefixes import embed

    bundle = make_bundle()
    prefixes = {1: ("1", "2")}
    embed(bundle, prefixes, tmp_path)
    with closing(sqlite3.connect(next(tmp_path.glob("*.sqlite")))) as db, db:
        db.execute("UPDATE vectors SET data=(SELECT data FROM vectors LIMIT 1)")
    with pytest.raises(ValueError, match="checksum"):
        embed(bundle, prefixes, tmp_path)


def test_read_only_cache_verification(tmp_path):
    from src.privacy.sluar_prefixes import embed

    bundle = make_bundle()
    prefixes = {1: ("1", "2")}
    original, _ = embed(bundle, prefixes, tmp_path)
    path = next(tmp_path.glob("*.sqlite"))
    before = path.read_bytes()
    warm, stats = embed(bundle, prefixes, tmp_path, read_only=True)
    np.testing.assert_array_equal(original[prefixes[1]], warm[prefixes[1]])
    assert stats["computed_utterances"] == 0
    with pytest.raises(ValueError, match="Incomplete"):
        embed(bundle, {2: ("3",)}, tmp_path, read_only=True)
    assert path.read_bytes() == before


def test_hub_snapshot_rejects_incorrect_weights(tmp_path, monkeypatch):
    import huggingface_hub
    from src.privacy.sluar import load_sluar_model

    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda **kwargs: str(tmp_path))
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "model.safetensors").write_bytes(b"wrong checkpoint")
    with pytest.raises(ValueError, match="weights digest"):
        load_sluar_model(device="cpu", local_files_only=True)


def test_dynamic_padding_matches_fixed_with_separate_cache(tmp_path):
    from dataclasses import replace
    from src.privacy.sluar_prefixes import embed

    class DynamicTokenizer(TinyTokenizer):
        padding_side = "right"

        def __call__(self, texts, **kwargs):
            assert kwargs["padding"] is True
            kwargs.update(max_length=max(len(t.split()) for t in texts), padding="max_length")
            return super().__call__(texts, **kwargs)

    bundle = make_bundle()
    prefixes = {1: ("1", "2 3", "1")}
    fixed, _ = embed(bundle, prefixes, tmp_path)
    dynamic = replace(bundle, tokenizer=DynamicTokenizer())
    actual, stats = embed(dynamic, prefixes, tmp_path, dynamic_padding=True)
    assert stats["computed_utterances"] == 2
    np.testing.assert_allclose(actual[prefixes[1]], fixed[prefixes[1]], atol=1e-6)
    dynamic.tokenizer.padding_side = "left"
    with pytest.raises(ValueError, match="right padding"):
        embed(dynamic, prefixes, tmp_path, dynamic_padding=True)
