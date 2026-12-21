"""Pinned SLUAR weights and a reconstruction of the unpublished forward pass."""

from __future__ import annotations

import hashlib
import json
import re
import sys
from tempfile import NamedTemporaryFile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch import nn

from src.privacy.reference import script


SLUAR_MODEL_ID = "c-aggazzotti/sluar_75000"
SLUAR_MODEL_REVISION = "ffb2bd9e8036bf849c35847cbc1c8d3f6c983466"
TOKENIZER_ID = SLUAR_MODEL_ID
TOKENIZER_REVISION = SLUAR_MODEL_REVISION
BACKBONE_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


# Cache format v1 used the pre-cleanup sluar.py SHA-256 as its version.
# Keep this identity for equivalent tensor handling. Bump on semantic changes
# to the forward pass, pooling, tokenization or vector normalization.
EMBEDDING_VERSION = "838533ee7799f6196f1bf68af98e95679c586f42080ad191539fdcd79c49d5b8"


class ReconstructedSLUAR(nn.Module):
    """Reconstruct the SLUAR architecture used by the existing Notebook 13."""

    def __init__(
        self,
        transformer: nn.Module,
        embedding_dim: int = 512,
        epsilon: float = 1e-9,
    ) -> None:
        super().__init__()
        if embedding_dim < 1:
            raise ValueError("embedding_dim must be positive.")
        if epsilon <= 0:
            raise ValueError("epsilon must be positive.")

        self.transformer = transformer
        self.hidden_size = int(transformer.config.hidden_size)
        self.epsilon = float(epsilon)
        self.linear = nn.Linear(self.hidden_size, embedding_dim)

    def mean_pooling(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        mask = attention_mask.unsqueeze(-1).to(hidden_states.dtype)
        return (hidden_states * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=self.epsilon)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        if input_ids.ndim != 3:
            raise ValueError("input_ids must have shape (batch, utterances, tokens).")
        if attention_mask.shape != input_ids.shape:
            raise ValueError("attention_mask must have the same shape as input_ids.")
        batch_size, utterance_count, token_count = input_ids.shape
        if batch_size < 1 or utterance_count < 1 or token_count < 1:
            raise ValueError("SLUAR input dimensions must be non-empty.")

        flat_input_ids = input_ids.reshape(batch_size * utterance_count, token_count)
        flat_attention_mask = attention_mask.reshape(
            batch_size * utterance_count,
            token_count,
        )
        outputs = self.transformer(
            input_ids=flat_input_ids,
            attention_mask=flat_attention_mask,
            return_dict=True,
        )
        utterance_representations = self.mean_pooling(
            outputs.last_hidden_state,
            flat_attention_mask,
        ).reshape(batch_size, utterance_count, self.hidden_size)

        return self.aggregate(utterance_representations)

    def aggregate(self, utterance_representations: torch.Tensor) -> torch.Tensor:
        """Apply the original episode head to a (batch, utterances, hidden) tensor."""
        attention_scores = (
            torch.matmul(
                utterance_representations,
                utterance_representations.transpose(-2, -1),
            )
            / self.hidden_size**0.5
        )
        attention = torch.softmax(attention_scores, dim=-1)
        episode_representations = (
            torch.matmul(
                attention,
                utterance_representations,
            )
            .max(dim=1)
            .values
        )
        return self.linear(episode_representations)


@dataclass(frozen=True)
class SLUARBundle:
    """Loaded model, tokenizer and pinned checkpoint identity."""

    model: ReconstructedSLUAR
    tokenizer: Any
    device: torch.device
    model_id: str
    revision: str
    embedding_dim: int


def load_sluar_model(
    *,
    weights_file: Path | None = None,
    device: str | torch.device | None = None,
    local_files_only: bool = False,
) -> SLUARBundle:
    """Use the configured weights. An offline weights file must match the Hub digest."""
    model_id, revision = SLUAR_MODEL_ID, SLUAR_MODEL_REVISION
    try:
        from huggingface_hub import snapshot_download
        from safetensors.torch import load_file
        from transformers import AutoConfig, AutoModel, AutoTokenizer
    except ImportError as exc:
        raise ImportError(
            "SLUAR loading requires huggingface_hub, safetensors and transformers."
        ) from exc

    target_device = torch.device(
        device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    if target_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    if target_device.type not in {"cpu", "cuda"}:
        raise ValueError("SLUAR supports CPU and CUDA devices only.")

    checkpoint_dir = Path(
        snapshot_download(
            repo_id=model_id,
            revision=revision,
            allow_patterns=["config.json"]
            if weights_file
            else ["config.json", "model.safetensors"],
            local_files_only=local_files_only,
        )
    )
    config_path = checkpoint_dir / "config.json"
    weights_path = Path(weights_file) if weights_file else checkpoint_dir / "model.safetensors"
    if weights_path.is_file() and hashlib.sha256(weights_path.read_bytes()).hexdigest() != (
        "f812d1234aa617658e02fd172f1d8b249e9dbceeffb232248f3af0356c296206"
    ):
        raise ValueError("Unexpected SLUAR weights digest")
    if not config_path.is_file() or not weights_path.is_file():
        raise FileNotFoundError(
            f"SLUAR checkpoint is missing config.json or model.safetensors: {checkpoint_dir}"
        )

    with config_path.open("r", encoding="utf-8") as config_file:
        config = json.load(config_file)
    required = {"model_name_or_path", "embedding_dim", "epsilon"}
    missing = required - set(config)
    if missing:
        raise ValueError(f"SLUAR checkpoint config is missing {sorted(missing)}.")

    transformer_config = AutoConfig.from_pretrained(
        config["model_name_or_path"],
        revision=BACKBONE_REVISION,
        local_files_only=local_files_only,
    )
    transformer = AutoModel.from_config(transformer_config)
    model = ReconstructedSLUAR(
        transformer=transformer,
        embedding_dim=int(config["embedding_dim"]),
        epsilon=float(config["epsilon"]),
    )
    state_dict = load_file(str(weights_path), device="cpu")
    model.load_state_dict(state_dict, strict=True)
    model.to(target_device)
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(
        TOKENIZER_ID,
        revision=TOKENIZER_REVISION,
        use_fast=False,
        local_files_only=local_files_only,
    )
    return SLUARBundle(
        model=model,
        tokenizer=tokenizer,
        device=target_device,
        model_id=model_id,
        revision=revision,
        embedding_dim=int(config["embedding_dim"]),
    )


def embed_utterance_sets(
    bundle: SLUARBundle,
    episodes: Sequence[Sequence[str]],
    *,
    max_length: int = 512,
    episode_batch_size: int = 4,
) -> np.ndarray:
    """Embed same-length utterance sets, returning L2-normalized vectors."""
    if not episodes:
        raise ValueError("episodes cannot be empty.")
    if max_length < 1:
        raise ValueError("max_length must be positive.")
    if episode_batch_size < 1:
        raise ValueError("episode_batch_size must be positive.")

    utterance_count = len(episodes[0])
    if utterance_count < 1:
        raise ValueError("Each episode must contain at least one utterance.")
    if any(len(episode) != utterance_count for episode in episodes):
        raise ValueError("All episodes in a batch must contain the same utterance count.")
    if any(not isinstance(text, str) for episode in episodes for text in episode):
        raise ValueError("Every utterance must be a string.")

    bundle.model.eval()
    result_batches: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(episodes), episode_batch_size):
            batch = episodes[start : start + episode_batch_size]
            # The original helper is single-episode, hardcodes .to("cuda")
            # and has annotations that cannot be imported on Python 3.9.
            if len(batch) == 1 and str(bundle.device) == "cuda" and sys.version_info >= (3, 10):
                result_batches.append(
                    script("embed_trials_sluar").embed_utterances(
                        list(batch[0]), bundle.model, bundle.tokenizer, max_length
                    )
                )
                continue
            flat_texts = [text for episode in batch for text in episode]
            tokenized = bundle.tokenizer(
                flat_texts,
                max_length=max_length,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )
            input_ids = tokenized["input_ids"].to(bundle.device)
            attention_mask = tokenized["attention_mask"].to(bundle.device)
            input_ids = input_ids.reshape(
                len(batch),
                utterance_count,
                max_length,
            )
            attention_mask = attention_mask.reshape(
                len(batch),
                utterance_count,
                max_length,
            )
            embeddings = bundle.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )
            embeddings = torch.nn.functional.normalize(
                embeddings.float(),
                p=2,
                dim=-1,
            )
            result_batches.append(embeddings.cpu().numpy())

    result = np.concatenate(result_batches, axis=0).astype(np.float32, copy=False)
    norms = np.linalg.norm(result, axis=1)
    if not np.isfinite(result).all() or not np.allclose(
        norms,
        1.0,
        rtol=1e-4,
        atol=1e-4,
    ):
        raise ValueError("SLUAR produced non-finite or non-normalized embeddings.")
    return result


def cached_embed_utterance_sets(
    bundle: SLUARBundle,
    episodes: Sequence[Sequence[str]],
    cache_dir: str | Path,
    *,
    cache_prefix: str,
    max_length: int = 512,
    episode_batch_size: int = 4,
) -> tuple[np.ndarray, Path]:
    """Load or compute embeddings from a content-addressed compressed cache."""
    cached, cache_path, fingerprint = _lookup(bundle, episodes, cache_dir, cache_prefix, max_length)
    if cached is not None:
        return cached, cache_path
    embeddings = embed_utterance_sets(
        bundle,
        episodes,
        max_length=max_length,
        episode_batch_size=episode_batch_size,
    )
    _store(cache_path, fingerprint, embeddings)
    return embeddings, cache_path


def _lookup(bundle, episodes, cache_dir, cache_prefix, max_length):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", cache_prefix):
        raise ValueError("cache_prefix may contain only letters, digits, '_' and '-'.")

    payload = {
        "model_id": bundle.model_id,
        "revision": bundle.revision,
        "max_length": max_length,
        "tokenizer": [TOKENIZER_ID, TOKENIZER_REVISION],
        "backbone_revision": BACKBONE_REVISION,
        "implementation": EMBEDDING_VERSION,
        "episodes": episodes,
    }
    fingerprint = hashlib.sha256(
        json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    cache_path = Path(cache_dir) / f"{cache_prefix}-{fingerprint[:20]}.npz"
    if cache_path.is_file():
        with np.load(cache_path, allow_pickle=False) as archive:
            if str(archive["fingerprint"].item()) != fingerprint:
                raise ValueError(f"Embedding cache fingerprint mismatch: {cache_path}")
            embeddings = np.asarray(archive["embeddings"], dtype=np.float32)
        if embeddings.shape != (len(episodes), bundle.embedding_dim):
            raise ValueError(f"Embedding cache has an invalid shape: {cache_path}")
        norms = np.linalg.norm(embeddings, axis=1)
        if not np.isfinite(embeddings).all() or not np.allclose(
            norms,
            1.0,
            rtol=1e-4,
            atol=1e-4,
        ):
            raise ValueError(f"Embedding cache contains invalid vectors: {cache_path}")
        return embeddings, cache_path, fingerprint

    return None, cache_path, fingerprint


def _store(cache_path, fingerprint, embeddings):
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=cache_path.parent, delete=False) as tmp:
        np.savez_compressed(tmp, fingerprint=np.asarray(fingerprint), embeddings=embeddings)
    Path(tmp.name).replace(cache_path)


def cached_episode_batch(bundle, episodes, cache_dir):
    """Batch distinct, equal-length misses while preserving single-episode cache keys."""
    entries = [_lookup(bundle, [episode], cache_dir, "episode", 512) for episode in episodes]
    missing = [i for i, (v, _, _) in enumerate(entries) if v is None]
    if missing:
        vectors = embed_utterance_sets(
            bundle, [episodes[i] for i in missing], episode_batch_size=len(missing)
        )
        for i, vector in zip(missing, vectors, strict=True):
            _, path, digest = entries[i]
            _store(path, digest, vector[None])
            entries[i] = vector[None], path, digest
    return [v[0] for v, _, _ in entries], len(missing)
