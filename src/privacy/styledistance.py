"""Native StyleDistance for normalized dialogue-act prefixes on CPU."""

import hashlib
from pathlib import Path

import numpy as np

from src.paths import DATA_DIR

MODEL_ID = "StyleDistance/styledistance"
REVISION = "b7df5f0b0480773c097ba3121d83ca32b71015ca"
WEIGHTS = "6cd0908217a8110f068a1502f7e7157303bffbf965427f4a0b88a48b1b6544b1"
LIMIT = 512
AGGREGATION = "greedy whole acts, space joined, nonoverlap, content-token weighted raw mean, L2"


def load_model():
    from huggingface_hub import snapshot_download
    from sentence_transformers import SentenceTransformer

    path = DATA_DIR / "cache" / "styledistance" / REVISION
    if not path.is_dir():
        path = Path(
            snapshot_download(
                MODEL_ID,
                revision=REVISION,
                allow_patterns=["*.json", "merges.txt", "model.safetensors"],
            )
        )
    with (path / "model.safetensors").open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != WEIGHTS:
            raise ValueError("StyleDistance checkpoint mismatch")
    model = SentenceTransformer(
        str(path), device="cpu", local_files_only=True, trust_remote_code=False
    )
    if model.max_seq_length != LIMIT or model.get_sentence_embedding_dimension() != 768:
        raise ValueError("Unexpected StyleDistance model configuration")
    return model.eval()


def plan(tokenizer, prefixes, limit=LIMIT):
    """RoBERTa uses different tokens after spaces. Verify each final input untruncated."""
    capacity = limit - tokenizer.num_special_tokens_to_add(pair=False)
    acts = list(dict.fromkeys(t for p in prefixes.values() for t in p))
    if not acts or any(not t or t != t.strip() for t in acts):
        raise ValueError("Expected nonempty normalized dialogue acts")

    def sizes(texts):
        return [
            len(ids)
            for ids in tokenizer(texts, add_special_tokens=False, truncation=False)["input_ids"]
        ]

    first = dict(zip(acts, sizes(acts), strict=True))
    following = dict(zip(acts, sizes([" " + t for t in acts]), strict=True))
    plans = {}
    weights = {}
    for episode in dict.fromkeys(prefixes.values()):
        chunks = []
        start = count = 0
        for i, text in enumerate(episode):
            if first[text] > capacity:
                raise ValueError("Single dialogue act exceeds StyleDistance context")
            if count and count + following[text] > capacity:
                chunk = " ".join(episode[start:i])
                chunks.append(chunk)
                weights[chunk] = count
                start, count = i, 0
            count += following[text] if count else first[text]
        if not count:
            raise ValueError("Empty prefix")
        chunk = " ".join(episode[start:])
        chunks.append(chunk)
        weights[chunk] = count
        plans[episode] = chunks
    if sizes(list(weights)) != list(weights.values()):
        raise ValueError("Tokenizer boundary mismatch, refusing implicit truncation")
    return plans, weights


def embed(model, prefixes, batch_size=8):
    plans, weights = plan(model.tokenizer, prefixes, model.max_seq_length)
    texts = sorted(weights, key=weights.get)
    raw = model.encode(
        texts,
        batch_size=batch_size,
        device="cpu",
        normalize_embeddings=False,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    if not np.isfinite(raw).all():
        raise ValueError("Invalid StyleDistance embedding")
    by_text = dict(zip(texts, raw, strict=True))
    vectors = {}
    for episode, chunks in plans.items():
        value = np.average(
            [by_text[c] for c in chunks], axis=0, weights=[weights[c] for c in chunks]
        )
        norm = np.linalg.norm(value)
        if not np.isfinite(norm) or norm == 0:
            raise ValueError("Invalid StyleDistance norm")
        vectors[episode] = (value / norm).astype(np.float32)
    return (
        vectors,
        {k: len(plans[v]) for k, v in prefixes.items()},
        dict(
            unique_inputs=len(texts),
            unique_prefixes=len(plans),
            max_content_tokens=max(weights.values()),
            chunk_occurrences=sum(map(len, plans.values())),
        ),
    )
