"""Reuse only the independent, pre-attention SLUAR utterance representations."""

import hashlib
import json
import sqlite3
from contextlib import closing
from time import perf_counter

import numpy as np
import torch
from tqdm.auto import tqdm

from src.privacy import sluar


def _encode(bundle, texts):
    tokens = bundle.tokenizer(
        texts, max_length=512, padding="max_length", truncation=True, return_tensors="pt"
    )
    mask = tokens["attention_mask"].to(bundle.device)
    output = bundle.model.transformer(
        input_ids=tokens["input_ids"].to(bundle.device), attention_mask=mask, return_dict=True
    )
    pooled = bundle.model.mean_pooling(output.last_hidden_state, mask)
    if pooled.dtype != torch.float32 or not torch.isfinite(pooled).all():
        raise ValueError("Expected finite float32 utterance representations")
    return pooled.cpu().numpy()


def _representations(bundle, texts, cache, batch_size):
    identity = [
        bundle.model_id,
        bundle.revision,
        sluar.BACKBONE_REVISION,
        sluar.TOKENIZER_ID,
        sluar.TOKENIZER_REVISION,
        sluar.EMBEDDING_VERSION,
        512,
        "masked-mean-f32-v1",
    ]
    namespace = hashlib.sha256(json.dumps(identity).encode()).hexdigest()
    keys = {t: hashlib.sha256(t.encode()).digest() for t in texts}
    cache.mkdir(parents=True, exist_ok=True)
    pooled = {}
    with closing(sqlite3.connect(cache / f"{namespace}.sqlite")) as db:
        db.execute("CREATE TABLE IF NOT EXISTS vectors (id BLOB PRIMARY KEY, data BLOB NOT NULL)")
        for text, key in keys.items():
            row = db.execute("SELECT data FROM vectors WHERE id=?", (key,)).fetchone()
            if row:
                vector = np.frombuffer(row[0], dtype="<f4")
                if vector.size != bundle.model.hidden_size or not np.isfinite(vector).all():
                    raise ValueError("Invalid cached utterance representation")
                pooled[text] = vector
        missing = [t for t in keys if t not in pooled]
        for i in tqdm(range(0, len(missing), batch_size), desc="Transformer batches"):
            batch = missing[i : i + batch_size]
            values = _encode(bundle, batch)
            # Commit each batch so interruption loses at most one batch of work.
            with db:
                db.executemany(
                    "INSERT OR IGNORE INTO vectors VALUES (?,?)",
                    [
                        (keys[t], v.astype("<f4", copy=False).tobytes())
                        for t, v in zip(batch, values, strict=True)
                    ],
                )
            pooled.update(zip(batch, values, strict=True))
    return pooled, len(missing)


@torch.inference_mode()
def embed(bundle, prefixes, cache, batch_size=16):
    """Preserve order and multiplicity when rebuilding each distinct prefix."""
    if batch_size < 1:
        raise ValueError("Expected a positive utterance batch size")
    start = perf_counter()
    bundle.model.eval()
    unique = dict.fromkeys(prefixes.values())
    texts = dict.fromkeys(t for episode in unique for t in episode)
    pooled, misses = _representations(bundle, texts, cache, batch_size)
    elapsed = perf_counter() - start
    vectors = {}
    for episode in tqdm(unique, desc="Episode attention"):
        matrix = torch.from_numpy(np.stack([pooled[t] for t in episode])).to(bundle.device)
        raw = bundle.model.aggregate(matrix.unsqueeze(0))
        vector = torch.nn.functional.normalize(raw.float(), p=2, dim=-1)[0].cpu().numpy()
        if not np.isclose(np.linalg.norm(vector), 1, atol=1e-4):
            raise ValueError("Invalid normalized SLUAR embedding")
        vectors[episode] = vector
    return vectors, dict(
        unique_prefixes=len(unique),
        unique_utterances=len(texts),
        computed_utterances=misses,
        utterance_cache_hits=len(texts) - misses,
        encoding_seconds=elapsed,
        embedding_seconds=perf_counter() - start,
    )
