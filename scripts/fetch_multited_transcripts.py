"""Retrieve only original-English CC BY transcript rows, checking mirror identity."""

import io
import json
import tempfile
from pathlib import Path
import re
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import pyarrow.parquet as pq

from scripts.search_multited_commons import BASE, CACHE, fetch, REV, ROOT


def size(name):
    out = CACHE / (name + ".rows")
    if not out.exists():
        _, _, tail = fetch(BASE + name, "-65536")
        out.write_text(str(pq.ParquetFile(io.BytesIO(tail)).metadata.num_rows))
    return int(out.read_text())


MIRROR = "005f7fce9d53aed1348e4a4ebb50539795684b59"


def mirror_index(offset):
    width, extra = divmod(22684737, 597)
    boundary = (width + 1) * extra
    if offset < boundary:
        return divmod(offset, width + 1)
    shard, local = divmod(offset - boundary, width)
    return shard + extra, local


def retrieve(item):
    offset, row = item
    path = CACHE / f"row-{offset}.json"
    if path.exists():
        return
    shard, local = mirror_index(offset)
    url = f"https://huggingface.co/datasets/Rijgersberg/YouTube-Commons/resolve/{MIRROR}/data/train-{shard:05d}-of-00597.parquet"
    try:
        footer = CACHE / f"footer-{shard}"
        if not footer.exists():
            _, _, tail = fetch(url, "-262144")
            with tempfile.NamedTemporaryFile(dir=CACHE, delete=False) as t:
                t.write(tail)
            Path(t.name).replace(footer)
        tail = footer.read_bytes()
        meta = pq.ParquetFile(io.BytesIO(tail)).metadata
        group, index = divmod(local, 1000)
        g = meta.row_group(group)
        start = g.column(0).dictionary_page_offset or g.column(0).data_page_offset
        last = g.column(g.num_columns - 1)
        end = (
            (last.dictionary_page_offset or last.data_page_offset) + last.total_compressed_size - 1
        )
        pos, _, data = fetch(url, f"{start}-{end}")
        if pos != start or len(data) != end - start + 1:
            raise ValueError("Incorrect range")
        with tempfile.TemporaryFile() as f:
            f.write(b"PAR1")
            f.seek(pos)
            f.write(data)
            f.flush()
            record = (
                pq.ParquetFile(f, metadata=meta)
                .read_row_group(group)
                .slice(index, 1)
                .to_pylist()[0]
            )
        if any(
            str(record[k]) != str(getattr(row, k))
            for k in (
                "title",
                "channel",
                "original_language",
                "transcription_language",
                "word_count",
                "license",
            )
        ):
            raise ValueError("Row identity mismatch")
        path.write_text(json.dumps(record))
    except Exception as e:
        print(offset, type(e).__name__, str(e)[:80], flush=True)


def screen(items):
    for offset, r in items:
        if re.search(
            r"\b(wikipedia|reaction|reacts|interview|panel|debate|podcast|review|highlights|trailer|parody|audiobook|remix|lyrics|tribute|biography|gameplay|versus|vs|tedx|ted)\b",
            str(r.title) + " " + str(r.channel),
            re.I,
        ):
            continue
        yield offset, r


def candidates():
    index = json.loads((CACHE / "index.json").read_text())
    assert index["sha"] == REV
    files = sorted(r["rfilename"] for r in index["siblings"] if r["rfilename"].endswith(".parquet"))
    with ThreadPoolExecutor(3) as pool:
        sizes = list(pool.map(size, files))
    offset = 0
    for name, n in zip(files, sizes, strict=True):
        path = CACHE / (name + ".csv")
        if path.exists():
            df = pd.read_csv(path)
            for r in df.itertuples():
                if (
                    r.original_language == r.transcription_language == "en"
                    and r.word_count >= 225
                    and " " in r.speaker
                    and r.license == "Creative Commons Attribution license (reuse allowed)"
                ):
                    yield offset + r.row, r
        offset += n


def leads():
    return {
        int(k) for k in (ROOT / "protocols/multited_caption_leads.txt").read_text().splitlines()
    }


if __name__ == "__main__":
    selected = leads()
    with ThreadPoolExecutor(3) as pool:
        list(
            pool.map(
                retrieve,
                sorted(
                    (item for item in screen(candidates()) if item[0] in selected),
                    key=lambda x: -x[1].word_count,
                ),
            )
        )
