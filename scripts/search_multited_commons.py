"""Stream CC transcript catalogue columns only. Never fetch full video shards."""

import json
import re
import tempfile
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import requests

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data/cache/multited_expansion"
REV = "9addbabbfcd7409acbcd11a3b59ec2aef6da7eb0"
BASE = f"https://huggingface.co/datasets/PleIAs/YouTube-Commons/resolve/{REV}/"


def index_metadata(filename, repo, revision):
    path = CACHE / filename
    if not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        r = requests.get(
            f"https://huggingface.co/api/datasets/{repo}/revision/{revision}", timeout=60
        )
        r.raise_for_status()
        if r.json()["sha"] != revision:
            raise ValueError("Catalogue revision mismatch")
        path.write_text(r.text)
    result = json.loads(path.read_text())
    if result["sha"] != revision:
        raise ValueError("Unexpected local catalogue")
    return result


def normalize(s):
    return " ".join(
        re.findall(
            "[a-z0-9]+",
            unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower(),
        )
    )


def roster():
    df = pd.read_csv(ROOT / "reports/monoted_speaker_file_mapping_audit.csv")
    names = df.metadata_name.tolist()
    assert len(set(names)) == 846
    lookup = {normalize(name): name for name in names}
    lookup.update({"lawrence lessig": "Larry Lessig", "william jefferson clinton": "Bill Clinton"})
    return lookup


def fetch(url, span):
    for i in range(5):
        try:
            with requests.get(
                url, headers={"Range": f"bytes={span}"}, stream=True, timeout=45
            ) as r:
                if r.status_code == 429:
                    time.sleep(int(r.headers.get("Retry-After", 60)))
                    continue
                r.raise_for_status()
                if r.status_code != 206:
                    raise ValueError("Range not supported")
                start, end, size = map(int, re.findall(r"\d+", r.headers["Content-Range"]))
                data = r.content
                if len(data) != end - start + 1:
                    raise ValueError("Incomplete range")
                return start, size, data
        except requests.RequestException:
            time.sleep(2**i)
    raise RuntimeError("Catalogue unavailable")


def catalogue(name):
    path = CACHE / (name + ".csv")
    if path.exists():
        return
    try:
        url = BASE + name
        off, size, tail = fetch(url, "-2097152")
        with tempfile.TemporaryFile() as f:
            f.write(b"PAR1")
            f.seek(off)
            f.write(tail)
            f.flush()
            meta = pq.ParquetFile(f).metadata
            cols = [
                "title",
                "channel",
                "date",
                "license",
                "original_language",
                "transcription_language",
                "word_count",
            ]
            for g in range(meta.num_row_groups):
                group = meta.row_group(g)
                for i in range(group.num_columns):
                    col = group.column(i)
                    if col.path_in_schema not in cols:
                        continue
                    start = col.dictionary_page_offset or col.data_page_offset
                    end = start + col.total_compressed_size - 1
                    if start < off:
                        pos, _, data = fetch(url, f"{start}-{end}")
                        assert pos == start and len(data) == end - start + 1
                        f.seek(pos)
                        f.write(data)
            f.flush()
            df = pq.ParquetFile(f).read(columns=cols).to_pandas()
        df.index.name = "row"
        matches = []
        for idx, title in df.title.drop_duplicates().items():
            text = normalize(title)
            if not FIRST.search(text):
                continue
            for m in PATTERN.finditer(text):
                matches.append((title, NAMES[m.group()]))
        results = df.reset_index().merge(
            pd.DataFrame(matches, columns=["title", "speaker"]), on="title"
        )
        results.to_csv(path, index=False)
        print(name, len(results), results.speaker.nunique(), flush=True)
    except Exception as e:
        print(name, type(e).__name__, str(e)[:90], flush=True)


if __name__ == "__main__":
    NAMES = roster()
    FIRST = re.compile(r"\b(?:" + "|".join(sorted({n.split()[0] for n in NAMES})) + r")\b")
    PATTERN = re.compile(r"\b(?:" + "|".join(sorted(NAMES, key=len, reverse=True)) + r")\b")
    index = index_metadata("index.json", "PleIAs/YouTube-Commons", REV)
    assert index["sha"] == REV
    with ThreadPoolExecutor(4) as pool:
        list(
            pool.map(
                catalogue,
                [r["rfilename"] for r in index["siblings"] if r["rfilename"].endswith(".parquet")],
            )
        )
