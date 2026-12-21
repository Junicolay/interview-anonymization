"""Stream Common Pile, retaining only CC BY roster candidates locally."""

import gzip
import json
import re
from concurrent.futures import ThreadPoolExecutor
import requests
from scripts.search_multited_commons import CACHE, normalize, roster, index_metadata

NAMES = roster()
PATTERN = re.compile(r"\b(?:" + "|".join(sorted(NAMES, key=len, reverse=True)) + r")\b")
FIRST = set(n.split()[0] for n in NAMES)
REV = "dff8c8a54e98bce64c2e7ce9a8466c144c1cddd6"


def search(name):
    out = CACHE / (name + ".matches")
    if out.exists():
        return
    url = f"https://huggingface.co/datasets/common-pile/youtube_filtered/resolve/{REV}/{name}"
    count = 0
    with (
        requests.get(url, stream=True, timeout=120) as r,
        out.with_suffix(".partial").open("w") as f,
    ):
        r.raise_for_status()
        for line in gzip.GzipFile(fileobj=r.raw):
            a = json.loads(line)
            if not a.get("text") or not a["metadata"]["license"].startswith(
                "Creative Commons - Attribution -"
            ):
                continue
            title = normalize(a.get("title") or "")
            desc = normalize((a.get("description") or "")[:600])
            text = title + " " + desc
            if FIRST.isdisjoint(text.split()):
                continue
            names = {
                NAMES[m.group()]
                for m in PATTERN.finditer(text)
                if " " in m.group() or m.group() == title
            }
            if names:
                a["matches"] = sorted(names)
                a["title_matches"] = sorted(
                    {NAMES[m.group()] for m in PATTERN.finditer(title)} & names
                )
                print(json.dumps(a), file=f)
                count += 1
    out.with_suffix(".partial").replace(out)
    print(name, count, flush=True)


if __name__ == "__main__":
    d = index_metadata("common.json", "common-pile/youtube_filtered", REV)
    assert d["sha"] == REV
    with ThreadPoolExecutor(2) as pool:
        list(
            pool.map(
                search, [x["rfilename"] for x in d["siblings"] if x["rfilename"].endswith(".gz")]
            )
        )
