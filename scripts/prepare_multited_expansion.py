"""Prepare local review units. No title or description match constitutes identity verification."""

import json
import re
from functools import lru_cache

from scripts.search_multited_commons import CACHE, normalize, roster
from scripts.run_multited_cross_recording_baseline import atomic_json, sha256_json
from src.content.transcript import clean_transcript, split_into_utterances

SAT = "137da054051ad9f1eac42025f758db4ac9f22535"
TOKENIZER = "e73636d4f797dec63c3081bb6ed5c7b0bb3f2089"
UNITS = CACHE / "units"
NAMES = roster()


@lru_cache
def segmenter():
    from wtpsplit import SaT
    from huggingface_hub import snapshot_download
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 3
    return SaT(
        snapshot_download("segment-any-text/sat-3l-sm", revision=SAT, local_files_only=True),
        tokenizer_name_or_path=snapshot_download(
            "facebookAI/xlm-roberta-base", revision=TOKENIZER, local_files_only=True
        ),
        ort_providers=["CPUExecutionProvider"],
        ort_kwargs={"sess_options": options},
    )


def needs_boundaries(text):
    return len(re.findall(r"[.!?](?:\s|$)", text)) * 80 < len(text.split())


def units(text, *, original_window=False):
    text = clean_transcript(text)
    # Caption streams without regular sentence punctuation need boundary inference.
    if needs_boundaries(text):
        if original_window:
            parts = segmenter().split(text, block_size=512, stride=64)
            return [x.strip() for x in parts if len(x.split()) >= 3], "sat-" + SAT
        parts = segmenter().split(text, block_size=256, stride=192, batch_size=8)
        return [x.strip() for x in parts if len(x.split()) >= 3], "sat-256-192-" + SAT
    return split_into_utterances(text), "punctuation"


def inputs():
    for path in sorted(CACHE.glob("*.gz.matches")):
        with path.open() as f:
            for line in f:
                a = json.loads(line)
                yield dict(
                    id=a["id"],
                    names=a["matches"],
                    channel=a["channel_id"],
                    title=a["title"],
                    description=a["description"] or "",
                    date=a["published_time"],
                    text=a["text"],
                    license=a["metadata"]["license"],
                    url=a["metadata"]["url"],
                    source="common-pile",
                    provenance=a["metadata"]["provenance"],
                )
    for path in sorted(CACHE.glob("row-*.json")):
        a = json.loads(path.read_text())
        title = " " + normalize(a["title"]) + " "
        names = sorted(
            {n for alias, n in NAMES.items() if " " in alias and " " + alias + " " in title}
        )
        yield dict(
            id=a["video_id"],
            names=names,
            channel=a["channel"],
            title=a["title"],
            description="",
            date=a["date"],
            text=a["text"],
            license=a["license"],
            url=a["video_link"],
            source="pleias",
            provenance=path.stem,
        )


def prepare(*, punctuated_only=False, selected_ids=None):
    import langid
    from scripts.fetch_multited_transcripts import leads

    selected = leads()

    UNITS.mkdir(exist_ok=True)
    for a in inputs():
        if selected_ids is not None and a["id"] not in selected_ids:
            continue
        if not a["names"] or not re.fullmatch(r"[a-zA-Z0-9_-]{11}", a["id"]):
            continue
        if a["source"] == "pleias" and (
            int(a["provenance"].split("-")[1]) not in selected
            or (UNITS / ("common-pile-" + a["id"] + ".json")).exists()
        ):
            continue
        dest = UNITS / (a["source"] + "-" + a["id"] + ".json")
        if dest.exists():
            continue
        raw = a.pop("text")
        if not raw or len(raw.split()) < 225:
            continue
        language = langid.classify(raw[:8000])[0]
        if language != "en":
            continue
        if punctuated_only and needs_boundaries(clean_transcript(raw)):
            continue
        # Preserve the initial SaT batch settings for the recorded source.
        parts, method = units(raw, original_window=a["id"] == "0DLutkqouAo")
        atomic_json(
            dest,
            dict(**a, units=parts, method=method, raw_sha256=sha256_json(raw), language=language),
        )


if __name__ == "__main__":
    prepare()
