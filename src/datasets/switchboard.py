"""Switchboard dialogue-act segments from ConvoKit's SwDA corpus."""

import re

import pandas as pd

from src.privacy.reference import normalize_trial

# SwDA uses single brackets around repairs and *[[...]] for editor notes.
_NOTES = re.compile(
    r"\*\[\[.*?\]\]|<+[^<>]*>+|\{(?![ACDEF]\b)[^{}]*\}"
    r"|\[(?:laughter|noise|silence|vocalized-noise|child_talking|children|clanking)\]",
    re.IGNORECASE | re.DOTALL,
)
_MARKERS = re.compile(r"\{[ACDEF]\b|[{}\[\]()+/#*<>]|-{2,}|(?<!\w)-(?!\w)")
# Keep contractions, hyphenated backchannels and truncated words as single tokens.
_WORD = re.compile(r"[^\W_]+(?:['’-][^\W_]+)*")


def clean_utterance(raw: str) -> str:
    """Strip markup without deleting reparanda, uncertain speech or filled pauses."""
    text = _NOTES.sub(" ", raw)
    text = _MARKERS.sub(" ", text)
    if not _WORD.search(text):
        return ""
    return re.sub(r"\s+([.,?!;:])", r"\1", " ".join(text.split())).lstrip(",;: ")


def word_count(cleaned: str) -> int:
    """Count spoken tokens in cleaned text, ignoring standalone punctuation."""
    return len(_WORD.findall(cleaned))


def iter_segments(conversations):
    """Yield all tagged segments, including non-speech, in source order per call."""
    for conversation in conversations:
        topic = (conversation.meta.get("topic_description") or "").strip() or None
        # ConvoKit timestamps are absent. The numeric suffix is the turn index.
        turns = sorted(conversation.iter_utterances(), key=lambda u: int(u.id.rsplit("-", 1)[1]))
        for turn in turns:
            tags = turn.meta.get("tag")
            if not isinstance(tags, list):
                raise ValueError(f"Missing SwDA dialogue-act segments for {turn.id}")
            for index, (raw, act) in enumerate(tags):
                cleaned = clean_utterance(raw)
                yield {
                    "speaker": turn.speaker.id,
                    "conversation": conversation.id,
                    "topic": topic,
                    "turn_id": turn.id,
                    "segment_index": index,
                    "dialogue_act": act,
                    "raw": raw,
                    "cleaned": cleaned,
                    "normalized": normalize_trial(cleaned),
                    "n_words": word_count(cleaned),
                }


def eligible_conversations(segments: pd.DataFrame, scale: int, min_words: int = 0) -> pd.DataFrame:
    """Require a spoken prefix of the given length in two calls on distinct topics."""
    if scale < 1 or min_words < 0:
        raise ValueError("Expected a positive scale and a non-negative word threshold")
    spoken = segments.loc[segments.n_words.gt(0) & segments.topic.notna()]
    keys = ["speaker", "conversation", "topic"]
    prefix = spoken.groupby(keys, sort=False).head(scale)
    calls = prefix.groupby(keys, as_index=False).agg(
        n_utterances=("n_words", "size"), prefix_words=("n_words", "sum")
    )
    calls = calls.loc[calls.n_utterances.eq(scale) & calls.prefix_words.ge(min_words)]
    speakers = calls.groupby("speaker")
    return calls.loc[
        speakers.conversation.transform("nunique").ge(2) & speakers.topic.transform("nunique").ge(2)
    ]
