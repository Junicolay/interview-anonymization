# Aggazzotti implementation audit

## Provenance

The Git link in local commit `6ee4471` points to
[upstream eec1577790a22022b5cbebce55f0b4e45157ba5d](https://github.com/caggazzotti/long-form-speech-anonymization/commit/eec1577790a22022b5cbebce55f0b4e45157ba5d).
All 26 paths, blob IDs and file modes in the local import `860d9cd` match
[GitHub's recursive tree](https://api.github.com/repos/caggazzotti/long-form-speech-anonymization/git/trees/eec1577790a22022b5cbebce55f0b4e45157ba5d?recursive=1).
The restored directory matches that import. No upstream upgrade or local
patches remain. To check tracked changes and additions from the project root,
run `git diff 860d9cd -- external/long-form-speech-anonymization` and
`git ls-files --others --exclude-standard external/long-form-speech-anonymization`.

## License and attribution

The pinned tree has no LICENSE or COPYING file. The upstream
[License section](https://github.com/caggazzotti/long-form-speech-anonymization/blob/eec1577790a22022b5cbebce55f0b4e45157ba5d/README.md#license)
addresses Fisher data under Linguistic Data Consortium terms. I found no
explicit software license in the snapshot. The root MIT notice identifies
Julien Nicolay's work. Do not label the upstream code or its adapted portions
as MIT. Confirm redistribution permissions with the authors before publishing.
The [SLUAR model card](https://huggingface.co/c-aggazzotti/sluar_75000/blob/ffb2bd9e8036bf849c35847cbc1c8d3f6c983466/README.md)
lists Apache-2.0 for the checkpoint, separately from the research repository.

## Differences at local commit 3f3e23c

Five modified files, one addition and no deletions. Python paths below are
relative to `scripts/content_anonymization/` in the external directory.

| File | Local change | Resolution |
| --- | --- | --- |
| `README.md` | Removed a prompt-generation example | Restored for provenance. The actual script is under `scripts/content_anonymization/`. |
| `requirements.txt` | Added `openai-whisper` | Restored. Upstream standalone Whisper transcription still needs the `whisper` import. Our MonoTED preparation uses Faster-Whisper. |
| `embed_trials_sluar.py` | Postponed annotations for Python 3.9 | Restored. Import this helper only on Python 3.10+ for compatible single-episode CUDA calls. |
| `generate_paraphrase_prompts.py` | Reversed the instruction to replace personal information in both Gemma templates | Restored. The historical MonoTED wording lives in an isolated module instance in `src/privacy/legacy_prompts.py`. |
| `run_local_gemma_paraphrase.py` | Pinned loader revisions, recorded model and finish reason, checkpointed responses | Restored. The local worker in `gemma.py` needs token IDs to detect truncation and a callback to resume interrupted jobs. The upstream CLI lacks those metadata fields. |
| `run_llamacpp_paraphrase.py` | Added a local OpenAI-compatible server backend | Moved to `src/privacy/llamacpp.py`. Invoke with `python -m src.privacy.llamacpp`. It consumes the upstream message format directly. |

## Scientific boundaries

- **Prompts.** Saved examples in notebooks 10 and 11 request PII substitution.
  Fresh prompts now match those examples, reversing the pre-cleanup checkout's
  instruction. Notebook 11 writes under `upstream_replace_pii/` to avoid mixing
  its files with notebook 12. The new path can trigger generation on a rerun.
  Notebooks 10–12 now compare full requests before reusing fixed filenames.
  A mismatch or an orphan response file stops execution. Notebook 13 verifies
  the saved historical requests before reading the responses.
- **Historical variant.** Notebooks 12 and 14 request preservation of personal
  details. All 15 saved Hannah Fry request rows matched the local recipe in
  memory. This cannot establish which prompts produced old responses because
  notebooks 11 and 12 previously shared filenames. Do not attribute differences
  between prompt variants to model quality alone. Treat these outputs as sensitive.
- **Text and scores.** Upstream supplies prompt segmentation, context formatting,
  response cleanup, splitting, both distinct normalizers, cosine scores,
  ROC-AUC, EER, greedy alignment and DTW. The local adapters track nonnumeric
  source IDs, prevent enrollment leakage and preserve empty positions.
  Content-preservation notebooks deliberately keep raw case and punctuation.
  The shared JSONL reader now rejects non-object rows.
- **Speaker protocol.** MonoTED uses a within-talk 75-utterance enrollment,
  16-utterance gap and at least 75 test utterances. Ordered all-speaker
  comparisons cannot reproduce Fisher's topic-controlled cross-call trials.
  Keep local cohort selection, cache verification and reporting separate from
  upstream scoring. The legacy 30-speaker report and notebook 14's 50-speaker
  pilot have distinct cohorts.
- **SLUAR.** The [pinned checkpoint](https://huggingface.co/c-aggazzotti/sluar_75000/tree/ffb2bd9e8036bf849c35847cbc1c8d3f6c983466)
  supplies weights and a [configuration](https://huggingface.co/c-aggazzotti/sluar_75000/blob/ffb2bd9e8036bf849c35847cbc1c8d3f6c983466/config.json)
  without an AutoModel mapping or forward implementation. Notebooks 13 and 14
  now share one local reconstruction. Notebook 13 retains local snapshot
  selection and float32, while 14 pins the model and backbone. The CPU,
  batched and Python 3.9 paths need local tensor handling. The shared adapter
  rejects invalid norms. Synthetic checks cover embedding preparation, not
  equivalence of the reconstructed forward pass to the authors' model.
- **Local work.** TPI, NLI evaluation, semantic alignment, chunking, ASR,
  dataset adapters and SwDA preprocessing stay in `src/`. Notebook 14 retains
  its old SwDA outputs for provenance. Its obsolete executable cell is archived
  in Git at `3f3e23c`. Use notebook 15 for corrected coverage.

## Cache and regression checks

- Embeddings are shared for identical ordered text, model and tokenizer
  revisions, backbone, maximum length and embedding implementation. The v1
  implementation identifier retains the SHA-256 of the pre-cleanup file.
  Bump it for semantic changes. No real embedding archives were available
  locally. A synthetic pre-cleanup archive loaded without a forward pass.
- Notebook 14 separates requests by model, backend, speaker, prompt content
  and generation settings. The historical Gemma 3 revision keeps its original
  key. Other revisions get distinct keys. A llama.cpp server can still change
  weights behind the same model ID. Use a new model ID or cache root if that
  happens. Result directories reject incompatible run metadata before writing.
  Old results lack an enrollment digest and old responses lack request digests.
  Matching IDs and schema cannot prove their original provenance.
- Both 15-row Hannah Fry response files passed ID, status and content checks.
  Notebook output JSON matched Git. Tests used local fixtures and mocks only.
  Python 3.12 passed the full suite. Python 3.9 skipped the upstream embedding
  helper test because its annotations need Python 3.10+. Ruff passed.
- Local imports were checked separately from the standalone upstream scripts.
  Both reviewed environments lack `dtw` (needed by notebook 13's upstream
  alignment scorer), `openai`, `whisper` and `TTS` (optional upstream workflows).
  No GPU execution, new experiments or changes to installed packages.
