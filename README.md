# Interview Anonymization

Research code for speech privacy and content-preservation experiments. This
repository is not a finished, end-to-end anonymization system.

## Python 3.11 setup

Use the same revision of this repository on all three machines. The root
`pyproject.toml` declares dependencies and `uv.lock` fixes the resolved versions
and artifacts. Commit both together. The `.python-version` file selects 3.11
and the project rejects other Python minors. Patch versions may vary.

| Profile | Interpreter relative to this checkout | PyTorch build |
| --- | --- | --- |
| mac | `.venvs/mac/.venv/bin/python` | Apple Silicon, CPU by default |
| jed | `.venvs/jed/.venv/bin/python` | Linux x86-64 CPU |
| kuma | `.venvs/kuma/.venv/bin/python` | Linux x86-64 CUDA 12.1 |

Jed and Kuma share files. Syncing both builds into one directory would replace
the other machine's PyTorch libraries. Make sets `UV_PROJECT_ENVIRONMENT` to a
different project-local `.venv` for each profile. Only setup targets sync.
Tests, notebooks and scripts call that profile's executables directly.
Linux defaults to Jed, including on Kuma. Always specify `PROFILE=kuma` there.

### 1. Prepare each checkout

Start a fresh terminal outside Conda and any active virtual environment.
Use an existing checkout with these changes. For a new checkout, once these
changes are on your branch, run the following once on the Mac and once in
the shared SCITAS home directory.

```bash
git clone https://github.com/Junicolay/interview-anonymization.git
cd interview-anonymization
```

You need Make and [uv](https://docs.astral.sh/uv/getting-started/installation/).
The commands below install the tested uv version if needed. On macOS install
the Command Line Tools with `xcode-select --install` if Make is missing.

```bash
export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/0.13.6/install.sh | sh
fi
uv --version
uv python install 3.11
uv lock --check
```

Run the following blocks from the project root. Setup uses `uv sync --locked`
and stops if the lock is stale. It may download and compile packages. Run
setup on a host with network access before starting offline jobs.

### 2. Install and verify the selected profile

**Mac M1** — use a native arm64 terminal on macOS 14 or later. Check
`uname -m` for `arm64`. The locked ONNX Runtime wheel requires macOS 14.
MPS is optional for code that explicitly supports it.

```bash
uname -m
sw_vers -productVersion
make setup PROFILE=mac
make check PROFILE=mac
make test PROFILE=mac
make lint PROFILE=mac
make kernel PROFILE=mac
source .venvs/mac/.venv/bin/activate
```

**Jed CPU** — the extended setup also covers the optional external tools
tested during migration. Use the ordinary setup if you don't need them.

```bash
cd ~/interview-anonymization
make setup-external PROFILE=jed
make check PROFILE=jed ARGS=--external
make test PROFILE=jed
make lint PROFILE=jed
make kernel PROFILE=jed
source .venvs/jed/.venv/bin/activate
```

**Kuma GPU** — you can prepare this profile from Jed in the same checkout.
Check the [Kuma allocation instructions](https://scitas-doc.epfl.ch/supercomputers/kuma/)
for your account and partition. A kernel name alone does not allocate a GPU.

```bash
cd ~/interview-anonymization
make setup PROFILE=kuma
make check PROFILE=kuma
make test PROFILE=kuma
make kernel PROFILE=kuma
source .venvs/kuma/.venv/bin/activate
```

Inside a Slurm allocation with an NVIDIA GPU on Kuma, run the hardware test.
It requires a visible device and executes a CUDA tensor operation.

```bash
cd ~/interview-anonymization
nvidia-smi
make check PROFILE=kuma ARGS=--require-cuda
```

A regular check verifies the selected build and imports without loading models.
Faster-Whisper uses CTranslate2, which has its own
[CUDA and cuDNN requirements](https://opennmt.net/CTranslate2/installation.html#gpu).
A PyTorch check alone cannot validate transcription. Use CPU flags
`--device cpu --compute-type int8` for CPU transcription.

### 3. Work without changing environments

Activation is optional. To run a script in a batch job, use the absolute
interpreter path, for example `"$HOME/interview-anonymization/.venvs/kuma/.venv/bin/python"`.
Use `deactivate` before switching profiles interactively. In VS Code select
the interpreter in the table and the matching **Interview jed (3.11)**,
**Interview kuma (3.11)** or **Interview mac (3.11)** kernel. Restart the kernel
after syncing. Check `import sys; print(sys.executable)` in a notebook.
For JupyterLab run `make notebooks PROFILE=mac` or substitute your profile.

Keep old environments, data, weights and results until representative runs
on all three machines agree. Avoid bare `uv sync`, `uv run` or `uv add` here.
They can target the legacy root `.venv` even after you activate another
environment. To see the equivalent of the standard Jed setup without Make:

```bash
UV_PROJECT_ENVIRONMENT="$PWD/.venvs/jed/.venv" uv sync --locked --python 3.11 \
  --extra cpu --extra notebooks --extra research --group dev
```

For the Mac change the path to `.venvs/mac/.venv`. For Kuma change the path
and replace `--extra cpu` with `--extra gpu`. Never combine the two extras.
For a dependency change, edit `pyproject.toml`, run `uv lock`, review
`git diff -- pyproject.toml uv.lock`, then rerun setup, checks and tests.
Use the same setup choice on every subsequent sync of that profile.
The ordinary setup prunes optional external packages from that profile.

### Notebook and external code coverage

Standard setup includes notebooks, research and developer tools. It covers
ConvoKit, Faster-Whisper, SpeechBrain, sentence embeddings, DTW and Accelerate
for Gemma's automatic device mapping. The external repositories are preserved
as research snapshots. Their older requirements files contain conflicting
pins, including pandas 1.4.2 and torch 2.0.0. Do not install those over a profile.

For the external OpenAI client, OpenAI Whisper (distinct from Faster-Whisper)
and the Coqui XTTS API, run the following with your chosen profile.

```bash
make setup-external PROFILE=kuma
make check PROFILE=kuma ARGS="--external --require-cuda"
```

The optional extra uses `coqui-tts` for the upstream `TTS` namespace.
Imports do not establish model or numerical equivalence with historical
experiments. Whisper audio decoding may require the system `ffmpeg` executable.
Datasets, model access, API credentials and pretrained weights are separate.
See [data layout](data/README.md) and the individual notebooks. Saved notebook
outputs may contain paths from other machines.

## Prepare MonoTED audio

If you only need this CLI, use `make setup-minimal` followed by
`.venvs/minimal/.venv/bin/prepare-monoted --help`. This separate minimal
profile leaves the three full profiles alone. The Make example below uses
a full profile. Pass `PROFILE=kuma` to use the CUDA environment.

MonoTED is not included. Obtain it under its applicable access terms and place
it in the layout described in [`data/README.md`](data/README.md). Then run a
small CPU smoke test:

```bash
make prepare-monoted ARGS="--root data/raw/MonoTED --limit 1 --model-size tiny --device cpu --compute-type int8"
```

For a full run, omit `--limit 1` and optionally choose a larger model such as
`--model-size medium`. The default output is
`data/processed/monoted/manifest.jsonl`, with extracted WAV segments in
`data/processed/monoted/utterance_audio/`. Existing manifest entries are
skipped; `--overwrite` reprocesses recordings. See
`make help` or `make prepare-monoted ARGS="--help"` for options.
Both the manifest and generated WAV segments remain local and are excluded from
Git. If `--root` points outside the repository, the generated manifest may
contain absolute paths to those source files.

The script uses Faster-Whisper timestamps as segment boundaries. ASR segment
boundaries may not match human-defined utterances, and ASR errors can affect
both segment text and timing.

## Repository map

- `src/`: our ASR, audio, dataset and content metrics, plus the MonoTED
  protocol and model adapters in `src/privacy/`.
- `scripts/prepare_monoted.py`: MonoTED transcription and timestamped audio
  extraction command.
- `notebooks/`: research experiments, including speaker-verification and
  content-preservation analyses.
- `external/long-form-speech-anonymization/`: unmodified Aggazzotti et al.
  snapshot at [`eec1577`](https://github.com/caggazzotti/long-form-speech-anonymization/tree/eec1577790a22022b5cbebce55f0b4e45157ba5d).
- `tests/`: offline checks of local methods and their interfaces to upstream.
- `data/README.md`: required datasets, expected layout, and local output paths.

The root MIT license covers local contributions. The pinned upstream snapshot
contains no explicit software license. See the [license review](AGGAZZOTTI_AUDIT.md#license-and-attribution)
before redistributing the external code or adaptations.

## Data and reproducibility

Read the [implementation audit](AGGAZZOTTI_AUDIT.md) before comparing runs.
Notebooks 12 and 14 explicitly instruct Gemma to retain personal details.
Their outputs may identify speakers. Notebooks 10 and 11 use the upstream
replacement instruction for new prompts.

Raw speech datasets, model weights, caches, and generated audio should remain
local. Verify redistribution terms before publishing or sharing experiment
inputs or derived outputs. Dataset access and licensing are the user's
responsibility.

For reproducible runs, record the dataset version, model identifier, command
line, relevant parameters, and Git commit. Dependencies are declared in
`pyproject.toml` and pinned by the committed `uv.lock`.
