"""Offline smoke test for the selected uv profile. No datasets or model downloads."""

import argparse
import sys
from importlib import import_module
from importlib.metadata import version


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device", choices=("cpu", "gpu"))
    parser.add_argument("--external", action="store_true")
    parser.add_argument("--require-cuda", action="store_true")
    args = parser.parse_args()
    print(sys.executable, sys.version)
    if sys.version_info[:2] != (3, 11):
        raise SystemExit("Expected Python 3.11")

    import torch
    import torchaudio

    print("torch", torch.__version__, "torchaudio", torchaudio.__version__)
    if (torch.version.cuda is not None) != (args.device == "gpu"):
        raise SystemExit("Unexpected PyTorch build for this profile")
    if args.require_cuda:
        if not torch.cuda.is_available():
            raise SystemExit("CUDA unavailable. Run inside a Kuma GPU allocation.")
        print(torch.cuda.get_device_name(), torch.ones(1, device="cuda").item())

    for module in (
        "src.privacy.reference",
        "accelerate",
        "convokit",
        "dtw",
        "einops",
        "faster_whisper",
        "huggingface_hub",
        "ipykernel",
        "jiwer",
        "joblib",
        "jupyterlab",
        "matplotlib",
        "mlflow",
        "nltk",
        "numpy",
        "pandas",
        "pyarrow",
        "requests",
        "safetensors",
        "scipy",
        "sentence_transformers",
        "sentencepiece",
        "sklearn",
        "soundfile",
        "speechbrain",
        "transformers",
        "yaml",
    ):
        import_module(module)
    if args.external:
        from openai import OpenAI  # noqa: F401
        from TTS.api import TTS  # noqa: F401
        from TTS.tts.models.xtts import load_audio, wav_to_mel_cloning  # noqa: F401

        import_module("whisper")
    print("Imports passed. ConvoKit", version("convokit"))


if __name__ == "__main__":
    main()
