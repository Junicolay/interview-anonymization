"""Fetch pinned upstream StyloSpeaker files and its English CPU tools, isolated in data/cache."""

import hashlib
import json
import subprocess
import sys
from urllib.request import urlopen

from src.privacy.stylospeaker import CACHE, SOURCE, FILES, MODELS, REVISION


def fetch(url, path, expected, algorithm="sha256"):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if hashlib.new(algorithm, path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Existing file differs: {path}")
        return
    with urlopen(url, timeout=180) as response:
        raw = response.read()
    if hashlib.new(algorithm, raw).hexdigest() != expected:
        raise ValueError(f"Unexpected download: {url}")
    with path.open("xb") as stream:
        stream.write(raw)


def main():
    for name, digest in FILES.items():
        fetch(
            f"https://raw.githubusercontent.com/caggazzotti/styloSpeaker/{REVISION}/{name}",
            SOURCE / name,
            digest,
        )
    fetch(
        "https://raw.githubusercontent.com/stanfordnlp/stanza-resources/main/resources_1.10.0.json",
        CACHE / "resources.json",
        "3efb2833a67c0184fac2ea9986c04f9585bfb89fb943a4ab1a6bcbed641d6be0",
    )
    resources = json.loads((CACHE / "resources.json").read_text())["en"]
    for model in MODELS:
        kind, package = model.split("/")
        fetch(
            f"https://huggingface.co/stanfordnlp/stanza-en/resolve/v1.10.0/models/{model}.pt",
            CACHE / "en" / f"{model}.pt",
            resources[kind][package]["md5"],
            "md5",
        )
    # The research environment already supplies the other dependencies, including CPU PyTorch.
    subprocess.run(
        [
            "uv",
            "pip",
            "install",
            "--python",
            sys.executable,
            "--target",
            str(CACHE / "packages"),
            "--no-deps",
            "stanza==1.10.1",
            "textstat==0.7.7",
            "pyphen==0.17.2",
            "cmudict==1.0.32",
            "importlib_resources==6.5.2",
            "importlib_metadata==8.7.0",
            "zipp==3.23.0",
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
