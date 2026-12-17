"""Load the authors' content scripts without adding their generic utils to sys.path."""

from functools import lru_cache

import yaml

from src.paths import PROJECT_ROOT
from src.utils import load_module

UPSTREAM_REVISION = "eec1577790a22022b5cbebce55f0b4e45157ba5d"
ROOT = PROJECT_ROOT / "external" / "long-form-speech-anonymization"
SCRIPTS = ROOT / "scripts" / "content_anonymization"
CONFIG = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
SCALES = tuple(CONFIG["num_utts_options"])


@lru_cache(None)
def script(name):
    return load_module(f"aggazzotti_{name}", SCRIPTS / f"{name}.py")


conversion = script("paraphrase_responses_to_utterances")
normalize_trial = script("utils").normalize_text
