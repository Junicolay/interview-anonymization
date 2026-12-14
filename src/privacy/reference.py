"""Load the authors' content scripts without adding their generic utils to sys.path."""

from functools import lru_cache
from importlib.util import module_from_spec, spec_from_file_location

import yaml

from src.paths import PROJECT_ROOT

ROOT = PROJECT_ROOT / "external" / "long-form-speech-anonymization"
SCRIPTS = ROOT / "scripts" / "content_anonymization"
CONFIG = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
SCALES = tuple(CONFIG["num_utts_options"])


@lru_cache(None)
def script(name):
    path = SCRIPTS / f"{name}.py"
    spec = spec_from_file_location(f"aggazzotti_{name}", path)
    if spec is None or spec.loader is None:
        raise ImportError(str(path))
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


conversion = script("paraphrase_responses_to_utterances")
normalize_trial = script("utils").normalize_text
