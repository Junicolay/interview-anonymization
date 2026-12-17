"""Reproduce the MonoTED Gemma prompts that deliberately retain personal details.

Load a private copy so
the original templates remain available unchanged in the same Python process.
"""

from src.privacy.reference import SCRIPTS
from src.utils import load_module

prompt_builder = load_module(
    "monoted_preserve_pii",
    SCRIPTS / "generate_paraphrase_prompts.py",
)
for name in ("GEMMA_USER_PROMPT", "GEMMA_CONSERVATIVE_USER_PROMPT"):
    template = getattr(prompt_builder, name)
    instruction = "- Replace personally identifying information"
    if template.count(instruction) != 1:
        raise ValueError(f"Review the upstream PII instruction in {name}")
    setattr(
        prompt_builder,
        name,
        template.replace(instruction, "- DO NOT replace personally identifying information"),
    )
