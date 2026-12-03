"""Load the agent's prompts from the prompts/ folder (the prompt-disclosure deliverable).

The files in prompts/ ARE the prompts the agent sends: nothing is hard-coded
elsewhere, so the disclosure can't drift from the code. Placeholders use
$name / ${name} (string.Template), so JSON braces in prompts need no escaping.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from string import Template

ROOT = Path(__file__).resolve().parents[3]


def prompts_dir() -> Path:
    return Path(os.getenv("PROMPTS_DIR", ROOT / "prompts"))


@lru_cache(maxsize=None)
def _raw(name: str) -> str:
    text = (prompts_dir() / f"{name}.md").read_text(encoding="utf-8")
    # Everything above a line '---8<---' is documentation for humans, not sent to the model.
    marker = "\n---8<---\n"
    return text.split(marker, 1)[1] if marker in text else text


def render(name: str, **values) -> str:
    return Template(_raw(name)).substitute(**{k: str(v) for k, v in values.items()}).strip()


def render_pair(name: str, **values) -> tuple[str, str]:
    """A node prompt file holds a system part and a user part separated by a line
    '===USER==='. The shared prompts/system.md is prepended to the system part."""
    text = render(name, **values)
    system, _, user = text.partition("\n===USER===\n")
    return render("system") + "\n\n" + system.strip(), user.strip()
