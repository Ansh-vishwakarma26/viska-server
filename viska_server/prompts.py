"""Bundled, server-override, and client-override proofreading instructions."""
from __future__ import annotations

import hashlib
import json
import re
from functools import lru_cache
from pathlib import Path

from .config import root_path

_TAG = re.compile(r"</?dictation>", re.IGNORECASE)
_VENDOR = Path(__file__).parent / "vendor/prompts"


def prompt_language(language: str) -> str:
    """The language of the prompt files used for a dictation language."""
    return language if language in ("sv", "en") else "en"


def bundled(language: str) -> dict[str, str]:
    path = _VENDOR / f"{prompt_language(language)}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def override_path(language: str) -> Path:
    """The server's own prompt file."""
    return root_path(f"/etc/viska-server/prompts/{prompt_language(language)}.txt")


@lru_cache(maxsize=1)
def _standard_prompts() -> frozenset[str]:
    try:
        data = json.loads((_VENDOR / "standard.json").read_text(encoding="utf-8"))
        return frozenset(data["sha256"])
    except (OSError, ValueError, KeyError, TypeError):
        return frozenset()


def is_standard_prompt(text: str) -> bool:
    """True for a copy of any Intuitive prompt Viska has shipped, current or earlier.

    Such a copy, saved in a client or on the server, would otherwise stay behind when a
    new version improves the standard prompt.
    """
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest() in _standard_prompts()


def server_prompt(language: str) -> str:
    """The server's own prompt, or "" when there is none that replaces the bundled one."""
    try:
        text = override_path(language).read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError):
        return ""  # absent or broken: the bundled prompt applies
    return "" if is_standard_prompt(text) else text


def frame(language: str) -> str:
    """The instruction that explains the <dictation> delimiters to the model."""
    return bundled(language)["frame"]


def prompt(language: str, client: str | None = None, allow_client: bool = True) -> tuple[str, str]:
    data = bundled(language)
    source = "default"
    system = data["intuitive"]
    override = server_prompt(language)
    if override:
        system, source = override, "server"
    if client and allow_client and not is_standard_prompt(client):
        system, source = client, "client"
    return f"{system}\n\n{data['frame']}", source


def wrap_dictation(text: str) -> str:
    return f"<dictation>\n{text}\n</dictation>"


def unwrap_dictation(text: str) -> str:
    return _TAG.sub("", text).strip()
