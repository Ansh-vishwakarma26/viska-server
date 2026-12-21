"""The meaning guard runs on the bundled prompt only, within the proofreading time limit."""
from __future__ import annotations

import logging

import pytest

from viska_server.fidelity import PUNCTUATE
from viska_server.proofread import base
from viska_server.proofread.base import Provider

RAW = "Boka ... det kommer en hantverkare på tisdag och han behöver komma in"
GLUED = "Boka en hantverkare på tisdag och han behöver komma in."
PUNCTUATED = "Boka. Det kommer en hantverkare på tisdag och han behöver komma in."


@pytest.fixture(autouse=True)
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("VISKA_SERVER_ROOT", str(tmp_path))
    return tmp_path


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def monotonic(self) -> float:
        return self.now


class Fake(Provider):
    def __init__(self, *answers: str, takes: float = 0.0, clock: Clock | None = None) -> None:
        super().__init__("fake", 8.0)
        self.answers = list(answers)
        self.takes, self.clock = takes, clock
        self.calls: list[tuple[list[dict[str, str]], float | None]] = []

    def request(self, messages, timeout=None):
        self.calls.append((messages, timeout))
        if self.clock:
            self.clock.now += self.takes
        answer = self.answers.pop(0)
        if isinstance(answer, BaseException):
            raise answer
        return answer


def test_a_glued_clause_is_repaired():
    provider = Fake(GLUED, f"<dictation>\n{PUNCTUATED}\n</dictation>")
    assert provider.proofread(RAW, "sv", timeout=10) == (PUNCTUATED, "default")
    system, user = provider.calls[1][0]
    assert system["content"] == f"{PUNCTUATE['sv']}\n\n{base.frame('sv')}"
    assert user["content"].startswith("<dictation>\nBoka ... det kommer")
    assert 0 < provider.calls[1][1] <= 10


def test_other_languages_use_the_english_prompt_files():
    provider = Fake("Order a plumber coming on Tuesday and he needs the key.", "nonsense")
    raw = "Order ... there is a plumber coming on Tuesday and he needs the key"
    text, _ = provider.proofread(raw, "de")
    assert text == "Order. There is a plumber coming on Tuesday and he needs the key."
    assert provider.calls[1][0][0]["content"] == f"{PUNCTUATE['en']}\n\n{base.frame('en')}"


def test_client_and_server_prompts_are_left_alone(root):
    provider = Fake(GLUED, GLUED)
    assert provider.proofread(RAW, "sv", "Mitt eget stilval") == (GLUED, "client")
    directory = root / "etc/viska-server/prompts"
    directory.mkdir(parents=True)
    (directory / "sv.txt").write_text("Serverns egen prompt")
    assert provider.proofread(RAW, "sv") == (GLUED, "server")
    assert len(provider.calls) == 2


def test_no_extra_call_when_the_time_is_nearly_up(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(base, "time", clock)
    provider = Fake(GLUED, takes=8.6, clock=clock)
    assert provider.proofread(RAW, "sv", timeout=10) == (PUNCTUATED, "default")  # the speaker's words
    assert len(provider.calls) == 1


def test_the_extra_call_gets_only_the_time_that_is_left(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(base, "time", clock)
    provider = Fake(GLUED, PUNCTUATED, takes=6.0, clock=clock)
    provider.proofread(RAW, "sv")  # no explicit limit: the provider's own 8 s
    assert provider.calls[1][1] == pytest.approx(2.0)


def test_a_failing_repair_call_keeps_the_speakers_words():
    provider = Fake(GLUED, RuntimeError("boom"))
    assert provider.proofread(RAW, "sv") == (PUNCTUATED, "default")


def test_a_failing_guard_never_fails_the_dictation(monkeypatch, caplog):
    def broken(*_args):
        raise RuntimeError(f"cannot repair {RAW}")

    monkeypatch.setattr(base, "repair", broken)
    with caplog.at_level(logging.DEBUG):
        assert Fake(GLUED).proofread(RAW, "sv") == (GLUED, "default")
    assert "proofread_repair_failed type=RuntimeError" in caplog.text and "Boka" not in caplog.text
