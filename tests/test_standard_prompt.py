"""A new standard prompt wins over saved copies and older server prompts."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from viska_server import cli, prompts
from viska_server.config import Settings, migrate, proofread_model

TOKEN = "a" * 40
VENDOR = Path(__file__).resolve().parents[1] / "viska_server/vendor/prompts"
OLD_STANDARD = "An earlier standard prompt."


def standard(lang: str) -> str:
    return json.loads((VENDOR / f"{lang}.json").read_text(encoding="utf-8"))["intuitive"]


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("VISKA_SERVER_ROOT", str(tmp_path))
    directory = tmp_path / "etc/viska-server"
    (directory / "prompts").mkdir(parents=True)
    (directory / "secrets.env").write_text(f"VISKA_SERVER_TOKEN={TOKEN}\n")
    (directory / "config.toml").write_text("schema = 1\n")
    return tmp_path


def server_file(root: Path, lang: str) -> Path:
    return root / f"etc/viska-server/prompts/{lang}.txt"


@pytest.fixture
def old_standard(monkeypatch):
    listed = prompts._standard_prompts() | {hashlib.sha256(OLD_STANDARD.encode()).hexdigest()}
    monkeypatch.setattr(prompts, "_standard_prompts", lambda: listed)


@pytest.mark.parametrize("lang", ["sv", "en"])
def test_the_bundled_prompt_is_listed_as_standard(lang):
    assert prompts.is_standard_prompt(f"\n{standard(lang)}\n")
    assert not prompts.is_standard_prompt(standard(lang) + " Be brief.")


@pytest.mark.parametrize("copy", [OLD_STANDARD, f"  {OLD_STANDARD}\n\n", standard("sv")])
def test_a_client_copy_of_a_standard_prompt_counts_as_none(root, old_standard, copy):
    system, source = prompts.prompt("sv", copy)
    assert source == "default" and system.startswith(standard("sv"))
    server_file(root, "sv").write_text("Serverns egen prompt")
    system, source = prompts.prompt("sv", copy)
    assert source == "server" and system.startswith("Serverns egen prompt")


@pytest.mark.parametrize("content", [OLD_STANDARD + "\n", standard("en")])
def test_a_server_copy_of_a_standard_prompt_counts_as_none(root, old_standard, content):
    server_file(root, "en").write_text(content, encoding="utf-8")
    assert prompts.prompt("en")[1] == "default"
    assert prompts.prompt("en", "My own prompt")[1] == "client"


def test_a_broken_server_file_falls_back_to_the_bundled_prompt(root):
    server_file(root, "sv").write_bytes(b"\xff\xfe\x00 not UTF-8")
    assert prompts.prompt("sv")[1] == "default"


def test_migration_removes_copies_and_never_touches_a_changed_prompt(root, old_standard):
    server_file(root, "sv").write_text(OLD_STANDARD + "\n")
    server_file(root, "en").write_text("Our own prompt")
    assert migrate() == ["prompt.sv=standard"]
    assert not server_file(root, "sv").exists()
    assert server_file(root, "en").read_text() == "Our own prompt"
    assert migrate() == []
    assert prompts.prompt("sv")[1] == "default" and prompts.prompt("en")[1] == "server"


def test_a_changed_prompt_that_0_4_5_moved_aside_is_put_back(root, old_standard):
    directory = server_file(root, "sv").parent
    (directory / "sv.txt.replaced-0.4.5").write_text("Egen prompt")
    (directory / "en.txt.replaced-0.4.5").write_text(OLD_STANDARD)
    assert migrate() == ["prompt.sv=restored"]
    assert server_file(root, "sv").read_text() == "Egen prompt"
    assert not server_file(root, "en").exists()


def test_a_prompt_written_after_0_4_5_wins_over_the_moved_one(root):
    server_file(root, "sv").write_text("Ny prompt")
    (server_file(root, "sv").parent / "sv.txt.replaced-0.4.5").write_text("Gammal prompt")
    assert migrate() == []
    assert server_file(root, "sv").read_text() == "Ny prompt"


def test_a_broken_prompt_file_never_fails_the_update(root, caplog):
    server_file(root, "sv").write_bytes(b"\xff\xfe\x00")
    server_file(root, "en").mkdir()
    assert migrate() == []
    assert "prompt_migration_failed language=sv" in caplog.text


@pytest.mark.parametrize(("body", "changes", "model"), [
    ('provider = "openrouter"\nmodel = "moonshotai/kimi-k3"\nopenrouter_provider = "river"',
     ["proofread.model=standard"], "deepseek/deepseek-v4.1-flash-1214"),
    ('provider = "openrouter"\nopenrouter_provider = "inceptron/fp4"', [], "deepseek/deepseek-v4.1-flash-1214"),
    ('provider = "openrouter"\nopenrouter_provider = "nebius/fp4"',
     ["proofread.model=moonshotai/kimi-k3"], "moonshotai/kimi-k3"),
    ('provider = "ollama_cloud"\nmodel = "kimi-k3"', ["proofread.model=standard"], "deepseek-v4.1-flash:1214"),
    ('provider = "ollama_cloud"\nmodel = "glm-5.4"', [], "glm-5.4"),
    ('provider = "ollama_local"', [], "gemma4"),
])
def test_the_former_default_model_is_replaced_once(root, body, changes, model):
    config = root / "etc/viska-server/config.toml"
    config.write_text(f"schema = 1\n# keep me\n[proofread]\n{body}\n")
    config.chmod(0o640)
    assert migrate() == changes
    assert proofread_model(Settings.load().proofread) == model
    assert "# keep me" in config.read_text() and config.stat().st_mode & 0o777 == 0o640
    # An administrator who chooses the former model again keeps it.
    config.write_text('schema = 1\n[proofread]\nprovider = "ollama_cloud"\nmodel = "kimi-k3"\n')
    assert migrate() == []
    assert proofread_model(Settings.load().proofread) == "kimi-k3"


def test_cli_prompt_show_prints_the_prompt_in_force(root, old_standard, capsys):
    server_file(root, "sv").write_text(OLD_STANDARD)
    assert cli.main(["prompt", "show", "sv"]) == 0
    assert capsys.readouterr().out.strip() == standard("sv")
