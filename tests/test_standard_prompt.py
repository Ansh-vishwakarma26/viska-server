"""A new standard prompt wins over saved copies and older server prompts."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest

from viska_server import __version__, cli, prompts
from viska_server.config import migrate, replaced_prompt_path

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


def marker(root: Path, lang: str) -> Path:
    return root / f"var/lib/viska-server/migrations/standard-prompt-{lang}"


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


def test_migration_moves_an_older_prompt_aside_once(root):
    server_file(root, "sv").write_text("Gammal egen prompt")
    server_file(root, "en").write_text("Old own prompt")
    replaced_prompt_path("sv").write_text("from an earlier round")
    assert migrate() == ["prompt.sv=standard", "prompt.en=standard"]
    assert not server_file(root, "sv").exists() and not server_file(root, "en").exists()
    assert replaced_prompt_path("sv").name == f"sv.txt.replaced-{__version__}"
    assert replaced_prompt_path("sv").read_text() == "Gammal egen prompt"
    assert marker(root, "sv").read_text().strip() == hashlib.sha256(standard("sv").encode()).hexdigest()
    assert prompts.prompt("sv")[1] == "default"
    # A prompt written afterwards stays until the standard prompt changes again.
    server_file(root, "sv").write_text("Ny egen prompt")
    assert migrate() == []
    assert prompts.prompt("sv") == (f"Ny egen prompt\n\n{prompts.frame('sv')}", "server")


def test_a_changed_standard_prompt_retires_the_server_prompt_again(root):
    assert migrate() == []  # no file: only the markers are written
    assert marker(root, "sv").exists() and marker(root, "en").exists()
    server_file(root, "sv").write_text("Egen prompt")
    marker(root, "sv").write_text("hash of the previous standard prompt\n")
    assert migrate() == ["prompt.sv=standard"]
    assert replaced_prompt_path("sv").read_text() == "Egen prompt"


def test_a_missing_marker_counts_as_changed(root):
    migrate()
    marker(root, "en").unlink()
    server_file(root, "en").write_text("Own prompt")
    assert migrate() == ["prompt.en=standard"]


def test_a_broken_prompt_file_is_moved_like_any_other(root):
    server_file(root, "sv").write_bytes(b"\xff\xfe\x00")
    marker(root, "sv").parent.mkdir(parents=True)
    marker(root, "sv").write_bytes(b"\xff\x00")
    assert migrate() == ["prompt.sv=standard"]
    assert replaced_prompt_path("sv").read_bytes() == b"\xff\xfe\x00"


def test_a_directory_in_the_way_does_not_fail_the_update(root, caplog):
    server_file(root, "sv").write_text("Egen prompt")
    server_file(root, "en").mkdir()  # not a file: left alone
    replaced_prompt_path("sv").mkdir()  # the move cannot succeed
    assert migrate() == []
    assert server_file(root, "sv").read_text() == "Egen prompt" and not marker(root, "sv").exists()
    assert "prompt_migration_failed language=sv" in caplog.text and "Egen prompt" not in caplog.text


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory permissions")
def test_an_unwritable_prompt_directory_does_not_fail_the_update(root):
    server_file(root, "sv").write_text("Egen prompt")
    directory = server_file(root, "sv").parent
    directory.chmod(0o500)
    try:
        assert migrate() == []
        assert server_file(root, "sv").exists() and not marker(root, "sv").exists()
    finally:
        directory.chmod(0o700)
    assert migrate() == ["prompt.sv=standard"]  # tried again at the next update


def test_cli_says_where_the_old_prompt_went(root, capsys):
    server_file(root, "sv").write_text("Egen prompt")
    assert cli.main(["migrate"]) == 0
    output = capsys.readouterr().out
    assert "migrated prompt.sv=standard" in output and str(replaced_prompt_path("sv")) in output
    assert "Egen prompt" not in output


def test_cli_prompt_show_prints_the_prompt_in_force(root, old_standard, capsys):
    server_file(root, "sv").write_text(OLD_STANDARD)
    assert cli.main(["prompt", "show", "sv"]) == 0
    assert capsys.readouterr().out.strip() == standard("sv")
