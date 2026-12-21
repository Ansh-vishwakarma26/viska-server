"""The server never stores or logs audio or transcripts."""
from __future__ import annotations

import io
import json
import logging
import shutil
import subprocess
import tempfile
import time
import wave
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from viska_server.app import create_app
from viska_server.config import Settings
from viska_server.diarize import Turn
from viska_server.proofread.base import Provider
from viska_server.scheduler import Scheduler

TOKEN = "p" * 40
HEADERS = {"Authorization": f"Bearer {TOKEN}"}
SPOKEN = "Kvittrande koltrastar i Skellefteå"
PROMPT = "Hemlig egen prompt om Norrsken AB"
# Recognisable samples: any copy of the recording on disk contains this run of bytes.
PCM = np.random.default_rng(7).integers(-3000, 3000, 3 * 16000, dtype="<i2").tobytes()
MARKS = (SPOKEN.encode(), PROMPT.encode(), PCM[1000:1064])


class Engine:
    compute_type = "int8"
    error: Exception | None = None

    def __init__(self, *_args):
        self.on_meeting = lambda: None

    def transcribe(self, _audio, _language, _initial_prompt="", _vad_filter=True):
        if Engine.error:
            raise Engine.error
        return SPOKEN

    def transcribe_segments(self, audio, _language):
        self.on_meeting()
        if Engine.error:
            raise Engine.error
        return [(0.0, len(audio) / 16000, SPOKEN)]

    def park(self):
        pass

    def restore(self):
        pass

    def unload(self):
        pass


class Echo(Provider):
    def __init__(self):
        super().__init__("echo", 8.0)

    def request(self, messages, timeout=None):
        return SPOKEN


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("VISKA_SERVER_ROOT", str(tmp_path / "root"))
    scratch = tmp_path / "tmp"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    monkeypatch.setattr("viska_server.app.installed", lambda _key: True)
    monkeypatch.setattr("viska_server.scheduler.installed", lambda _key: True)
    monkeypatch.setattr("viska_server.app.run_diarize", lambda *_args, **_kwargs: [Turn(0, 3, 1)])
    monkeypatch.setattr(Engine, "error", None)
    return tmp_path


@pytest.fixture
def uploads(monkeypatch):
    """Every temporary file the server opens for a meeting upload."""
    opened = []
    original = tempfile.TemporaryFile

    def record(*args, **kwargs):
        handle = original(*args, **kwargs)
        if kwargs.get("prefix") == "upload-":
            opened.append(handle)
        return handle

    monkeypatch.setattr(tempfile, "TemporaryFile", record)
    return opened


def settings(**meetings) -> Settings:
    return Settings(token=TOKEN, languages={"sv": "kb-whisper-medium-ct2"}, meetings=Settings().meetings | meetings)


def application(config: Settings | None = None):
    config = config or settings()
    engine = Engine()
    scheduler = Scheduler(config, factory=lambda *_args: engine)
    return create_app(config, scheduler, Echo(), control_socket=False), engine


def wav() -> bytes:
    output = io.BytesIO()
    with wave.open(output, "wb") as stream:
        stream.setframerate(16000)
        stream.setsampwidth(2)
        stream.setnchannels(1)
        stream.writeframes(PCM)
    return output.getvalue()


def finished(client, identifier):
    for _ in range(500):
        result = client.get(f"/v1/meetings/{identifier}", headers=HEADERS).json()
        if result["status"] in ("done", "error", "cancelled"):
            return result
        time.sleep(0.02)
    pytest.fail("meeting did not complete")


def meeting(client, content: bytes):
    response = client.post("/v1/meetings", headers=HEADERS, params={"language": "sv"}, content=content)
    assert response.status_code == 202, response.text
    return finished(client, response.json()["id"])


def dictate(client):
    with client.websocket_connect("/v1/dictate", headers=HEADERS) as ws:
        ws.send_json({"type": "start", "lang": "sv", "proofread": "intuitive", "prompt": PROMPT})
        assert ws.receive_json()["type"] == "ready"
        ws.send_bytes(PCM)
        ws.send_json({"type": "end"})
        return ws.receive_json()


def stored(directory) -> list[str]:
    return [str(path) for path in directory.rglob("*") if path.is_file() and any(mark in path.read_bytes() for mark in MARKS)]


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_nothing_of_a_dictation_or_a_meeting_is_stored_or_logged(root, monkeypatch, caplog):
    meeting_dir = root / "root/var/lib/viska-server/meetings"
    listed = []

    def no_spooling(_file):
        raise AssertionError("an upload was written to disk")

    monkeypatch.setattr(tempfile.SpooledTemporaryFile, "rollover", no_spooling)
    app, engine = application()
    engine.on_meeting = lambda: listed.append(list(meeting_dir.iterdir()))
    with caplog.at_level(logging.DEBUG), TestClient(app) as client:
        assert dictate(client)["text"] == SPOKEN
        large = wav() + bytes(2 * 1048576)  # past Starlette's 1 MiB spool limit
        response = client.post("/v1/audio/transcriptions", headers=HEADERS, files={"file": ("a.wav", large)}, data={"proofread": "intuitive"})
        assert response.json()["text"] == SPOKEN
        assert meeting(client, wav())["result"]["segments"][0]["text"] == SPOKEN
        assert listed == [[]]  # the upload has no name while it is being processed
    # The result is still in memory here; neither disk nor log holds any of it.
    assert stored(root) == []
    assert list(meeting_dir.iterdir()) == []
    assert SPOKEN not in caplog.text and PROMPT not in caplog.text


def test_error_messages_that_quote_the_dictation_are_not_logged(root, monkeypatch, caplog):
    Engine.error = RuntimeError(f"could not decode: {SPOKEN}")
    monkeypatch.setattr("viska_server.app.shutil.which", lambda _name: "/usr/bin/ffmpeg")
    monkeypatch.setattr("viska_server.app.decode_audio", lambda *_args: np.zeros(16000, dtype=np.float32))
    app, _engine = application()
    with caplog.at_level(logging.DEBUG), TestClient(app) as client:
        assert dictate(client)["code"] == "internal"
        response = client.post("/v1/audio/transcriptions", headers=HEADERS, files={"file": ("a.wav", wav())})
        assert (response.status_code, response.json()) == (500, {"error": "internal"})
    assert "dictate_failed type=RuntimeError" in caplog.text
    assert "transcription_failed type=RuntimeError" in caplog.text
    assert SPOKEN not in caplog.text


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_a_failed_meeting_logs_no_message(root, caplog):
    Engine.error = RuntimeError(f"could not decode: {SPOKEN}")
    app, _engine = application()
    with caplog.at_level(logging.DEBUG), TestClient(app) as client:
        assert meeting(client, wav())["error"] == "internal"
    assert "meeting_failed" in caplog.text and "type=RuntimeError" in caplog.text
    assert SPOKEN not in caplog.text


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_an_m4a_with_its_index_last_is_decoded(root):
    source = root / "source.m4a"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=duration=30", "-c:a", "aac", str(source)], check=True)
    data = source.read_bytes()
    assert data.index(b"moov") > data.index(b"mdat")  # a pipe could not be decoded
    app, _engine = application()
    with TestClient(app) as client:
        result = meeting(client, data)
    assert result["status"] == "done", result
    assert result["result"]["duration"] == pytest.approx(30, abs=0.5)


def test_every_way_out_closes_the_upload(root, monkeypatch, uploads):
    monkeypatch.setattr("viska_server.app.shutil.which", lambda _name: "/usr/bin/ffmpeg")
    app, _engine = application(settings(max_upload_mb=1))
    with TestClient(app) as client:
        assert client.post("/v1/meetings", headers=HEADERS, content=b"x" * 1048577, params={}).status_code == 413

        def chunks():  # no content-length: the limit is hit while streaming
            yield b"x" * 700000
            yield b"x" * 700000

        assert client.post("/v1/meetings", headers=HEADERS, content=chunks()).status_code == 413
        assert client.post("/v1/meetings", headers=HEADERS, content=b"").status_code == 400
        finished(client, client.post("/v1/meetings", headers=HEADERS, content=b"not audio").json()["id"])
    assert len(uploads) == 3  # the first request is refused before a file is opened
    assert all(handle.closed for handle in uploads)


def test_uploads_left_by_an_earlier_release_are_removed_at_start(root):
    meeting_dir = root / "root/var/lib/viska-server/meetings"
    meeting_dir.mkdir(parents=True)
    (meeting_dir / "upload-abc123").write_bytes(PCM)
    (meeting_dir / "notes").write_text("not ours")
    app, _engine = application()
    with TestClient(app):
        assert [path.name for path in meeting_dir.iterdir()] == ["notes"]


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_a_finished_result_is_gone_after_ten_minutes(root, monkeypatch):
    later = [0.0]
    monkeypatch.setattr("viska_server.app.time", SimpleNamespace(monotonic=lambda: time.monotonic() + later[0]))
    app, _engine = application()
    with TestClient(app) as client:
        response = client.post("/v1/meetings", headers=HEADERS, content=wav())
        url = f"/v1/meetings/{response.json()['id']}"
        assert finished(client, response.json()["id"])["status"] == "done"
        later[0] = 500
        assert client.get(url, headers=HEADERS).status_code == 200
        later[0] = 600
        answer = client.get(url, headers=HEADERS)
        assert answer.status_code == 404 and SPOKEN not in json.dumps(answer.json())


def test_uvicorn_log_lines_never_contain_the_token():
    import logging

    from viska_server.app import _mask_token

    record = logging.LogRecord(
        "uvicorn.error", logging.INFO, __file__, 1, '%s - "WebSocket %s" [accepted]',
        ("127.0.0.1:5", "/v1/dictate?token=secret-value&x=1"), None,
    )
    assert _mask_token.filter(record)
    assert record.getMessage() == '127.0.0.1:5 - "WebSocket /v1/dictate?token=***&x=1" [accepted]'
    plain = logging.LogRecord("uvicorn.error", logging.INFO, __file__, 1, "Started %s", ("ok",), None)
    assert _mask_token.filter(plain) and plain.getMessage() == "Started ok"


def test_upload_with_the_index_at_the_end_is_decoded(tmp_path):
    import shutil
    import subprocess

    from viska_server.app import decode_audio

    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg is not installed")
    path = tmp_path / "tone.m4a"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=duration=2", "-c:a", "aac", str(path)], check=True)
    assert path.read_bytes().rfind(b"moov") > path.read_bytes().find(b"mdat")
    assert abs(len(decode_audio(path.read_bytes())) / 16000 - 2) < 0.2
    with pytest.raises(ValueError):
        decode_audio(b"not audio")
