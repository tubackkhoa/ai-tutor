from dataclasses import replace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tests.fakes import FakeProviders
from tutor.config import Settings
from tutor.main import create_app


def _app(tmp_path: Path, *, test_controls: bool):
    settings = Settings.from_env(
        root=Path(__file__).parents[2],
        env={"MEMORY_DB": str(tmp_path / "m.db"), "DATA_DIR": str(tmp_path)},
    )
    static = tmp_path / "static"
    for name in ("admin.html", "js/admin/a.js", "audio/sim/a.wav", "js/main.js"):
        (static / name).parent.mkdir(parents=True, exist_ok=True)
        (static / name).write_text("x")
    settings = replace(settings, test_controls=test_controls, static_dir=static)
    return create_app(settings=settings, providers=FakeProviders())


@pytest.mark.parametrize("on", [True, False])
def test_the_test_page_exists_only_with_test_controls(tmp_path: Path, on: bool) -> None:
    client = TestClient(_app(tmp_path, test_controls=on))
    expected = 200 if on else 404
    for path in (
        "/admin",
        "/api/admin/turns",
        "/api/admin/status",
        "/static/admin.html",
        "/static/js/admin/a.js",
        "/static/js/%2e%2e/admin.html",
        "/static/audio/sim/a.wav",
    ):
        assert client.get(path).status_code == expected, path
    assert client.get("/static/js/main.js").status_code == 200


def test_turn_log_is_newest_first_and_clears(tmp_path: Path) -> None:
    app = _app(tmp_path, test_controls=True)
    with TestClient(app) as client:
        for text in ("DORA ơi", "Hôm nay mình đi bơi"):
            with client.websocket_connect("/ws/turn") as socket:
                socket.send_json({"type": "config", "input_mode": "text", "text": text})
                while "tts_done" not in (socket.receive().get("text") or ""):
                    pass
        items = client.get("/api/admin/turns").json()["items"]
        assert [item["decision"] for item in items] == ["replied", "name_only"]
        assert "bơi" not in str(items)
        assert client.delete("/api/admin/turns").status_code == 204
        assert client.get("/api/admin/turns").json()["items"] == []
