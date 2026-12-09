from pathlib import Path

from fastapi.testclient import TestClient

from tests.fakes import FakeProviders
from tutor.config import Settings
from tutor.main import create_app


def test_static_shell_and_modules_are_served(tmp_path: Path) -> None:
    settings = Settings.from_env(
        root=Path(__file__).parents[2],
        env={
            "VOICE_AUDIO": str(tmp_path / "voice.wav"),
            "MEMORY_DB": str(tmp_path / "memory.db"),
        },
    )
    app = create_app(settings=settings, providers=FakeProviders())

    with TestClient(app) as client:
        home = client.get("/")
        css = client.get("/static/css/app.css")
        js = client.get("/static/js/main.js")

    assert home.status_code == 200
    assert "/static/css/app.css" in home.text
    assert "/static/js/main.js" in home.text
    assert 'id="behaviorBadge"' in home.text
    assert css.status_code == 200
    assert js.status_code == 200
