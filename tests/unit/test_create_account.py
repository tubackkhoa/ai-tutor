from __future__ import annotations

import shutil
import sqlite3
import stat
from contextlib import closing
from pathlib import Path

import pytest

from scripts import create_account
from tutor.adapters.access.json_accounts import JsonAccountRepository
from tutor.adapters.identity.json_profile import JsonOwnerProfileRepository
from tutor.adapters.memory.hashing import HashingEmbeddingProvider
from tutor.adapters.memory.sqlite import SQLiteMemoryRepository
from tutor.application.access import verify_password
from tutor.application.memory_manager import MemoryManager
from tutor.config import Settings
from tutor.ports.identity import OwnerProfile

PASSWORD = "mat-khau-thu-1"


@pytest.fixture
def settings(tmp_path: Path, monkeypatch) -> Settings:
    data = tmp_path / "data"
    data.mkdir()
    made = Settings.from_env(root=tmp_path, env={"DATA_DIR": str(data)})
    monkeypatch.setattr(create_account.Settings, "from_env", lambda: made)
    _answers(monkeypatch, PASSWORD, PASSWORD)
    return made


def _answers(monkeypatch, *answers: str) -> None:
    left = list(answers)
    monkeypatch.setattr(create_account.getpass, "getpass", lambda _: left.pop(0))


def _memories(path: Path) -> MemoryManager:
    return MemoryManager(SQLiteMemoryRepository(path), HashingEmbeddingProvider())


def _contents(folder: Path) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in folder.iterdir() if path.is_file()}


def test_creates_an_account_without_showing_the_password(
    settings: Settings, capsys
) -> None:
    assert create_account.main(["--id", "an", "--name", "An  Nhiên"]) == 0
    account = JsonAccountRepository(settings.accounts_file).get("an")
    assert account.name == "An Nhiên"
    assert verify_password(PASSWORD, account.password_hash)
    output = capsys.readouterr()
    assert PASSWORD not in output.out + output.err
    assert PASSWORD not in settings.accounts_file.read_text()


@pytest.mark.parametrize("answers", [("ngan",), (PASSWORD, PASSWORD + "x")])
def test_refuses_short_or_mistyped_passwords(
    settings: Settings, monkeypatch, answers
) -> None:
    _answers(monkeypatch, *answers)
    assert create_account.main(["--id", "an"]) == 1
    assert not settings.accounts_file.exists()


@pytest.mark.parametrize("account_id", ["default", "../x", "A", "Ân"])
def test_refuses_bad_ids(settings: Settings, account_id: str) -> None:
    assert create_account.main(["--id", account_id]) == 1
    assert not settings.accounts_file.exists()


def test_existing_account_changes_only_on_request(
    settings: Settings, monkeypatch
) -> None:
    assert create_account.main(["--id", "an", "--reset-password"]) == 1
    assert create_account.main(["--id", "an", "--name", "An"]) == 0
    before = settings.accounts_file.read_text()
    assert create_account.main(["--id", "an"]) == 1
    assert settings.accounts_file.read_text() == before

    _answers(monkeypatch, "mat-khau-moi-2", "mat-khau-moi-2")
    assert create_account.main(["--id", "an", "--reset-password"]) == 0
    account = JsonAccountRepository(settings.accounts_file).get("an")
    assert account.name == "An"
    assert verify_password("mat-khau-moi-2", account.password_hash)


def test_import_copies_unflushed_wal_data_and_leaves_the_original(
    settings: Settings,
) -> None:
    _memories(settings.memory_db).remember("Mình thích cá heo", kind="preference")
    JsonOwnerProfileRepository(settings.owner_profile).save(
        OwnerProfile(voices=((1.0, 0.0),), faces=((0.0, 1.0),))
    )
    with closing(sqlite3.connect(settings.memory_db)) as server:
        # As with a running server: the newest change is only in the -wal file.
        server.execute("PRAGMA wal_autocheckpoint=0")
        server.execute("UPDATE memories SET text = 'Mình thích cá voi'")
        server.commit()
        assert Path(f"{settings.memory_db}-wal").stat().st_size > 0
        before = _contents(settings.data_dir)
        assert create_account.main(["--id", "an", "--import-existing"]) == 0
        after = _contents(settings.data_dir)
        for name in (settings.memory_db.name, f"{settings.memory_db.name}-wal"):
            assert after[name] == before[name]

    owner_file, memory_file = settings.profile_files("an")
    assert [memory.text for memory in _memories(memory_file).list()] == [
        "Mình thích cá voi"
    ]
    assert JsonOwnerProfileRepository(owner_file).load().voices == ((1.0, 0.0),)
    assert settings.owner_profile.exists()
    for file in (owner_file, memory_file):
        assert stat.S_IMODE(file.stat().st_mode) == 0o600
    assert stat.S_IMODE(owner_file.parent.stat().st_mode) == 0o700


def test_import_works_for_a_cleanly_closed_database_and_a_later_request(
    settings: Settings, tmp_path: Path
) -> None:
    assert create_account.main(["--id", "an", "--import-existing"]) == 1
    assert not settings.accounts_file.exists()
    # A server that stopped cleanly leaves a WAL-mode file with no side files.
    staged = tmp_path / "staged.db"
    _memories(staged).remember("Mình thích cá heo", kind="preference")
    with closing(sqlite3.connect(staged)) as server:
        server.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    shutil.copyfile(staged, settings.memory_db)
    before = settings.memory_db.read_bytes()
    assert create_account.main(["--id", "an"]) == 0
    # The server may already have opened this profile's empty database.
    _, memory_file = settings.profile_files("an")
    assert _memories(memory_file).list() == []

    assert create_account.main(["--id", "an", "--import-existing"]) == 0
    assert len(_memories(memory_file).list()) == 1
    assert settings.memory_db.read_bytes() == before
    assert len(_memories(settings.memory_db).list()) == 1


def test_import_never_overwrites_a_profile_with_data(settings: Settings) -> None:
    _memories(settings.memory_db).remember("Mình thích cá heo", kind="preference")
    _, memory_file = settings.profile_files("an")
    _memories(memory_file).remember("Mình thích vẽ mây", kind="preference")
    assert create_account.main(["--id", "an", "--import-existing"]) == 1
    assert [memory.text for memory in _memories(memory_file).list()] == [
        "Mình thích vẽ mây"
    ]
    assert not settings.accounts_file.exists()
