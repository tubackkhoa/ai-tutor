"""Add a person who may open DORA when AUTH_REQUIRED=true.

    python scripts/create_account.py --id an --name "An"
    python scripts/create_account.py --id an --reset-password
    python scripts/create_account.py --id an --import-existing

The password is asked for, never passed on the command line. Every account has
its own voice and face samples and memories, empty at first. ``--import-existing``
copies the samples and memories collected before accounts existed into this
account; the originals stay as they are. A running server picks up accounts at
once, but must be restarted after an import.
"""

from __future__ import annotations

import argparse
import getpass
import os
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tutor.adapters.access.json_accounts import (
    JsonAccountRepository,
    make_private_dir,
)
from tutor.adapters.identity.json_profile import JsonOwnerProfileRepository
from tutor.application.access import (
    MIN_PASSWORD_CHARS,
    hash_password,
    valid_account_id,
)
from tutor.config import Settings
from tutor.contracts.auth import MAX_PASSWORD_CHARS
from tutor.ports.accounts import Account

MAX_NAME_CHARS = 80


def ask_password() -> str:
    password = getpass.getpass("Mật khẩu (ít nhất 10 ký tự): ")
    if not MIN_PASSWORD_CHARS <= len(password) <= MAX_PASSWORD_CHARS:
        raise ValueError(
            f"Mật khẩu cần từ {MIN_PASSWORD_CHARS} đến {MAX_PASSWORD_CHARS} ký tự."
        )
    if getpass.getpass("Nhập lại mật khẩu: ") != password:
        raise ValueError("Hai lần nhập không giống nhau.")
    return password


def check_import(settings: Settings, account_id: str) -> None:
    """Refuse before anything is written: an import never replaces a person's data."""
    owner_file, memory_file = settings.profile_files(account_id)
    if not settings.memory_db.exists() and not settings.owner_profile.exists():
        raise ValueError("Không có dữ liệu cũ để sao chép.")
    if owner_file.exists() or _count_memories(memory_file):
        raise ValueError(f"Hồ sơ {account_id} đã có dữ liệu nên không sao chép đè lên.")


def import_existing(settings: Settings, account_id: str) -> int:
    """Copy the pre-account data; returns the number of memories copied."""
    check_import(settings, account_id)
    owner_file, memory_file = settings.profile_files(account_id)
    make_private_dir(owner_file.parent)
    if settings.memory_db.exists():
        memory_file.touch(mode=0o600)
        # The backup API includes changes still in the -wal file, which copying
        # the .db file would lose, and it is safe while the server is running.
        with (
            closing(_open_existing(settings.memory_db)) as source,
            closing(sqlite3.connect(memory_file, timeout=5)) as copy,
        ):
            source.backup(copy)
    if settings.owner_profile.exists():
        JsonOwnerProfileRepository(owner_file).save(
            JsonOwnerProfileRepository(settings.owner_profile).load()
        )
    return _count_memories(memory_file)


def _count_memories(path: Path) -> int:
    if not path.exists() or path.stat().st_size == 0:
        return 0
    with closing(_open_existing(path)) as connection:
        found = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'memories'"
        ).fetchone()
        if not found:
            return 0
        return connection.execute("SELECT COUNT(*) FROM memories").fetchone()[0]


def _open_existing(path: Path) -> sqlite3.Connection:
    """Read-only while a server has the database open, so its -wal stays as it is.

    A cleanly closed WAL database has no side files, and SQLite must be allowed to
    create them to read it; the database file itself is not changed.
    """
    in_use = Path(f"{path}-wal").exists() and Path(f"{path}-shm").exists()
    mode = "ro" if in_use else "rw"
    return sqlite3.connect(
        f"{path.resolve().as_uri()}?mode={mode}", uri=True, timeout=5
    )


def _check_user(data_dir: Path) -> None:
    """Files made by root would be unreadable to the user running the server."""
    if data_dir.exists() and data_dir.stat().st_uid != os.geteuid():
        raise ValueError(
            f"Hãy chạy lệnh này bằng tài khoản sở hữu {data_dir} "
            "(ví dụ: sudo -u dora ...)."
        )


def run(args: argparse.Namespace, settings: Settings) -> None:
    if not valid_account_id(args.id):
        raise ValueError(
            "Mã hồ sơ gồm 2 đến 32 ký tự a-z, 0-9, _ hoặc -, và không phải 'default'."
        )
    _check_user(settings.data_dir)
    accounts = JsonAccountRepository(settings.accounts_file)
    known = accounts.get(args.id)
    if known and not (args.reset_password or args.import_existing):
        raise ValueError(
            f"Đã có tài khoản {args.id}. Dùng --reset-password để đổi mật khẩu."
        )
    if not known and args.reset_password:
        raise ValueError(f"Chưa có tài khoản {args.id}.")
    if args.import_existing:
        check_import(settings, args.id)

    if not known or args.reset_password:
        name = " ".join((args.name or (known.name if known else args.id)).split())
        if len(name) > MAX_NAME_CHARS:
            raise ValueError(f"Tên dài quá {MAX_NAME_CHARS} ký tự.")
        accounts.save(Account(args.id, name, hash_password(ask_password())))
        print(f"Đã lưu tài khoản {args.id}.")
    if args.import_existing:
        count = import_existing(settings, args.id)
        print(
            f"Đã sao chép dữ liệu cũ vào {args.id} ({count} ký ức). Bản gốc còn "
            "nguyên. Hãy khởi động lại máy chủ."
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--id", required=True, help="Profile id, e.g. an")
    parser.add_argument("--name", help="Name shown on the page (default: the id)")
    parser.add_argument("--reset-password", action="store_true")
    parser.add_argument("--import-existing", action="store_true")
    args = parser.parse_args(argv)
    try:
        run(args, Settings.from_env())
    except (ValueError, OSError, sqlite3.Error) as exc:
        print(f"Lỗi: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
