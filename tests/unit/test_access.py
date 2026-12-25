from __future__ import annotations

import asyncio
import base64
import json
import stat
from pathlib import Path

import pytest

from tutor.adapters.access.json_accounts import (
    JsonAccountRepository,
    load_or_create_session_key,
)
from tutor.application.access import (
    AccessControl,
    LoginLimiter,
    Sessions,
    TooManyAttemptsError,
    WrongLoginError,
    hash_password,
    valid_account_id,
    verify_password,
)
from tutor.ports.accounts import Account

KEY = b"k" * 32
PASSWORD = "mat-khau-thu-1"


class _Clock:
    now = 1_000_000.0

    def __call__(self) -> float:
        return self.now


class _Accounts:
    def __init__(self, *accounts: Account) -> None:
        self.items = {account.id: account for account in accounts}

    def get(self, account_id: str) -> Account | None:
        return self.items.get(account_id)

    def save(self, account: Account) -> None:
        self.items[account.id] = account


def test_session_round_trip_and_expiry() -> None:
    clock = _Clock()
    sessions = Sessions(KEY, days=1, clock=clock)
    token = sessions.issue("an", "stamp")

    session = sessions.read(token)
    assert session is not None
    assert (session.profile_id, session.stamp) == ("an", "stamp")
    clock.now += 86_399
    assert sessions.read(token) is not None
    clock.now += 1
    assert sessions.read(token) is None
    clock.now -= 2 * 86_400
    assert sessions.read(token) is None


def test_session_rejects_any_changed_character_and_another_key() -> None:
    sessions = Sessions(KEY)
    token = sessions.issue("an", "stamp")
    for index in range(len(token)):
        other = "A" if token[index] != "A" else "B"
        assert sessions.read(token[:index] + other + token[index + 1 :]) is None
    assert Sessions(b"x" * 32).read(token) is None
    with pytest.raises(ValueError):
        Sessions(b"")


@pytest.mark.parametrize(
    "token", [None, "", ".", "a.b", "é.é", "a.b.c", "\udce9.x", "e30."]
)
def test_session_rejects_junk(token: str | None) -> None:
    assert Sessions(KEY).read(token) is None


def test_session_with_a_signed_but_odd_body_is_refused() -> None:
    sessions = Sessions(KEY)
    for data in (b"[]", b"{}", b"1", b'{"p":"an","v":"s","n":"x","iat":"soon"}'):
        body = base64.urlsafe_b64encode(data).rstrip(b"=").decode()
        assert sessions.read(f"{body}.{sessions._sign(body)}") is None


def test_logout_ends_only_that_session() -> None:
    sessions = Sessions(KEY)
    first, second = sessions.issue("an", "s"), sessions.issue("an", "s")
    sessions.revoke(sessions.read(first))
    assert sessions.read(first) is None
    assert sessions.read(second) is not None


def test_password_hash_is_salted_and_checked() -> None:
    stored = hash_password(PASSWORD)
    assert PASSWORD not in stored
    assert stored != hash_password(PASSWORD)
    assert verify_password(PASSWORD, stored)
    assert not verify_password(PASSWORD + "x", stored)
    for damaged in ("", "scrypt$$", "scrypt$zz$zz", "plain$00$00", "a$b"):
        assert not verify_password(PASSWORD, damaged)
    # The same Vietnamese letters from two keyboards: composed and decomposed.
    assert verify_password(
        "ma\u0302\u0323t kha\u0302\u0309u", hash_password("mật khẩu")
    )


def test_account_ids_cannot_leave_the_profiles_folder_or_claim_default() -> None:
    assert valid_account_id("cpo") and valid_account_id("an_01-b")
    for bad in ("", "a", "default", "An", "../x", "a/b", "an\n", "ạn", "x" * 33):
        assert not valid_account_id(bad)


def test_limiter_counts_per_client_and_for_the_whole_server() -> None:
    clock = _Clock()
    limiter = LoginLimiter(clock=clock)
    for _ in range(5):
        limiter.admit(("ip", "an"))
    with pytest.raises(TooManyAttemptsError) as refused:
        limiter.admit(("ip", "an"))
    assert refused.value.retry_after == 300
    limiter.admit(("ip", "binh"))
    limiter.admit(("other", "an"))
    clock.now += 300
    limiter.admit(("ip", "an"))

    clock.now += 300
    for number in range(30):
        limiter.admit((f"ip{number}", "an"))
    with pytest.raises(TooManyAttemptsError):
        limiter.admit(("new", "binh"))


def test_login_refuses_unknown_and_wrong_alike_and_forgives_success() -> None:
    accounts = _Accounts(Account("an", "An", hash_password(PASSWORD)))
    access = AccessControl(accounts, Sessions(KEY))

    async def scenario() -> None:
        for profile, password in (
            ("an", "sai-mat-khau"),
            ("binh", PASSWORD),
            ("../an", PASSWORD),
        ):
            with pytest.raises(WrongLoginError):
                await access.login(profile, password, client="ip")
        for _ in range(8):
            token = await access.login("an", PASSWORD, client="ip")
        assert access.account_for(token).id == "an"

        # Parallel guesses are counted when admitted, not when checked.
        results = await asyncio.gather(
            *(access.login("an", "sai", client="ip2") for _ in range(9)),
            return_exceptions=True,
        )
        kinds = [type(result) for result in results]
        assert kinds.count(WrongLoginError) == 5
        assert kinds.count(TooManyAttemptsError) == 4
        with pytest.raises(TooManyAttemptsError):
            await access.login("an", PASSWORD, client="ip2")

    asyncio.run(scenario())


def test_unknown_profile_still_checks_a_password(monkeypatch) -> None:
    checked: list[str] = []
    monkeypatch.setattr(
        "tutor.application.access.verify_password",
        lambda password, stored: checked.append(stored) or True,
    )
    access = AccessControl(_Accounts(), Sessions(KEY))
    with pytest.raises(WrongLoginError):
        asyncio.run(access.login("an", PASSWORD, client="ip"))
    assert len(checked) == 1 and checked[0].startswith("scrypt$")


def test_session_ends_with_the_account_or_its_password() -> None:
    accounts = _Accounts(Account("an", "An", hash_password(PASSWORD)))
    access = AccessControl(accounts, Sessions(KEY))
    token = asyncio.run(access.login("an", PASSWORD, client="ip"))

    accounts.save(Account("an", "An Mới", accounts.get("an").password_hash))
    assert access.account_for(token).name == "An Mới"
    accounts.save(Account("an", "An", hash_password(PASSWORD)))
    assert access.account_for(token) is None
    accounts.items.clear()
    assert access.account_for(token) is None


def test_accounts_file_is_private_live_and_fails_closed(tmp_path: Path) -> None:
    path = tmp_path / "data" / "accounts.json"
    repository, reader = JsonAccountRepository(path), JsonAccountRepository(path)
    assert reader.get("an") is None
    repository.save(Account("an", "Ân", "hash-1"))
    repository.save(Account("binh", "Bình", "hash-2"))
    assert reader.get("an") == Account("an", "Ân", "hash-1")
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert [item.name for item in path.parent.iterdir()] == ["accounts.json"]
    assert "hash-1" not in repr(reader.get("an"))

    for damaged in ("{", "[]", json.dumps({"accounts": {"an": {}}})):
        path.write_text(damaged)
        assert reader.get("an") is None
        with pytest.raises(ValueError):
            repository.save(Account("cuc", "Cúc", "hash-3"))
        assert path.read_text() == damaged
    path.unlink()
    assert reader.get("an") is None


def test_session_key_is_created_once_and_private(tmp_path: Path) -> None:
    path = tmp_path / "data" / "session.key"
    key = load_or_create_session_key(path)
    assert len(key) == 32
    assert load_or_create_session_key(path) == key
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert [item.name for item in path.parent.iterdir()] == ["session.key"]
    path.write_bytes(b"short")
    with pytest.raises(ValueError):
        load_or_create_session_key(path)
