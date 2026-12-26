"""Choices of a grown-up for the signed-in profile. Nothing said to DORA gets here."""

from __future__ import annotations

import asyncio
from dataclasses import asdict

from fastapi import APIRouter, Depends, HTTPException, Request

from tutor.api.grown_up import grown_up_only
from tutor.api.session import services
from tutor.application.settings_history import Setting
from tutor.contracts.preferences import (
    PreferencesPayload,
    SettingChangeItem,
    SettingsHistoryResponse,
)

router = APIRouter(prefix="/api/preferences")


@router.get("", response_model=PreferencesPayload)
async def read_preferences(request: Request) -> PreferencesPayload:
    preferences = services(request).preferences
    age_group = await asyncio.to_thread(lambda: preferences.age_group)
    return PreferencesPayload(age_group=age_group)


@router.put(
    "", response_model=PreferencesPayload, dependencies=[Depends(grown_up_only)]
)
async def save_preferences(
    payload: PreferencesPayload, request: Request
) -> PreferencesPayload:
    profile = services(request)

    def save() -> None:
        before = profile.preferences.choose_age_group(payload.age_group)
        if before is not payload.age_group:
            profile.settings_history.record(
                Setting.AGE_GROUP, before.value, payload.age_group.value
            )

    try:
        await asyncio.to_thread(save)
    except OSError as exc:
        raise HTTPException(status_code=500, detail="Không lưu được lựa chọn.") from exc
    return payload


@router.get(
    "/history",
    response_model=SettingsHistoryResponse,
    dependencies=[Depends(grown_up_only)],
)
async def settings_history(request: Request) -> SettingsHistoryResponse:
    changes = await asyncio.to_thread(services(request).settings_history.newest_first)
    return SettingsHistoryResponse(
        items=[SettingChangeItem(**asdict(change)) for change in changes]
    )
