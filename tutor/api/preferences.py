"""Choices of a grown-up for the signed-in profile. Nothing said to DORA gets here."""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends, HTTPException, Request

from tutor.api.grown_up import grown_up_only
from tutor.api.session import services
from tutor.contracts.preferences import PreferencesPayload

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
    preferences = services(request).preferences
    try:
        await asyncio.to_thread(preferences.choose_age_group, payload.age_group)
    except OSError as exc:
        raise HTTPException(status_code=500, detail="Không lưu được lựa chọn.") from exc
    return payload
