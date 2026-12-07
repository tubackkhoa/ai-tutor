from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from tutor.api.http import router as http_router
from tutor.api.ws_turn import router as ws_router
from tutor.application.turn_service import TurnService
from tutor.config import Settings
from tutor.ports.providers import ProviderSet
from tutor.runtime.providers import build_local_providers


def create_app(
    *,
    settings: Settings | None = None,
    providers: ProviderSet | None = None,
) -> FastAPI:
    app_settings = settings or Settings.from_env()
    app_settings.ensure_runtime_dirs()
    app_providers = providers or build_local_providers(app_settings)
    turn_service = TurnService(
        audio=app_providers.audio,
        stt=app_providers.stt,
        llm=app_providers.llm,
        tts=app_providers.tts,
        history_limit=app_settings.history_limit,
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        await app_providers.warmup()
        try:
            yield
        finally:
            await app_providers.close()

    app = FastAPI(title="Local AI English Tutor", lifespan=lifespan)
    app.state.settings = app_settings
    app.state.providers = app_providers
    app.state.turn_service = turn_service

    app.mount(
        "/static",
        StaticFiles(directory=app_settings.static_dir),
        name="static",
    )
    app.include_router(http_router)
    app.include_router(ws_router)
    return app


app = create_app()
