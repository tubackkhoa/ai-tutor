from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from tutor.adapters.memory.hashing import HashingEmbeddingProvider
from tutor.adapters.memory.sqlite import SQLiteMemoryRepository
from tutor.api.http import router as http_router
from tutor.api.memory import router as memory_router
from tutor.api.vision import router as vision_router
from tutor.api.ws_turn import router as ws_router
from tutor.application.behavior_orchestrator import BehaviorOrchestrator
from tutor.application.conversation_orchestrator import ConversationOrchestrator
from tutor.application.memory_consolidator import MemoryConsolidator
from tutor.application.memory_manager import MemoryManager
from tutor.application.turn_service import TurnService
from tutor.application.vision_orchestrator import (
    MultimodalInputOrchestrator,
    VisionManager,
)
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
    memory_manager = MemoryManager(
        SQLiteMemoryRepository(app_settings.memory_db),
        HashingEmbeddingProvider(),
        max_items=app_settings.memory_max_items,
    )
    memory_consolidator = MemoryConsolidator(
        memory_manager,
        getattr(app_providers, "memory_llm", None),
        reflect_every=app_settings.memory_reflect_every,
        episode_ttl_days=app_settings.memory_episode_ttl_days,
        timeout_seconds=app_settings.llm_timeout_seconds,
    )
    modal_orchestrator = MultimodalInputOrchestrator(
        visual_context_ttl_seconds=app_settings.visual_context_ttl_seconds,
    )
    behavior_orchestrator = BehaviorOrchestrator(
        modal_orchestrator,
        default_language=app_settings.default_language,
    )
    vision_manager = VisionManager(
        app_providers.vision,
        modal_orchestrator,
    )
    conversation = ConversationOrchestrator(
        llm=app_providers.llm,
        vision=app_providers.vision,
        memory=memory_manager,
        history_limit=app_settings.history_limit,
        consolidator=memory_consolidator,
    )
    turn_service = TurnService(
        audio=app_providers.audio,
        stt=app_providers.stt,
        tts=app_providers.tts,
        conversation=conversation,
        behavior_orchestrator=behavior_orchestrator,
        visual_request_timeout_seconds=app_settings.vision_request_timeout_seconds,
        max_attachment_bytes=app_settings.max_attachment_bytes,
        model_visual_requests=app_settings.model_visual_requests,
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        await app_providers.warmup()
        try:
            yield
        finally:
            await memory_consolidator.aclose()
            await app_providers.close()

    app = FastAPI(title="Local AI Companion", lifespan=lifespan)
    app.state.settings = app_settings
    app.state.providers = app_providers
    app.state.memory_manager = memory_manager
    app.state.memory_consolidator = memory_consolidator
    app.state.behavior_orchestrator = behavior_orchestrator
    app.state.vision_manager = vision_manager
    app.state.conversation_orchestrator = conversation
    app.state.turn_service = turn_service

    app.mount(
        "/static",
        StaticFiles(directory=app_settings.static_dir),
        name="static",
    )
    app.include_router(http_router)
    app.include_router(memory_router)
    app.include_router(vision_router)
    app.include_router(ws_router)
    return app


app = create_app()
