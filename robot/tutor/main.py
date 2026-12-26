from __future__ import annotations

import asyncio
import logging
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from datetime import datetime
from zoneinfo import ZoneInfo

from fastapi import FastAPI

from tutor.adapters.identity.json_profile import JsonOwnerProfileRepository
from tutor.adapters.identity.onnx_speaker import OnnxVoiceEmbedder
from tutor.adapters.identity.opencv_faces import OpenCvFaceEmbedder
from tutor.adapters.memory.sqlite import SQLiteMemoryRepository
from tutor.api.http import router as http_router
from tutor.api.identity import router as identity_router
from tutor.api.memory import router as memory_router
from tutor.api.vision import router as vision_router
from tutor.api.ws_turn import router as ws_router
from tutor.application.behavior_orchestrator import BehaviorOrchestrator
from tutor.application.canned_speech import CannedSpeech
from tutor.application.companion import Companion
from tutor.application.conversation_orchestrator import ConversationOrchestrator
from tutor.application.memory_consolidator import MemoryConsolidator
from tutor.application.memory_manager import MemoryManager
from tutor.application.owner_identity import OwnerIdentity
from tutor.application.scene import SceneTracker
from tutor.application.turn_service import TurnService
from tutor.application.vision_orchestrator import (
    MultimodalInputOrchestrator,
    VisionManager,
)
from tutor.config import Settings
from tutor.domain.child_safety import normalize_region
from tutor.domain.name_call import NAME_REPLIES
from tutor.orchestration import ToolAgent, ToolBox
from tutor.orchestration.safety_flow import ChildSafetyFlow
from tutor.ports.providers import ProviderSet
from tutor.runtime.embeddings import build_embedder
from tutor.runtime.model_downloads import ensure_models, required_model_paths
from tutor.runtime.providers import build_local_providers

logger = logging.getLogger(__name__)


def _refresh_quietly(memories: MemoryManager) -> None:
    try:
        count = memories.refresh_embeddings()
    except Exception as exc:  # noqa: BLE001 - searching refreshes the rest later
        logger.warning("Refreshing memory vectors failed: %s", type(exc).__name__)
        return
    if count:
        logger.info("Refreshed the vectors of %d memories", count)


def create_app(
    *,
    settings: Settings | None = None,
    providers: ProviderSet | None = None,
) -> FastAPI:
    app_settings = settings or Settings.from_env()
    app_settings.ensure_runtime_dirs()
    # Injected providers (tests) never trigger network downloads.
    auto_download = providers is None and app_settings.model_auto_download
    app_providers = providers or build_local_providers(app_settings)
    companion_zone = ZoneInfo(app_settings.companion_timezone)
    modal_orchestrator = MultimodalInputOrchestrator(
        visual_context_ttl_seconds=app_settings.visual_context_ttl_seconds,
    )
    safety_region = normalize_region(app_settings.safety_region)
    behavior_orchestrator = BehaviorOrchestrator(
        modal_orchestrator,
        default_language=app_settings.default_language,
        safety_region=safety_region,
    )
    safety_flow = ChildSafetyFlow(
        getattr(app_providers, "safety_llm", None),
        region=safety_region,
        timeout_seconds=app_settings.safety_timeout_seconds,
    )
    vision_manager = VisionManager(
        app_providers.vision,
        modal_orchestrator,
    )
    tool_agent = _build_tool_agent(app_settings, app_providers)
    voices = OnnxVoiceEmbedder(app_settings.speaker_model)
    faces = OpenCvFaceEmbedder(
        app_settings.face_detector_model,
        app_settings.face_model,
        app_settings.expression_model,
    )

    embedder = build_embedder(app_settings)

    # The name replies are synthesized once and played from memory after that.
    speech = CannedSpeech(app_providers.tts, NAME_REPLIES)

    memory_manager = MemoryManager(
        SQLiteMemoryRepository(app_settings.memory_db),
        embedder,
        max_items=app_settings.memory_max_items,
        timezone=companion_zone,
        share_open=app_settings.share_open_memories,
    )
    if embedder.knows_meaning:
        # Off the first turn's path: a few milliseconds for every old memory.
        threading.Thread(
            target=_refresh_quietly, args=(memory_manager,), daemon=True
        ).start()
    memory_consolidator = MemoryConsolidator(
        memory_manager,
        getattr(app_providers, "memory_llm", None),
        reflect_every=app_settings.memory_reflect_every,
        episode_ttl_days=app_settings.memory_episode_ttl_days,
        timeout_seconds=app_settings.llm_timeout_seconds,
    )
    owner_identity = (
        OwnerIdentity(
            JsonOwnerProfileRepository(app_settings.owner_profile), voices, faces
        )
        if app_settings.owner_recognition
        else None
    )
    scene = SceneTracker(owner_identity)
    conversation = ConversationOrchestrator(
        llm=app_providers.llm,
        vision=app_providers.vision,
        memory=memory_manager,
        history_limit=app_settings.history_limit,
        consolidator=memory_consolidator,
        tool_agent=tool_agent,
        today=lambda: datetime.now(companion_zone).date(),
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
        safety_flow=safety_flow,
        transcript_min_confidence=(
            {
                "en": app_settings.stt_min_confidence_en,
                "vi": app_settings.stt_min_confidence_vi,
            }
            if app_settings.transcript_gate
            else None
        ),
        scene=scene,
        owner_only=app_settings.owner_only,
        speech=speech,
        reply_during_safety=app_settings.reply_during_safety,
        reply_before_commit=app_settings.reply_before_commit,
    )
    companion = Companion(
        owner_identity=owner_identity,
        scene=scene,
        memory_manager=memory_manager,
        memory_consolidator=memory_consolidator,
        conversation=conversation,
        turn_service=turn_service,
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        if auto_download:
            # Before warmup, so a fresh checkout loads its models on first start.
            await asyncio.to_thread(ensure_models, required_model_paths(app_settings))
        await app_providers.warmup()
        # Compile the LangGraph safety flow before the first turn.
        await asyncio.to_thread(safety_flow.warmup)
        await speech.warmup()
        # MCP servers start in the background; tools appear once discovered.
        tools_start = (
            asyncio.create_task(_start_tools(tool_agent)) if tool_agent else None
        )
        try:
            yield
        finally:
            if tools_start is not None:
                tools_start.cancel()
                with suppress(asyncio.CancelledError):
                    await tools_start
            await memory_consolidator.aclose()
            await app_providers.close()

    app = FastAPI(title="DORA", lifespan=lifespan)
    app.state.settings = app_settings
    app.state.providers = app_providers
    app.state.companion = companion
    # Shortcuts for tests and scripts. Routes use api.session.companion.
    app.state.memory_manager = memory_manager
    app.state.memory_consolidator = memory_consolidator
    app.state.behavior_orchestrator = behavior_orchestrator
    app.state.vision_manager = vision_manager
    app.state.conversation_orchestrator = conversation
    app.state.turn_service = turn_service
    app.state.owner_identity = owner_identity
    app.state.scene = scene
    app.state.tool_agent = tool_agent
    app.state.safety_flow = safety_flow

    app.include_router(http_router)
    app.include_router(memory_router)
    app.include_router(identity_router)
    app.include_router(vision_router)
    app.include_router(ws_router)
    return app


def _build_tool_agent(settings: Settings, providers: ProviderSet) -> ToolAgent | None:
    clients = list(getattr(providers, "tools", None) or [])
    llm = providers.llm
    if not clients or not settings.tool_workflows:
        return None
    if not hasattr(llm, "stream_with_tools"):
        logger.warning("The configured LLM cannot call tools; workflows are off.")
        return None
    return ToolAgent(
        llm,  # type: ignore[arg-type] - checked above
        ToolBox(clients, timeout_seconds=settings.tool_timeout_seconds),
        workflow_names=settings.tool_workflows,
        search_tool=settings.web_search_tool,
        max_rounds=settings.tool_max_rounds,
        workflow_timeout_seconds=settings.tool_timeout_seconds + 2,
    )


async def _start_tools(agent: ToolAgent) -> None:
    try:
        await agent.start()
    except asyncio.CancelledError:
        raise
    except Exception:
        logger.exception("Voice-agent tools failed to start")
