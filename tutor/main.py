from __future__ import annotations

import asyncio
import logging
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from datetime import datetime
from functools import partial
from pathlib import Path
from zoneinfo import ZoneInfo

from fastapi import FastAPI
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles

from tutor.adapters.access.json_accounts import (
    JsonAccountRepository,
    load_or_create_session_key,
    make_private_dir,
)
from tutor.adapters.access.json_devices import JsonTrustedDeviceRepository
from tutor.adapters.identity.json_profile import JsonOwnerProfileRepository
from tutor.adapters.identity.onnx_speaker import OnnxVoiceEmbedder
from tutor.adapters.identity.opencv_faces import OpenCvFaceEmbedder
from tutor.adapters.memory.sqlite import SQLiteMemoryRepository
from tutor.adapters.settings.json_history import JsonSettingsHistoryRepository
from tutor.adapters.settings.json_pin import JsonPinRepository
from tutor.adapters.settings.json_preferences import JsonPreferencesRepository
from tutor.api.access import AccessMiddleware
from tutor.api.admin import router as admin_router
from tutor.api.auth import router as auth_router
from tutor.api.face_login import router as face_login_router
from tutor.api.grown_up import router as grown_up_router
from tutor.api.http import router as http_router
from tutor.api.identity import router as identity_router
from tutor.api.memory import router as memory_router
from tutor.api.preferences import router as preferences_router
from tutor.api.vision import router as vision_router
from tutor.api.ws_turn import router as ws_router
from tutor.application.access import (
    DEFAULT_PROFILE,
    AccessControl,
    Sessions,
    valid_account_id,
)
from tutor.application.behavior_orchestrator import BehaviorOrchestrator
from tutor.application.canned_speech import CannedSpeech
from tutor.application.conversation_orchestrator import ConversationOrchestrator
from tutor.application.face_login import FaceLogin
from tutor.application.grown_up import GrownUpLock
from tutor.application.memory_consolidator import MemoryConsolidator
from tutor.application.memory_manager import MemoryManager
from tutor.application.owner_identity import OwnerIdentity
from tutor.application.preferences import ProfilePreferences
from tutor.application.profiles import ProfileRegistry, ProfileServices
from tutor.application.scene import SceneTracker
from tutor.application.settings_history import SettingsHistory
from tutor.application.turn_service import TurnService
from tutor.application.vision_orchestrator import (
    MultimodalInputOrchestrator,
    VisionManager,
)
from tutor.config import Settings
from tutor.domain.child_safety import normalize_region
from tutor.domain.name_call import NAME_REPLIES
from tutor.orchestration import ToolAgent, ToolBox
from tutor.orchestration.dialogue_flow import DialogueFlow
from tutor.orchestration.safety_flow import ChildSafetyFlow
from tutor.ports.providers import ProviderSet
from tutor.runtime.embeddings import build_embedder
from tutor.runtime.model_downloads import ensure_models, required_model_paths
from tutor.runtime.providers import build_local_providers

logger = logging.getLogger(__name__)


# Static files of the test page, which a family build must not serve.
TEST_ONLY_FILES = ("admin.html", "js/admin", "audio/sim")
FACE_LOGIN_FILES = ("login/face",)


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
    dialogue_flow = DialogueFlow()
    vision_manager = VisionManager(
        app_providers.vision,
        modal_orchestrator,
    )
    tool_agent = _build_tool_agent(app_settings, app_providers)
    # Built once and shared: each model would otherwise load again per profile.
    voices = OnnxVoiceEmbedder(app_settings.speaker_model)
    faces = OpenCvFaceEmbedder(
        app_settings.face_detector_model,
        app_settings.face_model,
        app_settings.expression_model,
    )

    embedder = build_embedder(app_settings)
    access = _build_access(app_settings) if app_settings.auth_required else None

    def owner_name(profile_id: str) -> str | None:
        account = access.account(profile_id) if access is not None else None
        return account.name if account is not None else None

    # The name replies are synthesized once and played from memory after that.
    speech = CannedSpeech(app_providers.tts, NAME_REPLIES)

    def build_profile(profile_id: str) -> ProfileServices:
        if profile_id == DEFAULT_PROFILE:
            owner_file, memory_file = app_settings.owner_profile, app_settings.memory_db
        elif valid_account_id(profile_id):
            owner_file, memory_file = app_settings.profile_files(profile_id)
            make_private_dir(owner_file.parent)
        else:
            raise ValueError("Invalid profile id")
        memory_manager = MemoryManager(
            SQLiteMemoryRepository(memory_file),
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
            OwnerIdentity(JsonOwnerProfileRepository(owner_file), voices, faces)
            if app_settings.owner_recognition
            else None
        )
        scene = SceneTracker(owner_identity)
        preferences = ProfilePreferences(
            JsonPreferencesRepository(owner_file.with_name("preferences.json"))
        )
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
            dialogue=dialogue_flow,
            owner_name=partial(owner_name, profile_id),
            age_group=lambda: preferences.age_group,
        )
        return ProfileServices(
            profile_id=profile_id,
            owner_identity=owner_identity,
            preferences=preferences,
            settings_history=SettingsHistory(
                JsonSettingsHistoryRepository(
                    owner_file.with_name("settings_history.json")
                )
            ),
            grown_up=GrownUpLock(
                JsonPinRepository(owner_file.with_name("grown_up.json"))
            ),
            scene=scene,
            memory_manager=memory_manager,
            memory_consolidator=memory_consolidator,
            conversation=conversation,
            turn_service=turn_service,
        )

    profiles = ProfileRegistry(build_profile)
    default = profiles.get(DEFAULT_PROFILE)
    face_login = (
        FaceLogin(
            access,
            JsonTrustedDeviceRepository(app_settings.trusted_devices_file),
            lambda profile_id: profiles.get(profile_id).owner_identity,
            app_providers.stt,
        )
        if access is not None and app_settings.face_login_active
        else None
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        if access is None:
            logger.warning(
                "AUTH_REQUIRED=false: anyone who can reach this server can use it "
                "and read or delete its memories."
            )
        if auto_download:
            # Before warmup, so a fresh checkout loads its models on first start.
            await asyncio.to_thread(ensure_models, required_model_paths(app_settings))
        await app_providers.warmup()
        # Compile the LangGraph flows before the first turn.
        await asyncio.to_thread(safety_flow.warmup)
        await asyncio.to_thread(dialogue_flow.warmup)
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
            await profiles.aclose()
            await app_providers.close()

    app = FastAPI(title="Local AI Companion", lifespan=lifespan)
    app.state.settings = app_settings
    app.state.providers = app_providers
    app.state.access = access
    app.state.face_login = face_login
    app.state.profiles = profiles
    # The default profile, for tests and scripts. Routes use api.session.services.
    app.state.memory_manager = default.memory_manager
    app.state.memory_consolidator = default.memory_consolidator
    app.state.behavior_orchestrator = behavior_orchestrator
    app.state.vision_manager = vision_manager
    app.state.conversation_orchestrator = default.conversation
    app.state.turn_service = default.turn_service
    app.state.owner_identity = default.owner_identity
    app.state.scene = default.scene
    app.state.tool_agent = tool_agent
    app.state.safety_flow = safety_flow

    app.mount(
        "/static",
        _FreshStaticFiles(
            directory=app_settings.static_dir,
            hidden=(() if app_settings.test_controls else TEST_ONLY_FILES)
            + (() if face_login is not None else FACE_LOGIN_FILES),
        ),
        name="static",
    )
    app.include_router(http_router)
    app.include_router(auth_router)
    if face_login is not None:
        app.include_router(face_login_router)
    app.include_router(memory_router)
    app.include_router(identity_router)
    app.include_router(preferences_router)
    app.include_router(grown_up_router)
    app.include_router(vision_router)
    app.include_router(ws_router)
    app.include_router(admin_router)
    if access is not None:
        # Added last, so it stays outside any other middleware.
        app.add_middleware(AccessMiddleware, access=access)
    return app


def _build_access(settings: Settings) -> AccessControl:
    return AccessControl(
        JsonAccountRepository(settings.accounts_file),
        Sessions(
            load_or_create_session_key(settings.session_key_file),
            days=settings.session_days,
        ),
    )


class _FreshStaticFiles(StaticFiles):
    """Browsers must revalidate, or an update pairs a new page with old scripts."""

    def __init__(self, *, hidden: tuple[str, ...] = (), **kwargs) -> None:
        super().__init__(**kwargs)
        self._hidden = hidden

    def lookup_path(self, path: str):
        # Checked on what would really be served, whatever the path looked like.
        full_path, stat = super().lookup_path(path)
        root = Path(self.directory or "").resolve()
        served = Path(full_path).resolve() if full_path else root
        if any(served.is_relative_to(root / name) for name in self._hidden):
            return "", None
        return full_path, stat

    def file_response(self, *args, **kwargs) -> Response:
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "no-cache"
        return response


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


app = create_app()
