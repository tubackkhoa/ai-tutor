import asyncio
from pathlib import Path

from fastapi import APIRouter, Request
from fastapi.responses import FileResponse

from tutor.contracts.ws_turn import HealthResponse
from tutor.domain.prompts import SYSTEM_PROMPT

router = APIRouter()


@router.get("/")
def home(request: Request) -> FileResponse:
    settings = request.app.state.settings
    return FileResponse(settings.static_dir / "index.html")


@router.get("/api/health", response_model=HealthResponse)
async def health(request: Request) -> HealthResponse:
    settings = request.app.state.settings
    providers = request.app.state.providers
    # Probe both remote endpoints concurrently; the page waits on this call.
    llm_available, vision_available = await asyncio.gather(
        providers.llm.is_available(),
        providers.vision.is_available(),
    )
    startup_errors = getattr(providers, "startup_errors", {})
    stt_files_present = (
        settings.lid_model.exists()
        and _stt_model_present(settings.stt_engine_en, settings.stt_model_en)
        and _stt_model_present(settings.stt_engine_vi, settings.stt_model_vi)
    )
    tts_files_present = (
        settings.tts_voice_en.exists() and settings.tts_voice_vi.exists()
    )

    return HealthResponse(
        ollama=llm_available,
        llm=llm_available,
        llm_provider="deepseek",
        llm_model=providers.llm.name,
        vision_available=vision_available,
        voice_files_present=tts_files_present and "tts" not in startup_errors,
        stt_model=(
            f"{settings.lid_model.name} -> "
            f"{settings.stt_model_en.name} / {settings.stt_model_vi.name}"
        ),
        lid_model=str(settings.lid_model),
        stt_model_en=str(settings.stt_model_en),
        stt_model_vi=str(settings.stt_model_vi),
        stt_engine_en=settings.stt_engine_en,
        stt_engine_vi=settings.stt_engine_vi,
        stt_available=stt_files_present and "stt" not in startup_errors,
        stt_error=startup_errors.get("stt"),
        tts_model=providers.tts.name,
        tts_error=startup_errors.get("tts"),
        vision_model=providers.vision.name,
        live_vision_interval_seconds=settings.live_vision_interval_seconds,
        visual_context_ttl_seconds=settings.visual_context_ttl_seconds,
        memory_reasoning=(
            "llm" if request.app.state.memory_consolidator.enabled else "rules"
        ),
        tools=list(
            getattr(request.app.state, "tool_agent", None)
            and request.app.state.tool_agent.workflow_names
            or []
        ),
        default_system_prompt=SYSTEM_PROMPT,
        safety_flow=_safety_status(request),
        safety_classifier=bool(
            getattr(request.app.state, "safety_flow", None)
            and request.app.state.safety_flow.uses_classifier
        ),
    )


def _safety_status(request: Request) -> str:
    flow = getattr(request.app.state, "safety_flow", None)
    return flow.status if flow is not None else "rules"


def _stt_model_present(engine: str, path: Path) -> bool:
    # The adapter reports exact missing files when it loads.
    if engine.startswith("sherpa_"):
        return path.is_dir() and any(path.glob("*.onnx"))
    return path.exists()
