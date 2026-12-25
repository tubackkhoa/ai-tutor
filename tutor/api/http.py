import asyncio
from pathlib import Path

from fastapi import APIRouter, Request
from fastapi.responses import FileResponse, JSONResponse

from tutor.api.session import current_profile, services
from tutor.contracts.ws_turn import HealthResponse
from tutor.domain.prompts import SYSTEM_PROMPT

router = APIRouter()


@router.get("/")
def home(request: Request) -> FileResponse:
    settings = request.app.state.settings
    return FileResponse(
        settings.static_dir / "index.html", headers={"Cache-Control": "no-cache"}
    )


@router.get("/api/health", response_model=HealthResponse)
async def health(request: Request) -> HealthResponse | JSONResponse:
    if current_profile(request) is None:
        # The full answer names the models and holds the system prompt.
        return JSONResponse({"status": "ok"})
    settings = request.app.state.settings
    providers = request.app.state.providers
    # Probe both remote endpoints concurrently; the page waits on this call.
    llm_available, vision_available = await asyncio.gather(
        providers.llm.is_available(),
        providers.vision.is_available(),
    )
    startup_errors = getattr(providers, "startup_errors", {})
    languages = settings.spoken_languages
    routed = len(languages) > 1
    stt_models = [getattr(settings, f"stt_model_{lang}") for lang in languages]
    stt_files_present = (not routed or settings.lid_model.exists()) and all(
        _stt_model_present(getattr(settings, f"stt_engine_{lang}"), model)
        for lang, model in zip(languages, stt_models, strict=True)
    )
    tts_files_present = all(
        getattr(settings, f"tts_voice_{lang}").exists() for lang in languages
    )
    stt_model = " / ".join(model.name for model in stt_models)
    if routed:
        stt_model = f"{settings.lid_model.name} -> {stt_model}"

    return HealthResponse(
        ollama=llm_available,
        llm=llm_available,
        llm_provider="deepseek",
        llm_model=providers.llm.name,
        vision_available=vision_available,
        voice_files_present=tts_files_present and "tts" not in startup_errors,
        stt_model=stt_model,
        lid_model=str(settings.lid_model),
        stt_model_en=str(settings.stt_model_en),
        stt_model_vi=str(settings.stt_model_vi),
        stt_engine_en=settings.stt_engine_en,
        stt_engine_vi=settings.stt_engine_vi,
        supported_languages=list(languages),
        stt_available=stt_files_present and "stt" not in startup_errors,
        stt_error=startup_errors.get("stt"),
        tts_model=providers.tts.name,
        tts_error=startup_errors.get("tts"),
        vision_model=providers.vision.name,
        live_vision_interval_seconds=settings.live_vision_interval_seconds,
        visual_context_ttl_seconds=settings.visual_context_ttl_seconds,
        memory_reasoning=(
            "llm" if services(request).memory_consolidator.enabled else "rules"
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
