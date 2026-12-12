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
        and settings.stt_model_en.exists()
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
        agents=[
            profile.id
            for profile in (
                request.app.state.agent_runtime.profiles
                if getattr(request.app.state, "agent_runtime", None) is not None
                else ()
            )
        ]
        or ["dora"],
        default_system_prompt=SYSTEM_PROMPT,
    )


def _stt_model_present(engine: str, path: Path) -> bool:
    if engine == "sherpa_zipformer":
        return all(
            (path / filename).exists()
            for filename in (
                "encoder.int8.onnx",
                "decoder.onnx",
                "joiner.int8.onnx",
                "tokens.txt",
            )
        )
    return path.exists()
