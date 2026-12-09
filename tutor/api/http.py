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
    llm_available = await providers.llm.is_available()
    startup_errors = getattr(providers, "startup_errors", {})
    if settings.stt_engine == "faster_whisper":
        stt_files_present = (settings.project_root / settings.stt_model).exists()
    else:
        stt_files_present = settings.openvino_model_dir.exists() and any(
            settings.openvino_model_dir.glob("*.xml")
        )
    if settings.tts_engine == "chatterbox_nano":
        tts_files_present = settings.voice_audio.exists()
    else:
        tts_files_present = settings.tts_voice_en.exists()

    return HealthResponse(
        ollama=llm_available,
        llm=llm_available,
        llm_provider=settings.llm_provider,
        llm_model=providers.llm.name,
        vision_available=await providers.vision.is_available(),
        voice_files_present=tts_files_present and "tts" not in startup_errors,
        stt_model=settings.stt_model,
        stt_available=stt_files_present and "stt" not in startup_errors,
        stt_error=startup_errors.get("stt"),
        tts_model=providers.tts.name,
        tts_error=startup_errors.get("tts"),
        vision_model=providers.vision.name,
        live_vision_interval_seconds=settings.live_vision_interval_seconds,
        visual_context_ttl_seconds=settings.visual_context_ttl_seconds,
        default_system_prompt=SYSTEM_PROMPT,
    )
