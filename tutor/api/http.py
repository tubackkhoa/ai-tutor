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

    return HealthResponse(
        ollama=await providers.llm.is_available(),
        voice_files_present=settings.voice_audio.exists(),
        stt_model=settings.stt_model,
        tts_model=providers.tts.name,
        default_system_prompt=SYSTEM_PROMPT,
    )
