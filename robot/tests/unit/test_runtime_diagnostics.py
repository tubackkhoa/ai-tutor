import asyncio
from types import SimpleNamespace

from tutor.runtime.providers import LocalProviderSet


def test_local_provider_warmup_records_errors_without_raising() -> None:
    class FailingProvider:
        def warmup(self) -> None:
            raise RuntimeError("model failed")

    providers = LocalProviderSet(
        audio=SimpleNamespace(),
        stt=FailingProvider(),
        llm=SimpleNamespace(),
        vision=SimpleNamespace(),
        tts=FailingProvider(),
    )

    asyncio.run(providers.warmup())

    assert "model failed" in providers.startup_errors["stt"]
    assert "model failed" in providers.startup_errors["tts"]
