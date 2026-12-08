# Local AI Companion for English Learning (Cross-platform)

Companion local-first: hội thoại bằng giọng nói hoặc văn bản, Camera Ready/Live Vision theo quyền kiểm soát của người dùng, hiểu ảnh qua multimodal model, bộ nhớ dài hạn SQLite và phản hồi streaming bằng Chatterbox Nano.

## 1) Yêu cầu

- Ubuntu 22.04+ or macOS 14+ Apple Silicon
- Python 3.11 hoặc 3.12
- FFmpeg and libsndfile
- Ollama
- Một model chat và một model vision trong Ollama
- Ổ đĩa trống vài GB cho model cache

## 2) Cài công cụ

Ubuntu:

```bash
sudo apt update
sudo apt install -y ffmpeg libsndfile1
```

macOS:

```bash
brew install ffmpeg
```

Cài Ollama từ https://ollama.com/download, mở ứng dụng Ollama, sau đó tải model mặc định:

```bash
ollama pull qwen3.5:4b
ollama pull qwen2.5vl:3b
```

Có thể đổi `OLLAMA_MODEL` và `VISION_MODEL` trong `.env`. Tên model phải tồn tại trong `ollama list`; nếu model vision không có, companion vẫn trò chuyện bằng text/voice nhưng không giả vờ nhìn thấy hình ảnh.

## 3) Tạo môi trường Python

```bash
cd ai_tutor
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
cp .env.example .env
pip install -r requirements.txt
```

On CPU-only Ubuntu, install the smaller PyTorch CPU wheels first:

```bash
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Lần đầu Whisper Turbo và Chatterbox Nano sẽ tải model về máy. Cần internet cho lần tải đầu tiên; sau đó inference chạy local.

`STT_LANGUAGE=auto` tự nhận diện tiếng Việt, tiếng Anh và các ngôn ngữ Whisper hỗ trợ. Đặt `STT_LANGUAGE=vi` nếu bạn chỉ nói tiếng Việt và muốn giảm nhầm ngôn ngữ; đổi lại, chế độ này kém linh hoạt hơn khi hội thoại chuyển qua lại nhiều ngôn ngữ.

## 4) Dùng OpenAI-compatible / DeepSeek Flash

Text provider mặc định vẫn là Ollama. Có thể đổi model chat sang endpoint OpenAI-compatible mà không sửa application, WebSocket hoặc frontend:

```dotenv
LLM_PROVIDER=openai_compatible
LLM_BASE_URL=https://api.deepseek.com
LLM_MODEL=deepseek-flash
LLM_API_KEY=your_deepseek_api_key
```

`LLM_BASE_URL` có thể là API root như `https://api.deepseek.com` hoặc root có `/v1`. Adapter gọi `POST /chat/completions` với SSE streaming và chỉ dùng `choices[].delta.content`; reasoning nội bộ không được đưa vào hội thoại/TTS.

`LLM_PROVIDER=deepseek` và `LLM_PROVIDER=openai` được chấp nhận như alias của `openai_compatible`.

DeepSeek bật thinking mode mặc định và có thể dùng hết token budget cho phần reasoning, khiến `content` cuối cùng rỗng. Với endpoint/model DeepSeek, app tự đặt `thinking.type=disabled` khi `LLM_THINKING_MODE=auto` hoặc `VISION_THINKING_MODE=auto`. Có thể override:

```dotenv
LLM_THINKING_MODE=enabled
VISION_THINKING_MODE=disabled
```

`STT_HOTWORDS` accepts a comma-separated list of names or recurring terms that
the local recognizer should favor, for example `STT_HOTWORDS=DORA,DeepSeek`.
For DeepSeek vision, use `deepseek-flash`; according to the current DeepSeek
API model table, `deepseek-v4-pro` does not support image input.

`STT_LANGUAGE` accepts only `auto`, `vi`, or `en`. Use `vi` or `en` to force
one language per session, or `auto` for mixed Vietnamese/English speech. The
portable default uses `faster-whisper` with `large-v3-turbo` on CPU or CUDA.
Set `STT_DEVICE=cuda` and `STT_COMPUTE_TYPE=float16` on an NVIDIA Ubuntu host.
Apple Silicon users may install `requirements-apple.txt` and select an MLX
Qwen3-ASR model through `STT_MODEL`.

If an existing `.env` still names an MLX STT model but `mlx-audio` or
`mlx-whisper` is not installed, runtime logs a warning and falls back to
portable `faster-whisper` instead of failing during startup.

Do not install `chatterbox-mlx` and `chatterbox-tts` in the same environment;
both expose the `chatterbox` Python package. Use a clean virtual environment
when moving an existing Apple installation to the portable runtime.

`TTS_DEVICE=auto` selects CUDA, Apple MPS, or CPU for Chatterbox. Set it to
`cpu`, `cuda`, or `mps` explicitly when deployments must be deterministic.
Older `chatterbox-tts` releases that do not accept `nano=True` are supported;
the adapter automatically loads their standard Turbo checkpoint instead.

Vision được cấu hình độc lập:

```dotenv
VISION_PROVIDER=ollama
VISION_BASE_URL=http://127.0.0.1:11434
VISION_MODEL=qwen2.5vl:3b
```

Nếu model/endpoint OpenAI-compatible hỗ trợ vision, đổi `VISION_PROVIDER=openai_compatible`, `VISION_BASE_URL`, `VISION_MODEL`, `VISION_API_KEY`. Nếu không, tiếp tục dùng Ollama cho vision trong khi chat dùng DeepSeek Flash.

Nếu chỉ đặt `VISION_MODEL=deepseek-flash`, app tự suy ra `VISION_PROVIDER=openai_compatible` và dùng `LLM_BASE_URL`/`LLM_API_KEY` làm endpoint/key fallback. Vì vậy không cần cấu hình riêng `VISION_PROVIDER` hoặc `VISION_BASE_URL` khi chat và vision cùng dùng DeepSeek.

Không commit API key trong `.env`. `OLLAMA_URL` và `OLLAMA_MODEL` vẫn được hỗ trợ làm fallback cho cấu hình cũ.

## 5) Tạo voice profile của chính bạn

Tạo thư mục `voice/` đã có sẵn. Thu một đoạn 8–15 giây, giọng rõ, ít tiếng ồn, chỉ một người nói.

- Lưu file thành `voice/reference.wav`
- WAV nên mono, sạch; nếu cần chuẩn hóa:

```bash
ffmpeg -i your_recording.wav -ac 1 -ar 24000 -sample_fmt s16 voice/reference.wav
```

Chỉ sử dụng giọng của bạn hoặc giọng đã được chủ sở hữu cho phép.

## 6) Chạy

Đảm bảo Ollama đang chạy:

```bash
ollama serve
```

Mở terminal khác trong thư mục project:

```bash
source .venv/bin/activate
uvicorn app:app --host 127.0.0.1 --port 8000 --reload
```

Mở http://127.0.0.1:8000

## 7) Hành vi hiện tại

- VAD chạy liên tục trong browser và tự gửi lượt nói khi phát hiện khoảng lặng.
- Người dùng có thể nhập text, nói hoặc đính kèm ảnh trong cùng một hội thoại.
- Camera mặc định tắt. Chỉ mở khi người dùng bấm Camera Ready hoặc Live Vision.
- Camera Ready giữ stream cục bộ nhưng không upload/analyze frame cho đến khi lượt hội thoại cần ảnh.
- Live Vision chọn frame theo interval và chỉ gửi frame có thay đổi đáng kể.
- Visual intent như “What do you see?”, “What is this?”, “Can you read this?” tự yêu cầu frame; câu hỏi follow-up dùng lại frame còn hạn.
- Các câu tiếng Việt như “chụp ảnh”, “bạn thấy gì”, “cái này là gì”, “đọc chữ này” và follow-up “màu gì”, “bên phải” cũng kích hoạt đúng visual intent.
- Với “What do you see?”, model nhận ảnh cùng câu hỏi gốc và trả lời tự nhiên 2–3 câu, mô tả người, bối cảnh, biểu cảm và vật thể chỉ khi thật sự nhìn thấy.
- Ảnh có thể lấy từ camera, ảnh tải lên hoặc cache visual context ngắn hạn trong browser.
- Nếu không có ảnh, companion trả lỗi rõ ràng và không bịa mô tả.
- `text_done.model_used` và dòng `MODEL` trên giao diện cho biết lượt vừa trả lời dùng LLM hay vision model.
- Whisper Turbo nhận dạng lời nói đa ngôn ngữ, bao gồm tiếng Việt; Ollama stream token về UI ngay khi sinh ra.
- Model vision nhận câu hỏi gốc cùng một hoặc nhiều ảnh trong cùng request.
- Chatterbox bắt đầu tổng hợp từ câu hoàn chỉnh đầu tiên; PCM16 stream được phát tăng dần.
- Có thể dừng phát, tạm dừng microphone và bật barge-in để ngắt lời AI.
- Bộ nhớ dài hạn lưu preference/fact/profile trong SQLite cục bộ, có semantic retrieval bằng local hashing embeddings, deduplication, expiry và CRUD trong UI.
- Mỗi lượt vẫn dùng một WebSocket mới; đây chưa phải full-duplex audio streaming ở cấp transport.

## 8) Quyền riêng tư

- Microphone và camera không bao giờ tự bật; mọi lần bật đều bắt đầu từ thao tác của người dùng.
- Trạng thái CAMERA OFF / CAMERA READY / LIVE VISION và nút tắt camera luôn hiển thị.
- Ảnh camera không được lưu vào SQLite, không được ghi log và không được upload ngoài Ollama local.
- Frame trong browser hết hạn sau `VISUAL_CONTEXT_TTL_SECONDS`; tắt camera xóa cache frame và live observation.
- Short-term conversation nằm trong browser session. SQLite chỉ lưu long-term memory đã được trích xuất hoặc người dùng thêm/sửa.
- Memory từ chối email, số điện thoại, mật khẩu, token, số tài khoản và dữ liệu nhận dạng nhạy cảm.

## 9) Troubleshooting

- Microphone bị chặn: cấp quyền Microphone cho Terminal/browser trong macOS Settings.
- Camera bị chặn: cấp quyền Camera cho browser hoặc dùng ảnh tải lên.
- `ffmpeg not found`: chạy `brew install ffmpeg`.
- Ollama connection refused: mở Ollama app hoặc chạy `ollama serve`.
- OpenAI-compatible connection/auth lỗi: kiểm tra `/api/health`, `LLM_PROVIDER`, `LLM_BASE_URL`, `LLM_MODEL` và API key.
- Vision unavailable: kiểm tra `ollama list` có `VISION_MODEL`; `/api/health` trả `vision_available`.
- Live Vision quá tốn tài nguyên: tăng interval hoặc tắt Live Vision.
- Memory sai: mở “Bộ nhớ”, sửa/xóa từng mục hoặc xóa toàn bộ.
- Model load lỗi / thiếu RAM: chỉ chạy một tác vụ audio lớn tại một thời điểm; đóng app nặng và dùng model 8-bit.
- TTS không khớp giọng: dùng reference clip sạch hơn và transcript chính xác hơn.

## Cấu trúc

```text
ai_tutor/
├── app.py                  # compatibility entrypoint: app:app
├── tutor/
│   ├── api/                # HTTP + WebSocket adapters
│   ├── application/        # conversation, multimodal, memory orchestration
│   ├── adapters/           # FFmpeg, faster-whisper/MLX ASR, Ollama/OpenAI-compatible, SQLite, Chatterbox
│   ├── ports/              # provider interfaces
│   ├── domain/             # prompts, history, speech text
│   ├── contracts/          # validated wire contracts
│   ├── runtime/            # model caches and provider composition
│   └── main.py             # FastAPI app factory
├── data/                   # SQLite long-term memory (runtime, gitignored)
├── AGENTS.md
├── .agents/skills/
├── .codex/agents/
├── docs/
├── tests/                  # unit, contract, integration, browser
├── requirements.txt
├── requirements-dev.txt
├── pyproject.toml
├── package.json
├── .env.example
├── README.md
├── voice/
│   └── reference.wav
└── static/
    ├── index.html
    ├── css/app.css
    └── js/                 # audio, camera, vision, memory, transport, state, UI
```

## Tài liệu kiến trúc

- [Kiến trúc và module responsibilities](docs/architecture.md)
- [DORA companion design system](docs/dora-design-system.md)
- [Lộ trình refactor tăng dần](docs/refactoring-roadmap.md)
- [Chiến lược kiểm thử](docs/testing-strategy.md)

## Kiểm thử

```bash
python -m pytest -q
node --test tests/browser/*.test.js
```

Test backend dùng provider giả, fake camera stream và temporary SQLite; không tải model ASR/TTS hoặc Ollama thật.
