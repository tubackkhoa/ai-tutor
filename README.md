# Local AI Companion for Ubuntu ARM64 Edge Devices

Companion hội thoại bằng giọng nói hoặc văn bản, Camera Ready/Live Vision theo quyền kiểm soát của người dùng, bộ nhớ dài hạn SQLite, STT faster-whisper INT8 và TTS Piper streaming trên Ubuntu ARM64.

## 1) Yêu cầu

- Ubuntu 22.04+ ARM64; hồ sơ đích Cortex-A53, RAM 2 GB
- Python 3.10, 3.11 hoặc 3.12
- Remote hoặc LAN OpenAI-compatible endpoint cho LLM/vision
- Chromium
- Khoảng 1-2 GB dung lượng model

## 2) Cài công cụ

```bash
sudo apt update
sudo apt install -y libsndfile1 chromium
```

Thiết bị 2 GB RAM không chạy local LLM/vision lớn. Cấu hình endpoint qua `LLM_BASE_URL`, `LLM_MODEL`, `VISION_BASE_URL`, `VISION_MODEL` và API key trong `.env`.

## 3) Tạo môi trường Python

```bash
cd ai_tutor
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
cp .env.example .env
pip install -r requirements.txt
```

Chạy script tải model edge:

```bash
python scripts/setup_edge_models.py
```

Lần đầu script tải faster-whisper Base INT8, model OpenVINO dự phòng để benchmark, và giọng Piper English. Sau đó STT/TTS inference chạy local.

`COMPANION_LANGUAGE=en`, `STT_LANGUAGE=en` và `STT_FALLBACK_LANGUAGE=en` khóa companion ở chế độ English-only. Whisper không còn auto-detect sang tiếng Trung/Việt, behavior guidance luôn trả lời tiếng Anh và Piper chỉ dùng giọng English.
Transcript được giới hạn token và có repetition penalty; các vòng lặp như `Hi,!!!!!!!!` hoặc một từ lặp nhiều lần được chuẩn hóa trước khi gửi tới LLM.

## 4) Dùng OpenAI-compatible / DeepSeek Flash

Text provider mặc định trong `.env.example` là OpenAI-compatible:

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

For DeepSeek vision, use `deepseek-flash`; according to the current DeepSeek
API model table, `deepseek-v4-pro` does not support image input.

`STT_LANGUAGE` accepts only `en` in the current English-only companion mode.

Browser turns normally send 16 kHz mono PCM16 WAV, so no decode/resample step
runs. For fallback formats and reference preparation, the server uses
in-process PyAV/libav. No external media executable is required.

faster-whisper receives the normalized WAV as a NumPy waveform rather than a
file path. This bypasses its internal PyAV decoder and avoids compatibility
errors with older `av` releases such as `metadata_errors`.

Vision được cấu hình độc lập:

```dotenv
VISION_PROVIDER=openai_compatible
VISION_BASE_URL=https://api.deepseek.com
VISION_MODEL=deepseek-flash
VISION_API_KEY=your_deepseek_api_key
```

Vision có thể dùng LAN/Local Ollama nếu đặt `VISION_PROVIDER=ollama` và một endpoint khác thiết bị.

Nếu chỉ đặt `VISION_MODEL=deepseek-flash`, app tự suy ra `VISION_PROVIDER=openai_compatible` và dùng `LLM_BASE_URL`/`LLM_API_KEY` làm endpoint/key fallback. Vì vậy không cần cấu hình riêng `VISION_PROVIDER` hoặc `VISION_BASE_URL` khi chat và vision cùng dùng DeepSeek.

Không commit API key trong `.env`. `OLLAMA_URL` và `OLLAMA_MODEL` vẫn được hỗ trợ làm fallback cho cấu hình cũ.

## 5) Piper voices

Thiết bị dùng Piper ONNX thay cho voice cloning nặng:

```dotenv
TTS_VOICE_EN=models/piper/en_US-lessac-medium.onnx
```

`scripts/setup_edge_models.py` tải giọng English. Vietnamese/Chinese text is suppressed from the English TTS stream.

### Optional cloned voice

Piper is the default because it is reliable on Cortex-A53. Optional
Chatterbox zero-shot cloning can use `voice/reference.wav`, but is experimental
on the 2 GB target:

```bash
sudo apt install -y git
pip install -r requirements-cloning.txt
python scripts/prepare_voice_reference.py
```

Then configure:

```dotenv
TTS_ENGINE=auto
TTS_DEVICE=cpu
VOICE_AUDIO=voice/reference-clone.wav
```

`auto` selects cloned TTS when upstream `chatterbox-tts` is installed and
`VOICE_AUDIO` exists; otherwise it falls back to Piper. Use
`TTS_ENGINE=chatterbox_nano` to require cloning or `TTS_ENGINE=piper` to force
Piper.

The cloning dependency must come from upstream Git because the current PyPI
release does not expose the Nano model. The adapter requests `nano=True`,
normalizes reference audio to float32, and uses a local dummy watermarker only
when `resemble-perth` cannot load its implicit implementation.

The original `voice/reference.wav` is 10 minutes long. The preparation script
creates a clean 15-second, mono, 24 kHz reference. Cloning is TTS only; it does
not change STT behavior.

## 6) Chạy

Sau khi cấu hình endpoint trong `.env`:

```bash
source .venv/bin/activate
python -m uvicorn app:app \
  --host 127.0.0.1 \
  --port 8000 \
  --workers 1 \
  --limit-concurrency 2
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
- faster-whisper Base INT8 nhận dạng tiếng Anh trên CPU ARM; Vietnamese speech is intentionally not auto-detected in English-only mode.
- Model vision nhận câu hỏi gốc cùng một hoặc nhiều ảnh trong cùng request.
- Piper bắt đầu tổng hợp từ câu hoàn chỉnh đầu tiên; PCM16 stream được phát tăng dần.
- Có thể dừng phát, tạm dừng microphone và bật barge-in để ngắt lời AI.
- Bộ nhớ dài hạn lưu preference/fact/profile trong SQLite cục bộ, có semantic retrieval bằng local hashing embeddings, deduplication, expiry và CRUD trong UI.
- Mỗi memory có thể gắn `name`/nhóm như `hồ sơ`, `mẹ`, `toán học`; có thể lọc, sửa, xóa theo tên và chạy compact để xóa expired/duplicate/over-limit.
- General Behavior Orchestrator áp dụng thứ tự an toàn, nhận thức, kiểm soát ký ức, học tập/mở rộng, rồi hội thoại; trạng thái hành vi hiện trên giao diện.
- Mỗi lượt vẫn dùng một WebSocket mới; đây chưa phải full-duplex audio streaming ở cấp transport.

## 8) Quyền riêng tư

- Microphone và camera không bao giờ tự bật; mọi lần bật đều bắt đầu từ thao tác của người dùng.
- Trạng thái CAMERA OFF / CAMERA READY / LIVE VISION và nút tắt camera luôn hiển thị.
- Ảnh upload được resize trước khi gửi model: cạnh dài tối đa 1280 px, JPEG 0.86 và giới hạn đầu ra 4 MB; camera turn dùng tối đa 960 px, Live Vision dùng 768 px.
- Ảnh camera không được lưu vào SQLite, không được ghi log và chỉ gửi tới vision endpoint đã cấu hình khi lượt hội thoại cần.
- Frame trong browser hết hạn sau `VISUAL_CONTEXT_TTL_SECONDS`; tắt camera xóa cache frame và live observation.
- Short-term conversation nằm trong browser session. SQLite chỉ lưu long-term memory đã được trích xuất hoặc người dùng thêm/sửa.
- Memory từ chối email, số điện thoại, mật khẩu, token, số tài khoản và dữ liệu nhận dạng nhạy cảm.

## 9) Troubleshooting

- Microphone bị chặn: cấp quyền Microphone cho Chromium hoặc kiểm tra `/dev/snd`.
- Camera bị chặn: cấp quyền Camera cho browser hoặc dùng ảnh tải lên.
- faster-whisper thiếu model: chạy `python scripts/setup_edge_models.py`.
- Muốn benchmark OpenVINO: đặt `STT_ENGINE=openvino` và kiểm tra wheel ARM64 bằng `python -c "import openvino_genai"`.
- Piper voice thiếu: chạy `python scripts/setup_edge_models.py`.
- OpenAI-compatible connection/auth lỗi: kiểm tra `/api/health`, `LLM_PROVIDER`, `LLM_BASE_URL`, `LLM_MODEL` và API key.
- Vision unavailable: kiểm tra `ollama list` có `VISION_MODEL`; `/api/health` trả `vision_available`.
- Live Vision quá tốn tài nguyên: tăng interval hoặc tắt Live Vision.
- Memory sai: mở “Bộ nhớ”, sửa/xóa từng mục hoặc xóa toàn bộ.
- Model load lỗi / thiếu RAM: chạy một Uvicorn worker, tắt Live Vision và dùng `whisper-tiny-int8-ov` nếu cần.
- TTS không phát: kiểm tra `TTS_VOICE_EN`.

## Cấu trúc

```text
ai_tutor/
├── app.py                  # compatibility entrypoint: app:app
├── tutor/
│   ├── api/                # HTTP + WebSocket adapters
│   ├── application/        # conversation, multimodal, memory orchestration
│   ├── adapters/           # PyAV, STT, LLM/vision, SQLite, TTS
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
├── models/
│   ├── openvino/
│   └── piper/
└── static/
    ├── index.html
    ├── css/app.css
    └── js/                 # audio, camera, vision, memory, transport, state, UI
```

## Tài liệu kiến trúc

- [Kiến trúc và module responsibilities](docs/architecture.md)
- [Ubuntu ARM64 / Cortex-A53 deployment](docs/ubuntu-cortex-a53-edge.md)
- [DORA General Behavior Orchestration](docs/dora-general-behavior-orchestration.md)
- [DORA companion design system](docs/dora-design-system.md)
- [Lộ trình refactor tăng dần](docs/refactoring-roadmap.md)
- [Chiến lược kiểm thử](docs/testing-strategy.md)

## Kiểm thử

```bash
python -m pytest -q
node --test tests/browser/*.test.js
```

Test backend dùng provider giả, fake camera stream và temporary SQLite; không tải model OpenVINO/Piper hoặc gọi endpoint thật.
