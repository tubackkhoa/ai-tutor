# Local AI English Tutor (Apple Silicon)

MVP chạy local trên Apple Silicon: browser microphone → VAD liên tục → WAV 16 kHz → WebSocket → Parakeet STT → Ollama streaming → Chatterbox Nano MLX TTS theo từng câu → PCM playback tăng dần.

## 1) Yêu cầu

- Mac Apple Silicon, macOS 14+ khuyến nghị
- Python 3.11 hoặc 3.12
- Homebrew và FFmpeg
- Ollama
- Ổ đĩa trống vài GB cho model cache

## 2) Cài công cụ

```bash
brew install ffmpeg
```

Cài Ollama từ https://ollama.com/download, mở ứng dụng Ollama, sau đó tải model mặc định:

```bash
ollama pull qwen3.5:4b
```

Có thể đổi model trong `.env` / biến môi trường. Giá trị `OLLAMA_MODEL` phải trùng tên model đã có trong Ollama. Nếu phản hồi chậm, thử model nhỏ hơn có sẵn trên máy.

## 3) Tạo môi trường Python

```bash
cd ai_tutor
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
cp .env.example .env
pip install -r requirements.txt
```

Lần đầu Parakeet và Chatterbox Nano sẽ tải model MLX về máy. Cần internet cho lần tải đầu tiên; sau đó inference chạy local.

## 4) Tạo voice profile của chính bạn

Tạo thư mục `voice/` đã có sẵn. Thu một đoạn 8–15 giây, giọng rõ, ít tiếng ồn, chỉ một người nói.

- Lưu file thành `voice/reference.wav`
- WAV nên mono, sạch; nếu cần chuẩn hóa:

```bash
ffmpeg -i your_recording.wav -ac 1 -ar 24000 -sample_fmt s16 voice/reference.wav
```

Chỉ sử dụng giọng của bạn hoặc giọng đã được chủ sở hữu cho phép.

## 5) Chạy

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

## 6) Hành vi hiện tại

- VAD chạy liên tục trong browser và tự gửi lượt nói khi phát hiện khoảng lặng.
- Browser gửi một frame cấu hình JSON và một frame WAV qua `/ws/turn`.
- Parakeet nhận dạng lời nói; Ollama stream token về UI ngay khi sinh ra.
- Chatterbox bắt đầu tổng hợp từ câu hoàn chỉnh đầu tiên; PCM16 stream được phát tăng dần.
- Có thể dừng phát, tạm dừng microphone và bật barge-in để ngắt lời AI.
- Mỗi lượt vẫn dùng một WebSocket mới; đây chưa phải full-duplex audio streaming ở cấp transport.

Đây là ứng dụng local một người dùng, chưa có authentication, database hoặc lưu lịch sử học tập.

## 7) Troubleshooting

- Microphone bị chặn: cấp quyền Microphone cho Terminal/browser trong macOS Settings.
- `ffmpeg not found`: chạy `brew install ffmpeg`.
- Ollama connection refused: mở Ollama app hoặc chạy `ollama serve`.
- Model load lỗi / thiếu RAM: chỉ chạy một tác vụ audio lớn tại một thời điểm; đóng app nặng và dùng model 8-bit.
- TTS không khớp giọng: dùng reference clip sạch hơn và transcript chính xác hơn.

## Cấu trúc

```text
ai_tutor/
├── app.py                  # compatibility entrypoint: app:app
├── tutor/
│   ├── api/                # HTTP + WebSocket adapters
│   ├── application/        # streaming turn orchestration
│   ├── adapters/           # FFmpeg, Parakeet, Ollama, Chatterbox
│   ├── ports/              # provider interfaces
│   ├── domain/             # prompts, history, speech text
│   ├── contracts/          # validated wire contracts
│   ├── runtime/            # model caches and provider composition
│   └── main.py             # FastAPI app factory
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
    └── js/                 # capture, VAD, WAV, playback, transport, state, UI
```

## Tài liệu kiến trúc

- [Kiến trúc và module responsibilities](docs/architecture.md)
- [Lộ trình refactor tăng dần](docs/refactoring-roadmap.md)
- [Chiến lược kiểm thử](docs/testing-strategy.md)

## Kiểm thử

```bash
python -m pytest -q
node --test tests/browser/*.test.js
```

Test backend dùng provider giả và không tải model MLX.
