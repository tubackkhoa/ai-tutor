# Local AI English Tutor (Apple Silicon)

MVP chạy local: browser microphone → WebM upload → FFmpeg WAV → MLX Whisper → Ollama → Qwen3-TTS voice clone → WAV playback.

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

Cài Ollama từ https://ollama.com/download, mở ứng dụng Ollama, sau đó:

```bash
ollama pull qwen3:4b
```

Có thể đổi model trong `.env` / biến môi trường. `qwen3:4b` là điểm bắt đầu hợp lý cho RAM 32GB; nếu phản hồi chậm, thử model nhỏ hơn nếu có sẵn trong thư viện Ollama.

## 3) Tạo môi trường Python

```bash
cd english_tutor_local
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
cp .env.example .env
pip install -r requirements.txt
```

Lần đầu MLX Whisper và Qwen3-TTS sẽ tải model về máy. Cần internet cho lần tải đầu tiên; sau đó inference chạy local.

## 4) Tạo voice profile của chính bạn

Tạo thư mục `voice/` đã có sẵn. Thu một đoạn 8–15 giây, giọng rõ, ít tiếng ồn, chỉ một người nói. Nội dung tiếng Anh sẽ được TTS clone tốt hơn khi transcript khớp chính xác với audio.

- Lưu file thành `voice/reference.wav`
- Lưu nguyên văn nội dung đã nói vào `voice/reference.txt`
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

## 6) Ghi chú hiệu năng

Đây là bản MVP kiểu push-to-talk: bạn nói xong, nhấn dừng, hệ thống mới chạy STT → LLM → TTS. Nó chưa phải full-duplex streaming. Bản này ưu tiên dễ cài và ổn định trên Mac.

Để nâng cấp realtime:
1. Thêm VAD để tự chốt câu khi im lặng 500–800 ms.
2. Gửi audio frame qua WebSocket thay vì đợi MediaRecorder dừng.
3. Stream token Ollama và gom thành câu ngắn.
4. Gọi TTS theo từng câu; phát audio chunk ngay khi sẵn sàng.
5. Thêm interrupt/barge-in để người học có thể ngắt AI khi đang nói.

Qwen3-TTS Base được dùng để voice cloning qua `ref_audio` + `ref_text`. API MLX-Audio có thể thay đổi theo phiên bản; nếu `model.generate()` báo sai tham số, kiểm tra quickstart hiện hành tại:
https://github.com/Neywa-Labs/mlx-audio/blob/main/docs/getting-started/quickstart-python.md

## 7) Troubleshooting

- Microphone bị chặn: cấp quyền Microphone cho Terminal/browser trong macOS Settings.
- `ffmpeg not found`: chạy `brew install ffmpeg`.
- Ollama connection refused: mở Ollama app hoặc chạy `ollama serve`.
- Model load lỗi / thiếu RAM: chỉ chạy một tác vụ audio lớn tại một thời điểm; đóng app nặng và dùng model 8-bit.
- TTS không khớp giọng: dùng reference clip sạch hơn và transcript chính xác hơn.

## Cấu trúc

```text
english_tutor_local/
├── app.py
├── requirements.txt
├── .env.example
├── README.md
├── voice/
│   ├── reference.wav       # bạn tự thêm
│   └── reference.txt       # bạn tự thêm
├── outputs/
└── static/
    └── index.html
```
