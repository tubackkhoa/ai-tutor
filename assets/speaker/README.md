# Speaker model

`redimnet2_b3_vi.onnx` turns speech (16 kHz mono) into 192 numbers that describe
the voice, for recognizing the owner (`tutor/adapters/identity/onnx_speaker.py`).

- Weights: `b3-vb2+vox2+cnc2_v0-lm.pt`, release v1.0.0 of
  https://github.com/PalabraAI/redimnet2 (MIT, see `LICENSE`), exported to ONNX.
  They were trained on VoxBlink2, VoxCeleb2 and CN-Celeb2; check the terms of
  those datasets before selling a product.
- One step was added: the average voice of 133 Vietnamese speakers from Common
  Voice 22 (CC0) is subtracted, so voices spread out more. No single speaker can
  be read back from it.
- Changing this file changes every stored voice sample: change `model_id` too.
- SHA-256: `bbaea773fc05d12e3602a180c72be44e3d631481d8d65df402f2db3809dfaa34`
