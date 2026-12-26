const WORKLET_CODE = `
  class VADProcessor extends AudioWorkletProcessor {
    process(inputs) {
      const input = inputs[0];
      if (input && input[0] && input[0].length > 0) {
        const copy = new Float32Array(input[0]);
        this.port.postMessage(copy, [copy.buffer]);
      }
      return true;
    }
  }
  registerProcessor('vad-processor', VADProcessor);
`;

export class MicrophoneCapture {
  constructor(onFrame) {
    this.onFrame = onFrame;
    this.context = null;
    this.stream = null;
    this.source = null;
    // The microphone passes voiceGate, then inputBus; the test page adds its
    // simulated sounds to inputBus. Both have gain 1 otherwise.
    this.voiceGate = null;
    this.inputBus = null;
    this.workletNode = null;
    this.scriptNode = null;
    this.gainNode = null;
    this.onStarted = null;
    this.onStopping = null;
  }

  async start() {
    if (this.stream) return;

    if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
      throw new Error('MICROPHONE_SECURE_CONTEXT_REQUIRED');
    }

    this.stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: { ideal: 1 },
        echoCancellation: { ideal: true },
        noiseSuppression: { ideal: true },
        autoGainControl: { ideal: true }
      }
    });

    const AudioContext = window.AudioContext || window.webkitAudioContext;
    try {
      this.context = new AudioContext({ sampleRate: 16000 });
    } catch (_) {
      this.context = new AudioContext();
    }

    await this.context.resume();
    if (this.context.state !== 'running') {
      throw new Error(
        'Chromium chưa thể khởi động xử lý âm thanh. Hãy chạm nút micro để thử lại.'
      );
    }

    this.source = this.context.createMediaStreamSource(this.stream);
    this.gainNode = this.context.createGain();
    this.gainNode.gain.value = 0;
    this.voiceGate = this.context.createGain();
    this.inputBus = this.context.createGain();
    this.source.connect(this.voiceGate);
    this.voiceGate.connect(this.inputBus);

    if (!(await this._attachWorklet())) {
      this._attachScriptProcessor();
    }
    this.onStarted?.();
  }

  /** Mix a node of this capture's context into what DORA hears. */
  attachSim(node) {
    node.connect(this.inputBus);
  }

  /** Send the microphone, and only the microphone, through a node. */
  insertVoiceEffect(node) {
    this.voiceGate.disconnect();
    this.voiceGate.connect(node);
    node.connect(this.inputBus);
  }

  stop() {
    if (this.context) this.onStopping?.();
    this.workletNode?.disconnect();
    this.scriptNode?.disconnect();
    this.gainNode?.disconnect();
    this.inputBus?.disconnect();
    this.voiceGate?.disconnect();
    this.source?.disconnect();
    this.stream?.getTracks().forEach((track) => track.stop());
    this.context?.close().catch(() => {});

    this.context = null;
    this.stream = null;
    this.source = null;
    this.voiceGate = null;
    this.inputBus = null;
    this.workletNode = null;
    this.scriptNode = null;
    this.gainNode = null;
  }

  async resume() {
    if (this.context && this.context.state !== 'running') {
      await this.context.resume();
    }
  }

  isTrackLive() {
    const track = this.stream?.getAudioTracks?.()[0];
    return Boolean(track && track.readyState === 'live');
  }

  async _attachWorklet() {
    if (!this.context.audioWorklet) return false;

    try {
      const blobUrl = URL.createObjectURL(
        new Blob([WORKLET_CODE], { type: 'application/javascript' })
      );
      try {
        await this.context.audioWorklet.addModule(blobUrl);
      } finally {
        URL.revokeObjectURL(blobUrl);
      }

      this.workletNode = new AudioWorkletNode(
        this.context,
        'vad-processor'
      );
      this.workletNode.port.onmessage = (event) => {
        // Frames already on their way still arrive after stop().
        if (this.context) this.onFrame(event.data, this.context.sampleRate);
      };
      this.inputBus.connect(this.workletNode);
      this.workletNode.connect(this.gainNode);
      this.gainNode.connect(this.context.destination);
      return true;
    } catch (error) {
      console.warn('AudioWorklet fallback to ScriptProcessor:', error);
      return false;
    }
  }

  _attachScriptProcessor() {
    this.scriptNode = this.context.createScriptProcessor(2048, 1, 1);
    this.scriptNode.onaudioprocess = (event) => {
      if (!this.context) return;
      const input = event.inputBuffer.getChannelData(0);
      this.onFrame(new Float32Array(input), this.context.sampleRate);
    };
    this.inputBus.connect(this.scriptNode);
    this.scriptNode.connect(this.gainNode);
    this.gainNode.connect(this.context.destination);
  }
}

export function microphoneErrorMessage(error) {
  const name = error?.name || '';
  if (name === 'NotAllowedError' || name === 'PermissionDeniedError') {
    return 'Bạn đã chặn quyền microphone. Hãy mở cài đặt trang trong Chromium, cho phép Microphone rồi tải lại trang.';
  }
  if (name === 'NotFoundError' || name === 'DevicesNotFoundError') {
    return 'Không tìm thấy microphone trên thiết bị.';
  }
  if (name === 'NotReadableError' || name === 'TrackStartError') {
    return 'Microphone đang được ứng dụng khác sử dụng hoặc không thể khởi động. Hãy đóng ứng dụng đang dùng mic rồi thử lại.';
  }
  if (name === 'OverconstrainedError') {
    return 'Thiết bị không hỗ trợ cấu hình microphone yêu cầu. Hãy thử lại với cấu hình âm thanh mặc định.';
  }
  if (!window.isSecureContext) {
    return 'Microphone cần HTTPS (hoặc localhost). Hãy mở ứng dụng bằng địa chỉ HTTPS.';
  }
  return (
    error?.message ||
    'Không thể truy cập microphone. Hãy kiểm tra quyền Microphone của Chromium.'
  );
}
