function newFrameId() {
  return globalThis.crypto?.randomUUID?.() ||
    `frame-${Date.now()}-${Math.random().toString(16).slice(2)}`;
}

export class CameraManager {
  constructor({
    video,
    onModeChange = () => {},
    onLiveFrame = () => {},
    onError = () => {}
  }) {
    this.video = video;
    this.onModeChange = onModeChange;
    this.onLiveFrame = onLiveFrame;
    this.onError = onError;
    this.mode = 'off';
    this.stream = null;
    this.liveTimer = null;
    this.lastLiveSignature = null;
    this.liveBusy = false;
  }

  async enableReady() {
    await this._ensureStream();
    this._setMode('ready');
  }

  async enableLive(intervalSeconds) {
    await this._ensureStream();
    clearInterval(this.liveTimer);
    this.lastLiveSignature = null;
    this.liveTimer = setInterval(() => {
      this._sampleLiveFrame();
    }, Math.max(2, intervalSeconds) * 1000);
    this._setMode('live');
  }

  async disable() {
    clearInterval(this.liveTimer);
    this.liveTimer = null;
    this.lastLiveSignature = null;
    this.video.srcObject = null;
    this.stream?.getTracks().forEach((track) => track.stop());
    this.stream = null;
    this._setMode('off');
  }

  async setLiveInterval(intervalSeconds) {
    if (this.mode !== 'live') return;
    await this.enableLive(intervalSeconds);
  }

  isReady() {
    return Boolean(
      this.mode !== 'off' &&
      this.stream?.getVideoTracks?.()[0]?.readyState === 'live'
    );
  }

  capture({ source = 'camera', maxWidth = 960, quality = 0.72 } = {}) {
    if (!this.isReady() || this.video.readyState < 2) {
      throw new Error('Camera chưa sẵn sàng để chụp ảnh.');
    }
    return this._frameAttachment(source, maxWidth, quality);
  }

  async _ensureStream() {
    if (this.isReady()) return;
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error('Trình duyệt không hỗ trợ camera.');
    }
    try {
      this.stream = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: { ideal: 'user' },
          width: { ideal: 1280 },
          height: { ideal: 720 }
        },
        audio: false
      });
      this.video.srcObject = this.stream;
      await this.video.play();
    } catch (error) {
      this.stream?.getTracks().forEach((track) => track.stop());
      this.stream = null;
      this._setMode('off');
      this.onError(error);
      throw error;
    }
  }

  _frameAttachment(source, maxWidth, quality) {
    const width = this.video.videoWidth;
    const height = this.video.videoHeight;
    if (!width || !height) {
      throw new Error('Chưa nhận được khung hình từ camera.');
    }
    const scale = Math.min(1, maxWidth / width);
    const canvas = document.createElement('canvas');
    canvas.width = Math.max(1, Math.round(width * scale));
    canvas.height = Math.max(1, Math.round(height * scale));
    const context = canvas.getContext('2d', { alpha: false });
    context.drawImage(this.video, 0, 0, canvas.width, canvas.height);
    const dataUrl = canvas.toDataURL('image/jpeg', quality);
    return {
      id: newFrameId(),
      mime_type: 'image/jpeg',
      data: dataUrl.split(',')[1],
      source,
      captured_at: Date.now(),
      width: canvas.width,
      height: canvas.height
    };
  }

  _sampleLiveFrame() {
    if (
      this.mode !== 'live' ||
      this.liveBusy ||
      !this.isReady() ||
      this.video.readyState < 2
    ) {
      return;
    }
    const signature = this._frameSignature();
    if (
      this.lastLiveSignature &&
      signatureSimilarity(this.lastLiveSignature, signature) < 0.08
    ) {
      return;
    }
    this.lastLiveSignature = signature;
    this.liveBusy = true;
    try {
      const frame = this.capture({ source: 'live', maxWidth: 768, quality: 0.65 });
      Promise.resolve(this.onLiveFrame(frame)).finally(() => {
        this.liveBusy = false;
      });
    } catch (error) {
      this.liveBusy = false;
      this.onError(error);
    }
  }

  _frameSignature() {
    const canvas = document.createElement('canvas');
    canvas.width = 32;
    canvas.height = 18;
    const context = canvas.getContext('2d', { alpha: false });
    context.drawImage(this.video, 0, 0, canvas.width, canvas.height);
    const pixels = context.getImageData(0, 0, canvas.width, canvas.height).data;
    const values = [];
    for (let index = 0; index < pixels.length; index += 4) {
      values.push(
        (pixels[index] + pixels[index + 1] + pixels[index + 2]) / 765
      );
    }
    return Float32Array.from(values);
  }

  _setMode(mode) {
    this.mode = mode;
    this.onModeChange(mode);
  }
}

function signatureSimilarity(left, right) {
  let difference = 0;
  const length = Math.min(left.length, right.length);
  for (let index = 0; index < length; index++) {
    difference += Math.abs(left[index] - right[index]);
  }
  return length ? difference / length : 0;
}

export function cameraErrorMessage(error) {
  const name = error?.name || '';
  if (name === 'NotAllowedError' || name === 'PermissionDeniedError') {
    return 'Bạn đã chặn quyền camera. Hãy cấp quyền Camera cho trang này hoặc dùng ảnh tải lên.';
  }
  if (name === 'NotFoundError' || name === 'DevicesNotFoundError') {
    return 'Không tìm thấy camera. Bạn có thể tải ảnh lên thay thế.';
  }
  if (name === 'NotReadableError' || name === 'TrackStartError') {
    return 'Camera đang được ứng dụng khác sử dụng. Hãy đóng ứng dụng đó hoặc tải ảnh lên.';
  }
  return error?.message || 'Không thể mở camera.';
}

