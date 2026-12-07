import { MicrophoneCapture, microphoneErrorMessage } from './audio/capture.js';
import { PcmPlayback } from './audio/playback.js';
import { VadDetector } from './audio/vad.js';
import { ConversationStore, PromptStore } from './state/store.js';
import { TurnSocketClient } from './transport/turn_socket.js';
import { TutorView } from './ui/view.js';

const view = new TutorView();
const conversation = new ConversationStore();
const prompts = new PromptStore();
const vad = new VadDetector();

let sessionActive = false;
let micPaused = false;
let isProcessingTurn = false;
let isAISpeaking = false;
let echoGuardUntil = 0;
let pageIsVisible = !document.hidden;
let interruptionNoticeShown = false;

let currentUserTranscript = '';
let currentStreamedText = '';
let currentUserBubble = null;
let currentAiBubble = null;
let currentTtsInitialized = false;
let currentTtsFinished = false;

const playback = new PcmPlayback({
  onProgress: (percent) => view.setTtsProgress(percent),
  onEnded: onTTSFullyEnded
});

const capture = new MicrophoneCapture(processMicFrame);

const turnSocket = new TurnSocketClient({
  shouldRetry: () => sessionActive,
  onRetry: () => {
    view.setStatus('Mất kết nối lúc bắt đầu. Đang thử kết nối lại...', 'busy');
    refreshSessionUI();
  },
  onEmptyTranscript: () => {
    isProcessingTurn = false;
    if (sessionActive) {
      view.setStatus(
        'Phiên đang bật. Hãy nói tiếng Anh tự nhiên.',
        'listening'
      );
    } else {
      view.setStatus('Không nhận diện được lời nói.');
    }
    refreshSessionUI();
  },
  onTranscript: (text) => {
    currentUserTranscript = text;
    currentUserBubble = view.appendMessage('user', currentUserTranscript);
    currentAiBubble = view.appendMessage('ai', '...');
    view.setStatus('AI đang suy nghĩ & trả lời...', 'busy');
  },
  onTextDelta: (delta) => {
    currentStreamedText += delta;
    if (currentAiBubble) {
      currentAiBubble.textContent = currentStreamedText;
      view.scrollConversationToBottom();
    }
  },
  onTextDone: (message) => {
    const finalReply = message.reply || currentStreamedText;
    if (currentAiBubble) {
      currentAiBubble.textContent = finalReply;
      view.scrollConversationToBottom();
    }

    conversation.appendTurn(currentUserTranscript, finalReply);
    isProcessingTurn = false;
    refreshSessionUI();
  },
  onTtsStart: async (sampleRate) => {
    try {
      await playback.start(sampleRate);
      currentTtsInitialized = true;
      isAISpeaking = true;
      view.setStatus('AI đang trả lời bằng giọng nói...', 'busy');
      view.setTtsState('Đang phát giọng AI...');
      view.stopAudioBtn.disabled = false;
      refreshSessionUI();
    } catch (error) {
      isProcessingTurn = false;
      isAISpeaking = false;
      view.setStatus(
        error?.message || 'Không thể khởi động phát âm thanh trên Safari.',
        'error'
      );
      view.setTtsState('Hãy chạm nút micro để bật lại âm thanh');
      refreshSessionUI();
    }
  },
  onAudio: (arrayBuffer) => {
    if (currentTtsInitialized) {
      playback.playChunk(arrayBuffer);
    }
  },
  onTtsDone: () => {
    isProcessingTurn = false;
    currentTtsFinished = true;
    if (currentTtsInitialized) {
      view.setTtsState('Đã tạo xong audio');
      playback.markStreamFinished();
    } else {
      view.setTtsState('Không có nội dung tiếng Anh để đọc');
      onTTSFullyEnded();
    }
  },
  onError: (type, message) => {
    if (type === 'tts_error') {
      view.setTtsState(`TTS gặp lỗi: ${message}`);
      onTTSFullyEnded();
      return;
    }

    isProcessingTurn = false;
    view.setStatus(`Lỗi: ${message}`, 'error');
    refreshSessionUI();
  },
  onProtocolError: (error) => {
    console.error('Invalid WebSocket message:', error);
    view.setStatus('Dữ liệu phản hồi từ máy chủ không hợp lệ.', 'error');
  },
  onSocketError: () => {
    isProcessingTurn = false;
    view.setStatus(
      'Lỗi kết nối WebSocket. Kiểm tra mạng và backend rồi thử lại.',
      'error'
    );
    refreshSessionUI();
  },
  onClose: ({ wasClean, opened, turnHadStarted }) => {
    isProcessingTurn = false;
    if (!currentTtsInitialized && isAISpeaking) {
      onTTSFullyEnded();
    }
    if (
      !wasClean &&
      !currentTtsFinished &&
      (!turnHadStarted || opened) &&
      sessionActive
    ) {
      view.setStatus(
        'Kết nối bị gián đoạn. Hãy nói lại để gửi lượt mới.',
        'error'
      );
    }
    refreshSessionUI();
  }
});

function refreshSessionUI() {
  view.refreshSessionUI({
    sessionActive,
    micPaused,
    vadState: vad.state,
    isProcessingTurn,
    isAISpeaking,
    bargeInEnabled: view.bargeInToggle.checked
  });
}

async function checkBackend() {
  try {
    const response = await fetch('/api/health');
    if (!response.ok) throw new Error('Backend unavailable');
    const data = await response.json();

    if (data.default_system_prompt) {
      prompts.setDefault(data.default_system_prompt);
      view.systemPromptInput.value = prompts.activePrompt;
      view.updatePromptBadge(prompts.isCustom);
    }

    if (!data.ollama) {
      view.setStatus('Chưa kết nối được Ollama.', 'error');
    } else if (!data.voice_files_present) {
      view.setStatus('Ollama OK, nhưng thiếu voice/reference.wav.', 'error');
    } else {
      view.setStatus('Backend sẵn sàng. Nhấn micro để bắt đầu phiên.');
    }
  } catch (_) {
    view.setStatus('Không kết nối được backend.', 'error');
  }
}

async function startSession() {
  if (sessionActive) return;

  try {
    await capture.start();
    sessionActive = true;
    micPaused = false;
    vad.noiseFloor = 0.006;
    vad.smoothedRms = 0;
    vad.reset();

    view.setStatus('Phiên đang bật. Hãy nói tiếng Anh tự nhiên.', 'listening');
    refreshSessionUI();
  } catch (error) {
    stopSession();
    const message =
      error?.message === 'MICROPHONE_SECURE_CONTEXT_REQUIRED'
        ? 'Microphone cần HTTPS (hoặc localhost) và trình duyệt hỗ trợ getUserMedia.'
        : microphoneErrorMessage(error);
    view.setStatus(message, 'error');
    view.recordHint.textContent = message;
  }
}

function stopSession() {
  sessionActive = false;
  micPaused = false;
  abortActiveTurn();
  playback.stop(true);
  capture.stop();
  vad.reset();
  view.setStatus('Đã kết thúc phiên. Nhấn micro để bắt đầu lại.');
  refreshSessionUI();
}

function processMicFrame(rawFrame, sampleRate) {
  if (
    !sessionActive ||
    micPaused ||
    !pageIsVisible ||
    document.hidden ||
    !rawFrame?.length
  ) {
    return;
  }

  const now = Date.now();
  const blocked =
    isProcessingTurn ||
    now < echoGuardUntil ||
    (isAISpeaking && !view.bargeInToggle.checked);

  const result = vad.processFrame(rawFrame, sampleRate, {
    sensitivity: view.sensitivitySlider.value,
    silenceMs: Number(view.silenceSlider.value),
    isAISpeaking,
    allowBargeIn: view.bargeInToggle.checked,
    blocked
  });

  view.setMeter(result.level, vad.state === 'speaking');
  if (result.ignored) return;

  if (result.bargeIn) {
    abortActiveTurn();
    playback.stop(false);
  }

  if (result.speechStarted) {
    view.setStatus('Đang nghe bạn nói...', 'speaking');
    refreshSessionUI();
  }

  if (result.utteranceReady) {
    sendTurnStreaming(result.utteranceReady);
  }
}

function commitUtterance(force = false) {
  const wavBuffer = vad.commit(force);
  if (!wavBuffer) {
    if (sessionActive) {
      view.setStatus(
        'Phiên đang bật. Hãy nói tiếng Anh tự nhiên.',
        'listening'
      );
      refreshSessionUI();
    }
    return;
  }

  sendTurnStreaming(wavBuffer);
}

function sendTurnStreaming(wavBuffer) {
  abortActiveTurn();
  playback.stop(false);

  currentUserTranscript = '';
  currentStreamedText = '';
  currentUserBubble = null;
  currentAiBubble = null;
  currentTtsInitialized = false;
  currentTtsFinished = false;
  isProcessingTurn = true;

  view.setStatus('Đang nhận diện giọng nói...', 'busy');
  refreshSessionUI();
  turnSocket.start({
    history: conversation.history,
    systemPrompt: prompts.requestPrompt,
    audio: wavBuffer,
    filename: 'vad.wav'
  });
}

function abortActiveTurn() {
  turnSocket.abort();
  isProcessingTurn = false;
}

function onTTSFullyEnded() {
  isAISpeaking = false;
  echoGuardUntil = Date.now() + 180;

  if (sessionActive) {
    view.setStatus('Phiên đang bật. Mời bạn nói tiếp.', 'listening');
  } else {
    view.setStatus('Hoàn tất.');
  }
  refreshSessionUI();
}

function stopAudio() {
  abortActiveTurn();
  playback.stop(false);
  view.setTtsState('Đã dừng phát');
  onTTSFullyEnded();
}

view.togglePromptBtn.addEventListener('click', () => {
  view.promptPanel.classList.toggle('open');
});

view.systemPromptInput.addEventListener('input', () => {
  view.promptSaveNote.textContent = 'Có thay đổi chưa lưu';
});

view.savePromptBtn.addEventListener('click', () => {
  const active = prompts.save(view.systemPromptInput.value);
  view.systemPromptInput.value = active;
  view.promptSaveNote.textContent =
    'Đã lưu! Sẽ dùng cho lượt nói tiếp theo.';
  view.updatePromptBadge(prompts.isCustom);
});

view.resetPromptBtn.addEventListener('click', () => {
  const active = prompts.reset();
  view.systemPromptInput.value = active;
  view.promptSaveNote.textContent = 'Đã khôi phục mặc định.';
  view.updatePromptBadge(false);
});

view.silenceSlider.addEventListener('input', () => {
  view.silenceValue.textContent = `${(
    Number(view.silenceSlider.value) / 1000
  ).toFixed(1)}s`;
});

view.sensitivitySlider.addEventListener('input', () => {
  view.sensitivityValue.textContent = view.sensitivitySlider.value;
});

view.bargeInToggle.addEventListener('change', refreshSessionUI);

view.sessionBtn.addEventListener('click', () => {
  if (sessionActive) {
    stopSession();
  } else {
    playback.unlockFromGesture();
    startSession();
  }
});

view.pauseMicBtn.addEventListener('click', () => {
  if (!sessionActive) return;
  micPaused = !micPaused;
  vad.reset();
  if (micPaused) {
    view.setStatus('Mic đang tạm dừng.');
  } else {
    view.setStatus('Phiên đang bật. Hãy nói tiếng Anh tự nhiên.', 'listening');
  }
  refreshSessionUI();
});

view.sendNowBtn.addEventListener('click', () => {
  if (!sessionActive || isProcessingTurn) return;
  commitUtterance(true);
});

view.stopAudioBtn.addEventListener('click', stopAudio);

view.clearBtn.addEventListener('click', () => {
  abortActiveTurn();
  playback.stop(false);
  conversation.clear();
  view.clearConversation();
  view.setTtsState('Chưa phát âm thanh');
  view.setTtsProgress(0);

  if (sessionActive) {
    view.setStatus('Đã xóa hội thoại. Phiên vẫn đang bật.', 'listening');
  } else {
    view.setStatus('Đã xóa hội thoại.');
  }
  refreshSessionUI();
});

document.addEventListener('visibilitychange', async () => {
  pageIsVisible = !document.hidden;
  if (!pageIsVisible) {
    vad.reset();
    interruptionNoticeShown = true;
    return;
  }

  if (!sessionActive) return;
  if (!capture.isTrackLive()) {
    view.setStatus(
      'Microphone đã bị ngắt khi Safari ở nền. Hãy dừng và bắt đầu lại phiên.',
      'error'
    );
    view.recordHint.textContent =
      'iPhone có thể ngắt microphone khi chuyển ứng dụng hoặc khóa màn hình.';
    return;
  }

  try {
    await capture.resume();
    await playback.resumeIfSuspended();
    view.setStatus(
      'Đã quay lại phiên. Hãy nói tiếng Anh tự nhiên.',
      'listening'
    );
  } catch (_) {
    view.setStatus(
      'Không thể khôi phục âm thanh tự động. Hãy chạm nút micro để thử lại.',
      'error'
    );
  }

  if (interruptionNoticeShown) {
    interruptionNoticeShown = false;
    refreshSessionUI();
  }
});

window.addEventListener('pageshow', () => {
  pageIsVisible = true;
});

window.addEventListener('pagehide', () => {
  pageIsVisible = false;
  vad.reset();
});

window.addEventListener('beforeunload', () => {
  stopSession();
});

refreshSessionUI();
checkBackend();
