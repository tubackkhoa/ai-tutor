import { MicrophoneCapture, microphoneErrorMessage } from './audio/capture.js';
import { PcmPlayback } from './audio/playback.js';
import { VadDetector } from './audio/vad.js';
import { CameraManager, cameraErrorMessage } from './camera/manager.js';
import { VisualContextCache } from './camera/context.js';
import {
  attachmentDataUrl,
  imageFileToAttachment
} from './camera/upload.js';
import { AgentClient } from './agents/client.js';
import { MemoryClient } from './memory/client.js';
import {
  AgentSelection,
  DEFAULT_AGENT_ID,
  isScenarioAgent,
  pickAgent
} from './state/agent_state.js';
import { ConversationStore, PromptStore } from './state/store.js';
import {
  microphoneGate,
  shouldAbortForSpeechStart
} from './state/turn_control.js';
import { TurnSocketClient } from './transport/turn_socket.js';
import { observeLiveFrame } from './transport/vision_api.js';
import { AgentPanelView } from './ui/agent_panel.js';
import { TutorView } from './ui/view.js';

const view = new TutorView();
const conversation = new ConversationStore({ storage: window.localStorage });
const prompts = new PromptStore();
const vad = new VadDetector();
const memoryClient = new MemoryClient();
const visualContext = new VisualContextCache({ ttlMs: 90000, maxItems: 3 });
const agentView = new AgentPanelView();
const agentClient = new AgentClient();
const agentSelection = new AgentSelection({ storage: window.localStorage });
let agents = [];
let activeAgent = null;

let sessionActive = false;
let micPaused = false;
let isProcessingTurn = false;
let isAISpeaking = false;
let echoGuardUntil = 0;
let pageIsVisible = !document.hidden;
let interruptionNoticeShown = false;
let retryAllowed = false;

let currentUserTranscript = '';
let currentStreamedText = '';
let currentUserBubble = null;
let currentAiBubble = null;
let currentTtsInitialized = false;
let currentTtsFinished = false;
let pendingAttachment = null;
let pendingVision = null;
let uploadForVision = false;
let liveVisualContext = null;
let liveVisualUpdatedAt = null;
let liveVisionBusy = false;

const playback = new PcmPlayback({
  onProgress: (percent) => view.setTtsProgress(percent),
  onEnded: onTTSFullyEnded
});

const capture = new MicrophoneCapture(processMicFrame);
const camera = new CameraManager({
  video: view.cameraPreview,
  onModeChange: handleCameraModeChange,
  onLiveFrame: handleLiveVisionFrame,
  onError: (error) => {
    view.setCameraState(camera.mode, cameraErrorMessage(error));
  }
});

const turnSocket = new TurnSocketClient({
  shouldRetry: () => retryAllowed,
  onRetry: () => {
    view.setStatus('Mất kết nối lúc bắt đầu. Đang thử kết nối lại...', 'busy');
    refreshSessionUI();
  },
  onEmptyTranscript: () => {
    isProcessingTurn = false;
    retryAllowed = false;
    view.setTextBusy(false);
    if (sessionActive) {
      view.setStatus(
        'Phiên đang bật. Hãy nói tiếng Anh hoặc tiếng Việt.',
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
    currentAiBubble = view.appendMessage('ai', '', { pending: true });
    view.setStatus('AI đang suy nghĩ & trả lời...', 'busy');
  },
  onTextDelta: (delta) => {
    // A scenario agent's greeting streams without a transcript first.
    if (!currentAiBubble) {
      currentAiBubble = view.appendMessage('ai', '', { pending: true });
    }
    currentStreamedText += delta;
    scheduleReplyRender();
  },
  onAgentStep: (step) => {
    agentView.addStep(step);
  },
  onTextDone: (message) => {
    const finalReply = message.reply || currentStreamedText;
    view.setActiveModel(message.model_used);
    view.setBehaviorState(
      message.behavior_mode,
      message.screen_expression,
      message.active_capabilities
    );
    cancelReplyRender();
    if (!currentAiBubble && finalReply) {
      currentAiBubble = view.appendMessage('ai', '', { pending: true });
    }
    view.setMessageText(currentAiBubble, finalReply);

    if (currentUserTranscript) {
      conversation.appendTurn(currentUserTranscript, finalReply);
    } else {
      conversation.appendAssistant(finalReply);
    }
    if (isScenarioAgent(activeAgent)) {
      if (message.agent_stage) agentView.setStage(message.agent_stage);
      loadTickets();
    } else {
      scheduleMemoryRefresh();
    }
    isProcessingTurn = false;
    retryAllowed = false;
    view.setTextBusy(false);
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
        error?.message || 'Không thể khởi động phát âm thanh trên Chromium.',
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
    retryAllowed = false;
    view.setTextBusy(false);
    currentTtsFinished = true;
    if (currentTtsInitialized) {
      view.setTtsState('Đã tạo xong audio');
      playback.markStreamFinished();
    } else {
      view.setTtsState('Không có nội dung phù hợp để đọc');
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
    retryAllowed = false;
    view.setTextBusy(false);
    view.hideVisionPrompt();
    cancelReplyRender();
    if (currentAiBubble && !currentStreamedText) {
      view.setMessageText(currentAiBubble, `Không thể trả lời: ${message}`, {
        error: true
      });
    } else if (!currentAiBubble) {
      view.setMessageText(
        view.appendMessage('ai', '', { pending: true }),
        `Không thể trả lời: ${message}`,
        { error: true }
      );
    }
    view.setStatus(`Lỗi: ${message}`, 'error');
    refreshSessionUI();
  },
  onProtocolError: (error) => {
    console.error('Invalid WebSocket message:', error);
    view.setStatus('Dữ liệu phản hồi từ máy chủ không hợp lệ.', 'error');
  },
  onVisionRequest: handleVisionRequest,
  onSocketError: () => {
    isProcessingTurn = false;
    retryAllowed = false;
    view.setTextBusy(false);
    view.setStatus(
      'Lỗi kết nối WebSocket. Kiểm tra mạng và backend rồi thử lại.',
      'error'
    );
    refreshSessionUI();
  },
  onClose: ({ wasClean, opened, turnHadStarted }) => {
    isProcessingTurn = false;
    retryAllowed = false;
    view.setTextBusy(false);
    clearPendingVisionRequest();
    if (
      isAISpeaking &&
      (!currentTtsInitialized || !playback.isPlaying)
    ) {
      playback.stop(false);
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

// Streamed tokens can arrive faster than the display refreshes; render the
// accumulated reply once per animation frame instead of once per token.
let replyRenderFrame = 0;

function scheduleReplyRender() {
  if (replyRenderFrame || !currentAiBubble) return;
  replyRenderFrame = requestAnimationFrame(() => {
    replyRenderFrame = 0;
    view.setMessageText(currentAiBubble, currentStreamedText);
  });
}

function cancelReplyRender() {
  cancelAnimationFrame(replyRenderFrame);
  replyRenderFrame = 0;
}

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
    view.setMemoryMode(data.memory_reasoning);
    if (data.visual_context_ttl_seconds) {
      visualContext.ttlMs = data.visual_context_ttl_seconds * 1000;
    }
    view.setActiveModel(
      `${data.llm_model || 'LLM'} / ${data.vision_model || 'VISION'}`
    );

    if (data.default_system_prompt) {
      prompts.setDefault(data.default_system_prompt);
      view.systemPromptInput.value = prompts.activePrompt;
      view.updatePromptBadge(prompts.isCustom);
    }

    if (!data.llm) {
      view.setStatus(
        `Chưa kết nối được ${data.llm_provider || 'LLM'} (${data.llm_model || 'unknown model'}).`,
        'error'
      );
    } else if (!data.voice_files_present) {
      view.setStatus(
        data.tts_error
          ? `TTS lỗi: ${data.tts_error}`
          : 'Thiếu model giọng Piper tiếng Anh hoặc tiếng Việt.',
        'error'
      );
    } else if (!data.stt_available) {
      view.setStatus(
        data.stt_error
          ? `STT lỗi: ${data.stt_error}`
          : 'Thiếu hoặc chưa tải model STT multilingual.',
        'error'
      );
    } else {
      view.setStatus('Backend sẵn sàng. Nhấn micro để bắt đầu phiên.');
    }
  } catch (_) {
    view.setStatus('Không kết nối được backend.', 'error');
  }
}

function handleCameraModeChange(mode) {
  const labels = {
    off: 'Camera đang tắt. Không có khung hình nào được gửi.',
    ready: 'Camera sẵn sàng cục bộ. Chỉ chụp khi hội thoại cần hình ảnh.',
    live: 'Live Vision đang gửi các khung hình đã chọn để phân tích.'
  };
  view.setCameraState(mode, labels[mode]);
  if (mode === 'off') {
    visualContext.clear();
    liveVisualContext = null;
    liveVisualUpdatedAt = null;
  }
}

async function enableCameraReady() {
  try {
    await camera.enableReady();
    await finishPendingVisionFromCamera();
    view.setStatus('Camera Ready. Camera chỉ chụp khi bạn hỏi về hình ảnh.');
  } catch (error) {
    view.setStatus(cameraErrorMessage(error), 'error');
  }
}

async function enableLiveVision() {
  try {
    const interval = Number(view.liveVisionInterval.value);
    await camera.enableLive(interval);
    await finishPendingVisionFromCamera();
    view.setStatus(
      `Live Vision đang bật. Phân tích khung hình thay đổi mỗi ${interval} giây.`,
      'busy'
    );
  } catch (error) {
    view.setStatus(cameraErrorMessage(error), 'error');
  }
}

async function disableCamera() {
  await camera.disable();
  liveVisualContext = null;
  liveVisualUpdatedAt = null;
  view.setStatus('Đã tắt camera và xóa bộ nhớ khung hình tạm thời.');
}

async function handleLiveVisionFrame(frame) {
  visualContext.add(frame);
  if (liveVisionBusy) return;
  liveVisionBusy = true;
  try {
    const observation = await observeLiveFrame({
      conversationId: conversation.id,
      image: frame,
      question:
        'Describe the important visible details briefly and accurately.',
      priorContext: liveVisualContext
    });
    liveVisualContext = observation.summary;
    liveVisualUpdatedAt = observation.captured_at;
    view.setCameraState(
      'live',
      `Live Vision vừa phân tích ${new Date(
        observation.captured_at
      ).toLocaleTimeString()}: ${observation.summary}`
    );
  } catch (error) {
    view.setCameraState(
      'live',
      `Live Vision gặp lỗi: ${error.message}`
    );
  } finally {
    liveVisionBusy = false;
  }
}

async function captureForVisionRequest(request) {
  if (!camera.isReady()) {
    await camera.enableReady();
  }
  const frame = camera.capture({ source: 'camera', maxDimension: 960 });
  const images = [frame].slice(0, request.max_images || 1);
  visualContext.add(images);
  return images;
}

async function handleVisionRequest(request) {
  const cached = visualContext.select({
    preferRecent: request.prefer_recent,
    maxAgeMs: request.max_age_ms,
    maxImages: request.max_images
  });
  if (cached.length) {
    turnSocket.respondToVision(request.request_id, { images: cached });
    return;
  }

  if (camera.mode !== 'off') {
    try {
      const images = await captureForVisionRequest(request);
      turnSocket.respondToVision(request.request_id, { images });
      return;
    } catch (error) {
      view.setStatus(cameraErrorMessage(error), 'error');
    }
  }

  view.showVisionPrompt(
    `${request.message} ${request.reason || ''}`.trim()
  );
  return new Promise((resolve) => {
    const timeout = setTimeout(() => {
      finishPendingVision(
        [],
        'Hết thời gian chờ ảnh. Hãy thử lại với Camera Ready hoặc ảnh tải lên.'
      );
    }, Math.max(5000, (request.timeout_seconds || 30) * 1000 - 3000));
    pendingVision = { request, resolve, timeout };
  });
}

async function finishPendingVisionFromCamera() {
  if (!pendingVision || !camera.isReady()) return false;
  try {
    const images = await captureForVisionRequest(pendingVision.request);
    finishPendingVision(images);
    return true;
  } catch (error) {
    view.setStatus(cameraErrorMessage(error), 'error');
    return false;
  }
}

function finishPendingVision(images, unavailableReason = null) {
  if (!pendingVision) return;
  const pending = pendingVision;
  pendingVision = null;
  clearTimeout(pending.timeout);
  view.hideVisionPrompt();
  try {
    turnSocket.respondToVision(pending.request.request_id, {
      images,
      unavailableReason
    });
  } catch (_) {}
  pending.resolve();
}

function clearPendingVisionRequest() {
  if (!pendingVision) return;
  clearTimeout(pendingVision.timeout);
  pendingVision.resolve();
  pendingVision = null;
  view.hideVisionPrompt();
}

async function handleImageUpload(file) {
  if (!file) return;
  try {
    const attachment = await imageFileToAttachment(file);
    visualContext.add(attachment);
    if (uploadForVision && pendingVision) {
      finishPendingVision([attachment]);
    } else {
      pendingAttachment = attachment;
      view.setPendingImage(attachment, attachmentDataUrl(attachment));
    }
  } catch (error) {
    view.setStatus(error.message, 'error');
  } finally {
    uploadForVision = false;
    view.imageUploadInput.value = '';
  }
}

async function loadMemories() {
  try {
    const items = await memoryClient.list();
    view.renderMemories(items, {
      onEdit: editMemory,
      onDelete: deleteMemory,
      onDeleteName: deleteMemoriesByName
    });
  } catch (error) {
    view.memoryList.textContent = error.message;
  }
}

// Model-based retain finishes a moment after the reply; refresh an open
// memory panel so newly learned memories appear without a manual reload.
let memoryRefreshTimer = null;

function scheduleMemoryRefresh() {
  if (!view.memoryPanel.classList.contains('open')) return;
  clearTimeout(memoryRefreshTimer);
  memoryRefreshTimer = setTimeout(loadMemories, 4000);
}

async function reflectMemories() {
  view.reflectMemoryBtn.disabled = true;
  view.setStatus('DORA đang tổng hợp hồ sơ ký ức...', 'busy');
  try {
    const result = await memoryClient.reflect();
    view.setStatus(
      result.summary
        ? `Đã tổng hợp hồ sơ từ ${result.source_count} ký ức.`
        : 'Chưa có ký ức nào để tổng hợp.'
    );
    await loadMemories();
  } catch (error) {
    view.setStatus(error.message, 'error');
  } finally {
    view.reflectMemoryBtn.disabled = false;
  }
}

async function editMemory(memory) {
  const name = window.prompt('Tên / nhóm ký ức:', memory.name || '');
  const text = window.prompt('Chỉnh sửa ký ức:', memory.text);
  if (!text) return;
  try {
    await memoryClient.update(memory.id, {
      name: name === null ? memory.name : name.trim(),
      text: text.trim()
    });
    await loadMemories();
  } catch (error) {
    view.setStatus(error.message, 'error');
  }
}

async function saveMemory(event) {
  event.preventDefault();
  const text = view.memoryTextInput.value.trim();
  if (!text) return;
  try {
    await memoryClient.create({
      name: view.memoryNameInput.value.trim() || null,
      text,
      kind: view.memoryKindSelect.value
    });
    view.memoryNameInput.value = '';
    view.memoryTextInput.value = '';
    await loadMemories();
  } catch (error) {
    view.setStatus(error.message, 'error');
  }
}

async function deleteMemoriesByName(name) {
  if (!window.confirm(`Xóa toàn bộ ký ức thuộc tên "${name}"?`)) return;
  try {
    await memoryClient.deleteByName(name);
    await loadMemories();
  } catch (error) {
    view.setStatus(error.message, 'error');
  }
}

async function deleteMemory(memory) {
  if (!window.confirm(`Xóa ký ức này?\n\n${memory.text}`)) return;
  try {
    await memoryClient.delete(memory.id);
    await loadMemories();
  } catch (error) {
    view.setStatus(error.message, 'error');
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

    view.setStatus(
      'Phiên đang bật. Hãy nói tiếng Anh hoặc tiếng Việt.',
      'listening'
    );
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
  interruptPlayback();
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
  const gate = microphoneGate({
    isProcessingTurn,
    hasPendingVision: Boolean(pendingVision),
    isAISpeaking,
    bargeInEnabled: view.bargeInToggle.checked,
    echoBlocked: now < echoGuardUntil
  });

  const result = vad.processFrame(rawFrame, sampleRate, {
    sensitivity: view.sensitivitySlider.value,
    silenceMs: Number(view.silenceSlider.value),
    isAISpeaking,
    allowBargeIn: view.bargeInToggle.checked,
    blocked: gate.blocked
  });

  view.setMeter(result.level, vad.state === 'speaking');
  if (result.ignored) return;

  if (
    result.bargeIn ||
    shouldAbortForSpeechStart({
      visualWaitCanBeInterrupted: gate.visualWaitCanBeInterrupted,
      speechStarted: result.speechStarted
    })
  ) {
    abortActiveTurn();
    interruptPlayback();
  }

  if (result.speechStarted) {
    view.setStatus('Đang nghe bạn nói...', 'speaking');
    refreshSessionUI();
  }

  if (result.utteranceReady) {
    sendTurnStreaming(result.utteranceReady);
  } else if (result.speechDiscarded) {
    // Too short to be speech (cough, click, echo tail): go back to listening
    // visibly instead of showing "listening to you" forever.
    showIdleStatus();
  }
}

function commitUtterance(force = false) {
  const wavBuffer = vad.commit(force);
  if (!wavBuffer) {
    if (sessionActive) {
      view.setStatus(
        'Phiên đang bật. Hãy nói tiếng Anh hoặc tiếng Việt.',
        'listening'
      );
      refreshSessionUI();
    }
    return;
  }

  sendTurnStreaming(wavBuffer);
}

function sendTurnStreaming(wavBuffer) {
  const attachments = consumePendingAttachment();
  const supplementalText = view.messageInput.value.trim();
  if (supplementalText) view.messageInput.value = '';
  beginTurn({
    inputMode: 'audio',
    text: supplementalText || null,
    audio: wavBuffer,
    filename: 'vad.wav',
    attachments,
    status: 'Đang nhận diện giọng nói...'
  });
}

function sendTextTurn() {
  const text = view.messageInput.value.trim();
  const attachments = consumePendingAttachment();
  if (!text && !attachments.length) return;
  if (isProcessingTurn && !pendingVision) return;

  playback.unlockFromGesture();
  view.messageInput.value = '';
  beginTurn({
    inputMode: 'text',
    text: text || 'What is this?',
    audio: null,
    attachments,
    status: 'Đang xử lý tin nhắn...'
  });
}

function consumePendingAttachment() {
  const attachments = pendingAttachment ? [pendingAttachment] : [];
  pendingAttachment = null;
  view.setPendingImage(null);
  return attachments;
}

function beginTurn({
  inputMode,
  text,
  audio,
  filename = null,
  attachments,
  status
}) {
  abortActiveTurn();
  interruptPlayback();

  cancelReplyRender();
  currentUserTranscript = '';
  currentStreamedText = '';
  currentUserBubble = null;
  currentAiBubble = null;
  currentTtsInitialized = false;
  currentTtsFinished = false;
  isProcessingTurn = true;
  retryAllowed = true;

  view.setTextBusy(true);
  view.setStatus(status, 'busy');
  refreshSessionUI();
  const currentLiveContext = freshLiveVisualContext();
  turnSocket.start({
    inputMode,
    text,
    history: conversation.history,
    systemPrompt: prompts.requestPrompt,
    agentId: activeAgent?.id || DEFAULT_AGENT_ID,
    audio,
    filename,
    conversationId: conversation.id,
    attachments,
    cameraMode: camera.mode,
    liveVisualContext: currentLiveContext?.text || null,
    liveVisualUpdatedAt: currentLiveContext?.timestamp || null,
    // Lets "what color is it?" reuse a photo taken moments ago, while the
    // same words without a recent photo stay a general-knowledge question.
    recentVisualAgeMs: recentVisualAgeMs()
  });
}

function recentVisualAgeMs() {
  const latest = visualContext.latest();
  return latest ? Math.max(0, Date.now() - latest.captured_at) : null;
}

function freshLiveVisualContext() {
  if (
    !liveVisualContext ||
    !liveVisualUpdatedAt ||
    Date.now() - liveVisualUpdatedAt > 90000
  ) {
    liveVisualContext = null;
    liveVisualUpdatedAt = null;
    return null;
  }
  return {
    text: liveVisualContext,
    timestamp: liveVisualUpdatedAt
  };
}

function abortActiveTurn() {
  turnSocket.abort();
  isProcessingTurn = false;
  retryAllowed = false;
  view.setTextBusy(false);
  clearPendingVisionRequest();
}

function onTTSFullyEnded() {
  isAISpeaking = false;
  echoGuardUntil = Date.now() + 180;
  view.stopAudioBtn.disabled = true;
  showIdleStatus('Phiên đang bật. Mời bạn nói tiếp.');
}

// Stopping playback early never fires the natural "ended" callback, so the
// speaking flag must be cleared here. Leaving it set kept the microphone gate
// closed (barge-in off) after a barge-in, a typed message, or a failed turn,
// which made the session stop listening after the first exchange.
function interruptPlayback() {
  playback.stop(false);
  if (isAISpeaking) {
    isAISpeaking = false;
    view.stopAudioBtn.disabled = true;
    view.setTtsState('Đã dừng phát');
  }
}

function showIdleStatus(listeningText = 'Phiên đang bật. Hãy nói tiếng Anh hoặc tiếng Việt.') {
  if (isProcessingTurn) {
    view.setStatus('AI đang xử lý...', 'busy');
  } else if (isAISpeaking) {
    view.setStatus('AI đang trả lời bằng giọng nói...', 'busy');
  } else if (sessionActive && !micPaused) {
    view.setStatus(listeningText, 'listening');
  } else if (sessionActive) {
    view.setStatus('Mic đang tạm dừng.');
  } else {
    view.setStatus('Sẵn sàng. Nhấn micro hoặc nhập tin nhắn.');
  }
  refreshSessionUI();
}

async function loadAgents() {
  try {
    const data = await agentClient.list();
    agents = Array.isArray(data.agents) ? data.agents : [];
  } catch (error) {
    console.warn(error);
    agents = [];
  }
  if (!agents.length) return;
  const agent = pickAgent(agents, agentSelection.id);
  agentView.renderOptions(agents, agent.id);
  applyAgent(agent);
}

function applyAgent(agent) {
  activeAgent = agent;
  agentSelection.select(agent.id);
  const scenario = isScenarioAgent(agent);
  view.setAssistant(
    scenario ? (agent.mode === 'hotline' ? 'Tổng đài' : 'Trợ lý') : 'DORA',
    scenario
      ? agent.mode === 'hotline'
        ? 'Bấm GỌI LẠI để nghe lời chào của tổng đài, rồi nói hoặc nhập yêu cầu.'
        : 'Nói hoặc nhập yêu cầu, hoặc chọn một câu gợi ý bên dưới.'
      : null
  );
  agentView.renderAgent(agent, { onSuggestion: sendSuggestion });
  if (scenario) loadTickets();
}

// Switching agent or restarting starts a new conversation (and on the server
// a new session and ticket); the hotline answers with its greeting.
function startAgentConversation({ greet }) {
  abortActiveTurn();
  interruptPlayback();
  conversation.renew();
  view.clearConversation();
  agentView.clearActivity();
  if (greet && isScenarioAgent(activeAgent) && activeAgent.greeting) {
    playback.unlockFromGesture();
    beginTurn({
      inputMode: 'greeting',
      text: null,
      audio: null,
      attachments: [],
      status: 'Đang kết nối...'
    });
  } else {
    showIdleStatus();
  }
}

function sendSuggestion(text) {
  if (isProcessingTurn && !pendingVision) return;
  playback.unlockFromGesture();
  beginTurn({
    inputMode: 'text',
    text,
    audio: null,
    attachments: [],
    status: 'Đang xử lý yêu cầu...'
  });
}

async function loadTickets() {
  if (!isScenarioAgent(activeAgent)) return;
  try {
    agentView.renderTickets(await agentClient.tickets(activeAgent.id));
  } catch (error) {
    console.warn(error);
  }
}

function stopAudio() {
  abortActiveTurn();
  interruptPlayback();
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

view.cameraReadyBtn.addEventListener('click', enableCameraReady);
view.cameraLiveBtn.addEventListener('click', enableLiveVision);
view.cameraOffBtn.addEventListener('click', disableCamera);
view.liveVisionInterval.addEventListener('change', () => {
  camera.setLiveInterval(Number(view.liveVisionInterval.value));
});

view.imageUploadInput.addEventListener('change', (event) => {
  handleImageUpload(event.target.files?.[0]);
});

view.removeImageBtn.addEventListener('click', () => {
  pendingAttachment = null;
  view.setPendingImage(null);
});

view.captureVisionBtn.addEventListener('click', async () => {
  if (!pendingVision) return;
  try {
    const images = await captureForVisionRequest(pendingVision.request);
    finishPendingVision(images);
  } catch (error) {
    view.setStatus(cameraErrorMessage(error), 'error');
  }
});

view.uploadVisionBtn.addEventListener('click', () => {
  uploadForVision = true;
  view.imageUploadInput.click();
});

view.dismissVisionBtn.addEventListener('click', () => {
  finishPendingVision(
    [],
    'Người dùng đã bỏ qua yêu cầu hình ảnh.'
  );
});

view.textComposer.addEventListener('submit', (event) => {
  event.preventDefault();
  sendTextTurn();
});

// Enter sends, Shift+Enter adds a line. Skip while an IME (e.g. Vietnamese
// Telex) is composing so confirming a diacritic never sends a half word.
view.messageInput.addEventListener('keydown', (event) => {
  if (event.key !== 'Enter' || event.shiftKey || event.isComposing) return;
  event.preventDefault();
  view.textComposer.requestSubmit();
});

view.memoryBtn.addEventListener('click', async () => {
  view.memoryPanel.classList.toggle('open');
  if (view.memoryPanel.classList.contains('open')) {
    await loadMemories();
  }
});

view.refreshMemoryBtn.addEventListener('click', loadMemories);
view.compactMemoryBtn.addEventListener('click', async () => {
  try {
    const result = await memoryClient.compact();
    view.setStatus(
      `Đã compact bộ nhớ: ${result.deleted_expired} hết hạn, ` +
      `${result.deleted_duplicates} trùng, ${result.deleted_over_limit} vượt giới hạn.`
    );
    await loadMemories();
  } catch (error) {
    view.setStatus(error.message, 'error');
  }
});
view.reflectMemoryBtn.addEventListener('click', reflectMemories);
view.memoryForm.addEventListener('submit', saveMemory);

view.clearMemoryBtn.addEventListener('click', async () => {
  if (!window.confirm('Xóa toàn bộ bộ nhớ dài hạn?')) return;
  try {
    await memoryClient.clear();
    await loadMemories();
  } catch (error) {
    view.setStatus(error.message, 'error');
  }
});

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
    view.setStatus(
      'Phiên đang bật. Hãy nói tiếng Anh hoặc tiếng Việt.',
      'listening'
    );
  }
  refreshSessionUI();
});

view.sendNowBtn.addEventListener('click', () => {
  if (!sessionActive || isProcessingTurn) return;
  commitUtterance(true);
});

view.stopAudioBtn.addEventListener('click', stopAudio);

agentView.select.addEventListener('change', () => {
  const agent = pickAgent(agents, agentView.select.value);
  if (!agent) return;
  applyAgent(agent);
  startAgentConversation({ greet: true });
});

agentView.restartBtn.addEventListener('click', () => {
  startAgentConversation({ greet: true });
});

agentView.refreshTicketsBtn.addEventListener('click', loadTickets);

view.clearBtn.addEventListener('click', () => {
  if (isScenarioAgent(activeAgent)) {
    startAgentConversation({ greet: false });
    return;
  }
  abortActiveTurn();
  interruptPlayback();
  conversation.clear();
  visualContext.clear();
  liveVisualContext = null;
  liveVisualUpdatedAt = null;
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
      'Microphone đã bị ngắt khi Chromium ở nền. Hãy dừng và bắt đầu lại phiên.',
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
      'Đã quay lại phiên. Hãy nói tiếng Anh hoặc tiếng Việt.',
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
  camera.disable();
});

refreshSessionUI();
view.setCameraState('off', 'Camera đang tắt. Không có khung hình nào được gửi.');
checkBackend();
loadAgents();
