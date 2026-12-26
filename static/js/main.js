import { MicrophoneCapture, microphoneErrorMessage } from './audio/capture.js';
import { PcmPlayback } from './audio/playback.js';
import { SpeechGate } from './audio/speech_gate.js';
import { VadDetector } from './audio/vad.js';
import { joinWav16k } from './audio/wav.js';
import { CameraManager, cameraErrorMessage } from './camera/manager.js';
import { VisualContextCache } from './camera/context.js';
import {
  attachmentDataUrl,
  imageFileToAttachment
} from './camera/upload.js';
import { GrownUpClient } from './grown_up/client.js';
import { PinDialog } from './grown_up/dialog.js';
import { GrownUpGate } from './grown_up/gate.js';
import { IdentityClient } from './identity/client.js';
import { MemoryClient } from './memory/client.js';
import { openSession } from './state/session.js';
import { BargeIn, heardPart } from './state/barge_in.js';
import { NoiseLevel } from './state/noise_level.js';
import { PreferencesClient } from './settings/client.js';
import { describeChange, describeTime } from './settings/history.js';
import { SessionClock } from './state/session_clock.js';
import { isStopRequest } from './state/stop_request.js';
import {
  ConversationStore,
  PromptStore,
  UNANSWERED_MARK
} from './state/store.js';
import { openTestLink } from './state/test_link.js';
import {
  microphoneGate,
  shouldAbortForSpeechStart
} from './state/turn_control.js';
import { TurnSocketPair } from './transport/turn_pair.js';
import { lookAtFaces, observeLiveFrame } from './transport/vision_api.js';
import { createFace } from './ui/face_frame.js';
import { TutorView } from './ui/view.js';

const view = new TutorView();
// Who is using the page; leaves for /login when the server wants a password.
const session = await openSession({
  logoutButton: document.getElementById('logoutBtn')
});
const conversation = new ConversationStore({
  storage: window.localStorage,
  key: session.storageKey('companion_conversation_id')
});
const prompts = new PromptStore({
  key: session.storageKey('tutor_system_prompt_v1')
});
const vad = new VadDetector();
const speechGate = new SpeechGate();
const noiseLevel = new NoiseLevel();
const memoryClient = new MemoryClient();
const identityClient = new IdentityClient();
const preferencesClient = new PreferencesClient();
const sessionClock = new SessionClock();
const visualContext = new VisualContextCache({ ttlMs: 90000, maxItems: 3 });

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
// Grows with every turn shown, so slow work can tell its turn is over.
let currentTurnId = 0;
// The stored history already holds the current turn with its whole reply.
let currentTurnRecorded = false;
// The spoken utterance behind the active turn until its transcript arrives.
let unheardUtterance = null;
// The utterance sent on the candidate socket, over DORA's reply, that the
// server has not decided on yet.
let candidateUtterance = null;
let pendingAttachment = null;
let pendingVision = null;
// An early (awaitCommit) speech turn waiting for the end of the pause:
// { supplementalText, attachments, wav, onCandidate }.
let provisionalTurn = null;
// Voice samples still to record; the next utterances enroll instead of chatting.
let voiceSamplesLeft = 0;
let voiceSampleBusy = false;
let uploadForVision = false;
let liveVisualContext = null;
let liveVisualUpdatedAt = null;
let liveVisionBusy = false;
let ownerFaceSamples = 0;
let quietSince = Date.now();
// They said goodbye: the session closes once DORA's own goodbye has been heard.
let closesAfterReply = false;
// DORA opened this exchange, so it does not show that anybody is there.
let turnIsInitiative = false;

const playback = new PcmPlayback({
  onProgress: (percent) => view.setTtsProgress(percent),
  onEnded: onTTSFullyEnded
});

const capture = new MicrophoneCapture(processMicFrame);
const camera = new CameraManager({
  video: view.cameraPreview,
  onModeChange: handleCameraModeChange,
  onLiveFrame: handleLiveVisionFrame,
  onWatchFrame: watchOwner,
  onError: (error) => {
    view.setCameraState(camera.mode, cameraErrorMessage(error));
  }
});

const grownUps = new GrownUpClient();
const pinDialog = new PinDialog({ client: grownUps });
const gate = new GrownUpGate({
  client: grownUps,
  ask: (mode, status) => pinDialog.ask(mode, status),
  onChange: showLock,
  onError: (error) => view.setPinState(null, { error: error.message })
});

export const face = createFace({ playback, camera, gate });

const testLink = openTestLink({
  enabled: session.testControls,
  profile: session.profile,
  capture,
  playback,
  face,
  view,
  prompts,
  promptKey: session.storageKey('tutor_system_prompt_v1'),
  state: () => ({
    active: sessionActive,
    paused: micPaused,
    enrolling: voiceSamplesLeft > 0
  }),
  activeTurn: () => turnSocket.active.turn
});

// Someone speaking over DORA: the reply pauses first and is dropped only once
// the server heard words. See state/barge_in.js.
const bargeIn = new BargeIn({
  pause: pauseReply,
  resume: resumeReply,
  drop: dropReply
});

const turnHandlers = {
  shouldRetry: () => retryAllowed,
  onRetry: () => {
    setTurnStatus('Mất kết nối lúc bắt đầu. Đang thử kết nối lại...', 'busy');
    refreshSessionUI();
  },
  onEmptyTranscript: ({ reason } = {}) => {
    face.emptied(reason);
    leaveUnanswered();
    // Told to be quiet: somebody is there. Other voices do not keep DORA awake.
    if (reason === 'nothing_to_say' && !turnIsInitiative) sessionClock.activity();
    isProcessingTurn = false;
    retryAllowed = false;
    unheardUtterance = null;
    view.setTextBusy(false);
    showNothingToAnswer(reason);
  },
  onNameCalled: () => face.nameCalled(),
  onExpression: (cue) => face.expression(cue),
  onTranscript: (text) => {
    face.heard(text);
    unheardUtterance = null;
    currentUserTranscript = text;
    currentUserBubble = view.appendMessage('user', currentUserTranscript);
    currentAiBubble = view.appendMessage('ai', '', { pending: true });
    setTurnStatus('AI đang suy nghĩ & trả lời...', 'busy');
  },
  onTextDelta: (delta) => {
    // DORA speaking first has no user message to open the exchange.
    currentAiBubble ||= view.appendMessage('ai', '', { pending: true });
    currentStreamedText += delta;
    face.replyText(currentStreamedText);
    scheduleReplyRender();
  },
  onTextDone: (message) => {
    const finalReply = message.reply || currentStreamedText;
    face.replyText(finalReply);
    view.setActiveModel(message.model_used);
    view.setBehaviorState(
      message.behavior_mode,
      message.screen_expression,
      message.active_capabilities
    );
    cancelReplyRender();
    view.setMessageText(currentAiBubble, finalReply);

    currentStreamedText = finalReply;
    currentTurnRecorded = Boolean(currentUserTranscript && finalReply);
    conversation.appendTurn(currentUserTranscript, finalReply);
    scheduleMemoryRefresh();
    if (!turnIsInitiative) sessionClock.activity();
    closesAfterReply = sessionActive && message.ends_session === true;
    isProcessingTurn = false;
    retryAllowed = false;
    view.setTextBusy(false);
    refreshSessionUI();
  },
  onTtsStart: async (sampleRate) => {
    try {
      // Someone may be speaking: the audio then queues up behind the pause.
      if (!(await playback.start(sampleRate))) return;
      currentTtsInitialized = true;
      isAISpeaking = true;
      face.ttsStarted();
      setTurnStatus('AI đang trả lời bằng giọng nói...', 'busy');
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
      // Audio already received still plays; tts_done follows and ends it.
      if (!playback.isPlaying) onTTSFullyEnded();
      return;
    }

    isProcessingTurn = false;
    retryAllowed = false;
    unheardUtterance = null;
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
    // A refused login looks like any other connection error on a WebSocket.
    session.check();
    face.connectionLost();
    if (provisionalTurn && !provisionalTurn.onCandidate) return;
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
    if (provisionalTurn && !provisionalTurn.onCandidate) {
      // An uncommitted early turn ended (server timeout or network): the
      // speaker is still talking, so the full utterance is sent as usual.
      provisionalTurn = null;
      return;
    }
    face.turnEnded();
    isProcessingTurn = false;
    retryAllowed = false;
    unheardUtterance = null;
    view.setTextBusy(false);
    clearPendingVisionRequest();
    if (
      isAISpeaking &&
      (!currentTtsInitialized || !playback.isPlaying)
    ) {
      playback.stop(false);
      onTTSFullyEnded();
    } else if (isAISpeaking && !currentTtsFinished) {
      // No tts_done will come: the reply ends with the audio received.
      playback.markStreamFinished();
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
};

const turnSocket = new TurnSocketPair(testLink.watch(turnHandlers), {
  onSpoke: onInterruptionHeard,
  onPromoted: () => showTurnInProgress('AI đang suy nghĩ & trả lời...'),
  onUndecided: onInterruptionUndecided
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
        'Mô tả ngắn gọn, chính xác điều quan trọng đang thấy, tối đa 2 câu, bằng tiếng Việt.',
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

// What DORA reacts to on her own: the owner laughing or crying in Live Vision.
const INITIATIVE_HISTORY = {
  laughing: '(Chủ nhân đang cười, chưa nói gì.)',
  sad: '(Chủ nhân đang buồn hoặc khóc, chưa nói gì.)'
};
const QUIET_BEFORE_SPEAKING_FIRST_MS = 4000;

function canSpeakFirst() {
  return (
    !isProcessingTurn &&
    !isAISpeaking &&
    !pendingVision &&
    !provisionalTurn &&
    !candidateUtterance &&
    !bargeIn.holding &&
    !voiceSamplesLeft &&
    !micPaused &&
    vad.state === 'listening' &&
    !document.hidden &&
    !view.messageInput.value.trim() &&
    Date.now() - quietSince >= QUIET_BEFORE_SPEAKING_FIRST_MS
  );
}

async function watchOwner(captureFrame) {
  if (!ownerFaceSamples) return;
  const frame = captureFrame();
  const seen = await lookAtFaces({ conversationId: conversation.id, image: frame });
  sessionClock.saw(seen.looked ? seen.people : null);
  if (!seen.ask_about || !canSpeakFirst()) return;
  beginTurn({
    inputMode: 'text',
    text: null,
    attachments: [frame],
    status: 'DORA đang để ý đến bạn...',
    initiative: seen.ask_about
  });
  currentUserTranscript = INITIATIVE_HISTORY[seen.ask_about];
  turnIsInitiative = true;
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
  const turnId = currentTurnId;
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
      if (turnId !== currentTurnId) return;
      turnSocket.respondToVision(request.request_id, { images });
      return;
    } catch (error) {
      view.setStatus(cameraErrorMessage(error), 'error');
    }
  }
  // Interrupted meanwhile: the socket now belongs to the next turn.
  if (turnId !== currentTurnId) return;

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
    speechGate.start();
    sessionActive = true;
    micPaused = false;
    sessionClock.open();
    face.sessionOpened();
    vad.noiseFloor = 0.006;
    vad.smoothedRms = 0;
    noiseLevel.reset();
    resetVad();

    view.setStatus(
      'Phiên đang bật. Mời bạn nói.',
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

function stopSession({ status = null, goodbye = false } = {}) {
  sessionActive = false;
  closesAfterReply = false;
  sessionClock.close();
  micPaused = false;
  if (voiceSamplesLeft) stopVoiceEnrollment();
  endReply();
  playback.stop(true);
  capture.stop();
  speechGate.stop();
  resetVad();
  face.sessionClosed({ goodbye });
  view.setStatus(status || 'Đã kết thúc phiên. Nhấn micro để bắt đầu lại.');
  refreshSessionUI();
}

// Nobody pressed the button. The camera goes off too: outside a session DORA
// must not look. Only a tap opens the microphone or the camera again.
const CLOSED_BY_ITSELF = {
  goodbye: 'Đã chào tạm biệt. Micro và camera đã tắt. Nhấn micro khi muốn nói tiếp.',
  idle: 'Đã 5 phút không ai nói với DORA nên phiên tự đóng. Nhấn micro để bắt đầu lại.',
  nobody: 'Không còn ai trước camera nên phiên tự đóng. Nhấn micro để bắt đầu lại.'
};

function closeByItself(reason) {
  const status = CLOSED_BY_ITSELF[reason];
  if (camera.mode !== 'off') camera.disable();
  stopSession({ status, goodbye: reason === 'goodbye' });
}

// Somebody already speaking again may want to go on: words start a new turn,
// which clears the flag, and a mere noise is over by the next check.
function closeAfterGoodbye() {
  if (
    !closesAfterReply ||
    !sessionActive ||
    replyInProgress() ||
    candidateUtterance ||
    vad.state === 'speaking'
  ) {
    return false;
  }
  closeByItself('goodbye');
  return true;
}

function checkSessionClock() {
  if (!sessionActive || closeAfterGoodbye()) return;
  const reason = sessionClock.check({
    busy: Boolean(
      replyInProgress() ||
      candidateUtterance ||
      pendingVision ||
      voiceSamplesLeft
    ),
    speaking: vad.state === 'speaking'
  });
  if (reason) closeByItself(reason);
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

  // The model costs a small device something, and a quiet room has nothing to
  // judge.
  const busy = replyInProgress();
  if (busy || vad.hearsSound) speechGate.feed(rawFrame, sampleRate);
  else speechGate.reset();

  const result = vad.processFrame(rawFrame, sampleRate, {
    sensitivity: view.sensitivitySlider.value,
    silenceMs: Number(view.silenceSlider.value),
    isAISpeaking: busy,
    allowBargeIn: view.bargeInToggle.checked,
    speech: speechGate.speech,
    blocked: gate.blocked
  });

  if (!isAISpeaking && !speechGate.speech && vad.lastRms !== null) {
    noiseLevel.hear(vad.lastRms, (rawFrame.length / sampleRate) * 1000);
  }
  playback.setBoost(noiseLevel.boost(now));

  view.setMeter(result.level, vad.state === 'speaking');
  face.micFrame({
    level: result.level,
    noiseFloor: vad.noiseFloor,
    speaking: vad.state === 'speaking'
  });
  if (result.ignored) return;

  if (
    shouldAbortForSpeechStart({
      visualWaitCanBeInterrupted: gate.visualWaitCanBeInterrupted,
      speechStarted: result.speechStarted
    })
  ) {
    abortActiveTurn();
    interruptPlayback();
  }

  // Checked on every frame, not only the first: a reply can also begin while
  // someone is already speaking, and must wait for them too.
  if (
    vad.state === 'speaking' &&
    speechGate.speech !== false &&
    (result.speechStarted || !bargeIn.holding)
  ) {
    bargeIn.speechStarted(replyInProgress() && !pendingVision);
  }

  if (result.speechStarted) {
    quietSince = Date.now();
    view.setStatus('Đang nghe bạn nói...', 'speaking');
    refreshSessionUI();
  }

  if (result.prefetchCancelled) cancelProvisionalTurn();
  if (result.prefetch && !voiceSamplesLeft) startProvisionalTurn(result.prefetch);

  if (result.utteranceReady && voiceSamplesLeft) {
    bargeIn.nothingHeard();
    enrollVoiceSample(result.utteranceReady);
  } else if (result.utteranceReady) {
    if (!(result.prefetchValid && commitProvisionalTurn())) {
      sendTurnStreaming(result.utteranceReady);
    }
  } else if (result.speechDiscarded) {
    cancelProvisionalTurn();
    // Too short to be speech (cough, click, echo tail): go back to listening
    // visibly instead of showing "listening to you" forever.
    settleHold();
    showIdleStatus();
  }
}

function commitUtterance(force = false) {
  const wavBuffer = vad.commit(force);
  if (!wavBuffer) {
    settleHold();
    if (sessionActive) {
      view.setStatus(
        'Phiên đang bật. Mời bạn nói.',
        'listening'
      );
      refreshSessionUI();
    }
    return;
  }

  if (voiceSamplesLeft) {
    bargeIn.nothingHeard();
    enrollVoiceSample(wavBuffer);
  } else sendTurnStreaming(wavBuffer);
}

const VOICE_SAMPLES = 3;
const VOICE_PROMPTS = [
  'Xin chào DORA, mình là chủ nhân của bạn đây.',
  'Hôm nay trời đẹp, mình muốn kể cho bạn nghe một chuyện vui.',
  'Từ giờ hễ nghe giọng này thì bạn biết ngay là mình nhé.'
];

function promptVoiceSample(note = '') {
  const done = VOICE_SAMPLES - voiceSamplesLeft;
  view.setOwnerStatus(
    `${note}Câu ${done + 1}/${VOICE_SAMPLES}, hãy đọc: “${VOICE_PROMPTS[done]}”`
  );
}

function showOwnerSamples(samples) {
  refreshHistory();
  ownerFaceSamples = samples.face_samples;
  view.setOwnerSamples(samples);
}

async function loadOwnerSamples() {
  try {
    showOwnerSamples(await identityClient.status());
  } catch (error) {
    view.setOwnerStatus(error.message, { error: true });
  }
}

function stopVoiceEnrollment(text = 'Đã hủy đăng ký giọng.') {
  voiceSamplesLeft = 0;
  view.setVoiceEnrolling(false);
  view.setOwnerStatus(text);
}

async function toggleVoiceEnrollment() {
  if (voiceSamplesLeft) {
    stopVoiceEnrollment();
    return;
  }
  if (!sessionActive) await startSession();
  if (!sessionActive || micPaused) {
    view.setOwnerStatus('Hãy bật micro trước khi đăng ký giọng.', { error: true });
    return;
  }
  endReply();
  resetVad();
  testLink.stopSimulation();
  voiceSamplesLeft = VOICE_SAMPLES;
  view.setVoiceEnrolling(true);
  promptVoiceSample('Ở chỗ yên tĩnh. ');
}

async function enrollVoiceSample(wavBuffer) {
  if (voiceSampleBusy) return;
  voiceSampleBusy = true;
  view.setOwnerStatus('Đang ghi nhận giọng...');
  try {
    showOwnerSamples(await identityClient.enrollVoice(wavBuffer));
    if (!voiceSamplesLeft) return;
    voiceSamplesLeft -= 1;
    if (voiceSamplesLeft) promptVoiceSample('Tốt lắm. ');
    else stopVoiceEnrollment('Xong! DORA đã nhận ra giọng của bạn.');
  } catch (error) {
    if (voiceSamplesLeft) promptVoiceSample(`${error.message} `);
  } finally {
    voiceSampleBusy = false;
    showIdleStatus();
  }
}

async function enrollFaceSample() {
  view.enrollFaceBtn.disabled = true;
  try {
    // The click is the explicit permission to open the camera.
    if (!camera.isReady()) await enableCameraReady();
    if (!camera.isReady()) throw new Error('Hãy cho phép camera để đăng ký mặt.');
    const image = camera.capture({ source: 'camera', maxDimension: 960 });
    const samples = await identityClient.enrollFace(image);
    showOwnerSamples(samples);
    view.setOwnerStatus(
      samples.face_samples < 3
        ? 'Đã nhận mẫu. Quay mặt nhẹ sang bên rồi bấm thêm lần nữa để nhận chuẩn hơn.'
        : 'Xong! Bật Live Vision để DORA biết khi nào bạn ở trước camera.'
    );
  } catch (error) {
    view.setOwnerStatus(error.message, { error: true });
  } finally {
    view.enrollFaceBtn.disabled = false;
  }
}

async function forgetOwner() {
  if (!window.confirm('Xóa toàn bộ mẫu giọng và khuôn mặt của chủ nhân?')) return;
  try {
    await identityClient.forget();
    stopVoiceEnrollment('Đã xóa mẫu nhận diện.');
    await loadOwnerSamples();
  } catch (error) {
    view.setOwnerStatus(error.message, { error: true });
  }
}

function sendTurnStreaming(wavBuffer) {
  const attachments = consumePendingAttachment();
  const supplementalText = view.messageInput.value.trim();
  if (supplementalText) view.messageInput.value = '';
  const utterance = { wav: wavBuffer, text: supplementalText, attachments };
  if (replyInProgress() || candidateUtterance) {
    sendInterruption(utterance);
    return;
  }
  beginTurn({
    inputMode: 'audio',
    text: supplementalText || null,
    audio: wavBuffer,
    filename: 'vad.wav',
    attachments,
    status: 'Đang nhận diện giọng nói...'
  });
  unheardUtterance = utterance;
}

// Speech over DORA's reply travels on the candidate socket, so the reply can
// still go on if it holds no words.
function sendInterruption(utterance) {
  cancelProvisionalTurn();
  // The sentence before this one is still being recognized. Its answer could
  // be lost to this one, so both are sent again as one utterance.
  const earlier = candidateUtterance || unheardUtterance;
  candidateUtterance = {
    wav: earlier ? joinWav16k(earlier.wav, utterance.wav) : utterance.wav,
    text: [earlier?.text, utterance.text].filter(Boolean).join('\n'),
    attachments: [...(earlier?.attachments || []), ...utterance.attachments],
    includesActiveTurn: Boolean(
      unheardUtterance || candidateUtterance?.includesActiveTurn
    ),
    overReply: replyInProgress() || Boolean(candidateUtterance?.overReply)
  };
  bargeIn.speechStarted(replyInProgress());
  turnSocket.startCandidate(
    turnRequest({
      inputMode: 'audio',
      text: candidateUtterance.text || null,
      audio: candidateUtterance.wav,
      filename: 'vad.wav',
      attachments: candidateUtterance.attachments,
      history: historyIfInterrupted()
    })
  );
  bargeIn.utteranceSent();
  view.setStatus('Đang nhận diện giọng nói...', 'busy');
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
  status,
  initiative = null
}) {
  endReply();
  showTurnInProgress(status);
  turnSocket.start(
    turnRequest({ inputMode, text, audio, filename, attachments, initiative })
  );
}

// Early speech recognition: when the speaker pauses, the utterance so far is
// sent with awaitCommit. The server transcribes it during the rest of the
// end-of-speech silence; the turn starts on commit or is dropped if the
// speaker goes on. Nothing on screen changes until the commit.

function startProvisionalTurn(wavBuffer) {
  if (pendingVision) return;
  const onCandidate = replyInProgress();
  // An earlier sentence is still being recognized: see sendInterruption().
  if (candidateUtterance || (onCandidate && unheardUtterance)) return;
  const supplementalText = view.messageInput.value.trim();
  const attachments = pendingAttachment ? [pendingAttachment] : [];
  provisionalTurn = { supplementalText, attachments, wav: wavBuffer, onCandidate };
  const request = turnRequest({
    inputMode: 'audio',
    text: supplementalText || null,
    audio: wavBuffer,
    filename: 'vad.wav',
    attachments,
    awaitCommit: true,
    history: onCandidate ? historyIfInterrupted() : undefined
  });
  if (onCandidate) turnSocket.startCandidate(request);
  else turnSocket.start(request);
}

function resetVad() {
  cancelProvisionalTurn();
  vad.reset();
  settleHold();
}

function cancelProvisionalTurn() {
  if (!provisionalTurn) return;
  const { onCandidate } = provisionalTurn;
  provisionalTurn = null;
  if (onCandidate) turnSocket.abortCandidate();
  else turnSocket.abort();
}

// True when the early turn was confirmed; false means send the turn again.
function commitProvisionalTurn() {
  const turn = provisionalTurn;
  provisionalTurn = null;
  if (!turn) return false;
  const committed = turn.onCandidate
    ? turnSocket.commitCandidate()
    : turnSocket.commit();
  if (!committed) return false;
  const utterance = {
    wav: turn.wav,
    text: turn.supplementalText,
    attachments: turn.attachments
  };
  consumePendingAttachment();
  if (
    turn.supplementalText &&
    view.messageInput.value.trim() === turn.supplementalText
  ) {
    view.messageInput.value = '';
  }
  if (turn.onCandidate) {
    candidateUtterance = {
      ...utterance,
      includesActiveTurn: false,
      overReply: true
    };
    bargeIn.utteranceSent();
    view.setStatus('Đang nhận diện giọng nói...', 'busy');
    return true;
  }
  interruptPlayback();
  showTurnInProgress('Đang nhận diện giọng nói...');
  unheardUtterance = utterance;
  return true;
}

function showTurnInProgress(status) {
  cancelReplyRender();
  currentUserTranscript = '';
  currentStreamedText = '';
  currentUserBubble = null;
  currentAiBubble = null;
  currentTtsInitialized = false;
  currentTtsFinished = false;
  currentTurnId++;
  currentTurnRecorded = false;
  closesAfterReply = false;
  turnIsInitiative = false;
  unheardUtterance = null;
  isProcessingTurn = true;
  retryAllowed = true;
  face.turnSent();

  view.setTextBusy(true);
  view.setStatus(status, 'busy');
  refreshSessionUI();
}

function turnRequest({
  inputMode,
  text,
  audio,
  filename = null,
  attachments,
  awaitCommit = false,
  initiative = null,
  history = conversation.history
}) {
  const currentLiveContext = freshLiveVisualContext();
  return testLink.prepare({
    inputMode,
    text,
    history,
    systemPrompt: prompts.requestPrompt,
    audio,
    filename,
    conversationId: conversation.id,
    attachments,
    cameraMode: camera.mode,
    liveVisualContext: currentLiveContext?.text || null,
    liveVisualUpdatedAt: currentLiveContext?.timestamp || null,
    // Lets "what color is it?" reuse a photo taken moments ago, while the
    // same words without a recent photo stay a general-knowledge question.
    recentVisualAgeMs: recentVisualAgeMs(),
    awaitCommit,
    initiative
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

// --- Interrupting DORA ---------------------------------------------------

function replyInProgress() {
  return isProcessingTurn || isAISpeaking;
}

// Progress of a paused reply must not hide "Đang nghe bạn nói...".
function setTurnStatus(text, type) {
  if (!bargeIn.holding) view.setStatus(text, type);
}

// The words were heard but DORA stays silent: people talk to each other, or
// only call her name again and again. The line stays, faded, without a reply.
function leaveUnanswered() {
  if (!currentAiBubble || currentStreamedText) return;
  currentAiBubble.parentElement?.remove();
  currentAiBubble = null;
  currentUserBubble?.parentElement?.classList.add('unanswered');
}

function showNothingToAnswer(reason = null) {
  if (reason === 'not_owner' && sessionActive) {
    setTurnStatus('Đã bỏ qua: không phải giọng chủ nhân.', 'listening');
  } else if (reason === 'not_addressed' && sessionActive) {
    setTurnStatus('Mọi người đang nói với nhau, DORA im lặng.', 'listening');
  } else if (sessionActive) {
    setTurnStatus('Phiên đang bật. Mời bạn nói.', 'listening');
  } else {
    view.setStatus('Không nhận diện được lời nói.');
  }
  refreshSessionUI();
}

// Someone started to speak over DORA.
function pauseReply() {
  testLink.replyPaused();
  playback.pause();
  if (isAISpeaking) view.setTtsState('Tạm dừng để nghe bạn nói');
}

// It held no words: the reply goes on from the same place.
function resumeReply() {
  testLink.replyResumed();
  playback.resumeFromPause().catch((error) => {
    console.warn('Could not resume the paused reply:', error);
  });
  if (isAISpeaking) view.setTtsState('Đang phát giọng AI...');
  if (vad.state !== 'speaking') showIdleStatus();
}

// The reply ends here, and history keeps what was heard of it. Harmless when
// no reply is in progress.
function dropReply() {
  // Whoever talks over the goodbye is still here.
  closesAfterReply = false;
  if (replyInProgress()) {
    if (candidateUtterance?.includesActiveTurn) {
      // Its words come back as part of the utterance that interrupts it.
      currentAiBubble?.parentElement?.remove();
      currentUserBubble?.parentElement?.remove();
      currentAiBubble = null;
    }
    conversation.appendInterrupted(...interruptedTurn());
    cancelReplyRender();
    view.setMessageText(currentAiBubble, currentStreamedText || UNANSWERED_MARK);
  }
  abortActiveTurn();
  interruptPlayback();
}

// The interruption is sent before the reply is dropped, yet its answer must
// already know that the reply was cut and how far it got.
function historyIfInterrupted() {
  return replyInProgress()
    ? conversation.interruptedHistory(...interruptedTurn())
    : conversation.history;
}

function interruptedTurn() {
  return [
    candidateUtterance?.includesActiveTurn ? '' : currentUserTranscript,
    heardPart({
      text: currentStreamedText,
      playedSeconds: playback.playedSeconds,
      totalSeconds: playback.totalDuration,
      audioComplete: currentTtsFinished
    }),
    { replaceLast: currentTurnRecorded }
  ];
}

// The microphone produced nothing to send. A sentence sent before that may
// still be waiting for its transcript.
function settleHold() {
  if (candidateUtterance) bargeIn.utteranceSent();
  else bargeIn.nothingHeard();
}

// Words arrived over DORA's reply. False: they only asked for silence.
function onInterruptionHeard(text) {
  const { overReply } = candidateUtterance || {};
  bargeIn.someoneSpoke();
  candidateUtterance = null;
  if (!overReply || !isStopRequest(text)) return true;
  view.appendMessage('user', text);
  testLink.interruptionShown(turnSocket.candidate.turn);
  onTTSFullyEnded();
  return false;
}

// The server answered the interruption without a transcript, or not at all.
function onInterruptionUndecided({ type, reason, message }) {
  if (provisionalTurn?.onCandidate) {
    // Not committed yet: the speaker goes on and the whole utterance is sent.
    provisionalTurn = null;
    return;
  }
  // A stranger or a singer on the radio must not take the owner's reply away:
  // 'not_owner' goes on like a sound without words.
  if (type === 'empty' && reason && reason !== 'not_owner') {
    // Someone did speak, but not to DORA: she stays silent.
    bargeIn.someoneSpoke();
    candidateUtterance = null;
    face.emptied(reason);
    showNothingToAnswer(reason);
    return;
  }
  if (type === 'error') console.warn('Interruption failed:', message);
  candidateUtterance = null;
  // Still speaking: the next utterance decides.
  if (vad.state !== 'speaking') {
    bargeIn.nothingHeard();
    if (vad.state !== 'speaking') showIdleStatus();
  }
}

// Ends the reply and any interruption of it for another reason: a typed
// message, the stop button, the end of the session.
function endReply() {
  cancelProvisionalTurn();
  candidateUtterance = null;
  turnSocket.abortCandidate();
  bargeIn.cancel();
  dropReply();
}

// -------------------------------------------------------------------------

function abortActiveTurn() {
  if (!provisionalTurn?.onCandidate) provisionalTurn = null;
  unheardUtterance = null;
  turnSocket.abort();
  face.turnEnded();
  isProcessingTurn = false;
  retryAllowed = false;
  view.setTextBusy(false);
  clearPendingVisionRequest();
}

function onTTSFullyEnded() {
  face.quiet();
  isAISpeaking = false;
  quietSince = Date.now();
  echoGuardUntil = Date.now() + 180;
  view.stopAudioBtn.disabled = true;
  if (closeAfterGoodbye()) return;
  showIdleStatus('Phiên đang bật. Mời bạn nói tiếp.');
}

// Stopping playback early never fires the natural "ended" callback, so the
// speaking flag must be cleared here. Leaving it set kept the microphone gate
// closed (barge-in off) after a barge-in, a typed message, or a failed turn,
// which made the session stop listening after the first exchange.
function interruptPlayback() {
  playback.stop(false);
  face.quiet();
  if (isAISpeaking) {
    isAISpeaking = false;
    view.stopAudioBtn.disabled = true;
    view.setTtsState('Đã dừng phát');
  }
}

function showIdleStatus(listeningText = 'Phiên đang bật. Mời bạn nói.') {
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

function stopAudio() {
  endReply();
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

const BARGE_IN_KEY = 'dora_barge_in';
view.bargeInToggle.checked = localStorage.getItem(BARGE_IN_KEY) !== 'off';
view.bargeInToggle.addEventListener('change', () => {
  const enabled = view.bargeInToggle.checked;
  localStorage.setItem(BARGE_IN_KEY, enabled ? 'on' : 'off');
  // The microphone closes during a reply: whoever interrupts it now would
  // never finish.
  if (!enabled && bargeIn.holding) resetVad();
  refreshSessionUI();
});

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

view.enrollVoiceBtn.addEventListener('click', toggleVoiceEnrollment);
view.enrollFaceBtn.addEventListener('click', enrollFaceSample);
view.forgetOwnerBtn.addEventListener('click', forgetOwner);
loadOwnerSamples();

// Everything a child should not change. The server refuses it as well, except the
// system prompt, which only this browser knows.
for (const element of [
  view.togglePromptBtn,
  view.memoryBtn,
  view.enrollVoiceBtn,
  view.enrollFaceBtn,
  view.forgetOwnerBtn,
  view.historyBtn,
  document.getElementById('adminLink')
]) {
  gate.guard(element);
}

function showLock({ status, locked, pinSet }) {
  if (status) view.setPinState({ locked, pinSet });
  view.ageGroupSelect.disabled = locked || !preferencesLoaded;
  if (!locked) return;
  view.promptPanel.classList.remove('open');
  view.memoryPanel.classList.remove('open');
  view.memoryList.textContent = '';
  view.showHistory(null);
  if (voiceSamplesLeft) stopVoiceEnrollment('Đã khóa lại nên dừng đăng ký giọng.');
}

function pinAction(action) {
  return async () => {
    try {
      await action();
      refreshHistory();
    } catch (error) {
      await gate.refresh();
      view.setPinState({ locked: gate.locked, pinSet: gate.pinSet }, { error: error.message });
    }
  };
}

view.pinUnlockBtn.addEventListener('click', pinAction(() => gate.open()));
view.pinLockBtn.addEventListener('click', pinAction(() => gate.lock()));
view.pinSetBtn.addEventListener('click', pinAction(() => gate.choose()));
view.pinRemoveBtn.addEventListener(
  'click',
  pinAction(async () => {
    if (!(await gate.open())) return;
    if (window.confirm('Bỏ mã PIN? Ai mở trang cũng đổi được cài đặt và xem ký ức.')) {
      await gate.remove();
    }
  })
);

async function loadHistory() {
  try {
    const items = await preferencesClient.history();
    // Locked while this was on its way: nothing to show any more.
    if (gate.locked) return;
    view.showHistory(
      items.map((item) => ({ time: describeTime(item.at), text: describeChange(item) }))
    );
  } catch (error) {
    if (!gate.locked) view.showHistory([], { error: error.message });
  }
}

function refreshHistory() {
  if (!view.historyList.hidden) loadHistory();
}

view.historyBtn.addEventListener('click', () => {
  if (view.historyList.hidden) loadHistory();
  else view.showHistory(null);
});

let savedAgeGroup = view.ageGroupSelect.value;
let preferencesLoaded = false;

async function loadPreferences() {
  try {
    savedAgeGroup = (await preferencesClient.load()).age_group;
    preferencesLoaded = true;
    view.setAgeGroup(savedAgeGroup, { locked: gate.locked });
  } catch (error) {
    view.setAgeGroup(null, { error: error.message });
  }
}

view.ageGroupSelect.addEventListener('change', async () => {
  const chosen = view.ageGroupSelect.value;
  view.ageGroupSelect.disabled = true;
  try {
    savedAgeGroup = (await preferencesClient.save({ age_group: chosen })).age_group;
    view.setAgeGroup(savedAgeGroup, { saved: true });
    refreshHistory();
  } catch (error) {
    // It may just have locked itself again.
    await gate.refresh();
    view.setAgeGroup(savedAgeGroup, { error: error.message, locked: gate.locked });
  }
});
loadPreferences();
gate.refresh();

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
  resetVad();
  if (micPaused) {
    view.setStatus('Mic đang tạm dừng.');
  } else {
    view.setStatus(
      'Phiên đang bật. Mời bạn nói.',
      'listening'
    );
  }
  refreshSessionUI();
});

view.sendNowBtn.addEventListener('click', () => {
  if (!sessionActive || (isProcessingTurn && !bargeIn.holding)) return;
  commitUtterance(true);
});

view.stopAudioBtn.addEventListener('click', stopAudio);

view.clearBtn.addEventListener('click', () => {
  endReply();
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
    resetVad();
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
      'Đã quay lại phiên. Mời bạn nói.',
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
  resetVad();
});

window.addEventListener('beforeunload', () => {
  stopSession();
  camera.disable();
});

// Touching the page is being there too.
for (const event of ['pointerdown', 'keydown']) {
  document.addEventListener(event, () => sessionClock.activity(), { passive: true });
}
setInterval(checkSessionClock, 1000);

refreshSessionUI();
view.setCameraState('off', 'Camera đang tắt. Không có khung hình nào được gửi.');
checkBackend();
