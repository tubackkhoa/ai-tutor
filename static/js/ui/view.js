const AGE_GROUP_NOTES = {
  everyone: 'DORA trả lời một, hai câu như với bạn bè.',
  '4-6': 'DORA nói tối đa 2 câu, mỗi câu khoảng 12 từ, dùng từ thật đơn giản.',
  '7-10': 'DORA nói tối đa 3 câu ngắn, giải thích từ khó.'
};

export class TutorView {
  constructor(documentRef = document) {
    const query = (selector) => documentRef.querySelector(selector);

    this.sessionBtn = query('#sessionBtn');
    this.recordLabel = query('#recordLabel');
    this.recordHint = query('#recordHint');
    this.meterBar = query('#meterBar');
    this.statusEl = query('#status');
    this.statusDot = query('#statusDot');
    this.vadBadge = query('#vadBadge');
    this.behaviorBadge = query('#behaviorBadge');
    this.micBadge = query('#micBadge');
    this.activeModel = query('#activeModel');
    this.pauseMicBtn = query('#pauseMicBtn');
    this.sendNowBtn = query('#sendNowBtn');
    this.stopAudioBtn = query('#stopAudioBtn');
    this.clearBtn = query('#clearBtn');
    this.silenceSlider = query('#silenceSlider');
    this.silenceValue = query('#silenceValue');
    this.sensitivitySlider = query('#sensitivitySlider');
    this.sensitivityValue = query('#sensitivityValue');
    this.bargeInToggle = query('#bargeInToggle');
    this.togglePromptBtn = query('#togglePromptBtn');
    this.promptPanel = query('#promptPanel');
    this.systemPromptInput = query('#systemPromptInput');
    this.savePromptBtn = query('#savePromptBtn');
    this.resetPromptBtn = query('#resetPromptBtn');
    this.promptSaveNote = query('#promptSaveNote');
    this.conversationEl = query('#conversationEl');
    this.ttsState = query('#ttsState');
    this.ttsProgress = query('#ttsProgress');
    this.memoryBtn = query('#memoryBtn');
    this.memoryPanel = query('#memoryPanel');
    this.memoryList = query('#memoryList');
    this.refreshMemoryBtn = query('#refreshMemoryBtn');
    this.compactMemoryBtn = query('#compactMemoryBtn');
    this.reflectMemoryBtn = query('#reflectMemoryBtn');
    this.memoryModeNote = query('#memoryModeNote');
    this.clearMemoryBtn = query('#clearMemoryBtn');
    this.memoryForm = query('#memoryForm');
    this.memoryNameInput = query('#memoryNameInput');
    this.memoryTextInput = query('#memoryTextInput');
    this.memoryKindSelect = query('#memoryKindSelect');
    this.cameraPreview = query('#cameraPreview');
    this.cameraPreviewWrap = query('.camera-preview-wrap');
    this.cameraModeBadge = query('#cameraModeBadge');
    this.cameraStatus = query('#cameraStatus');
    this.cameraReadyBtn = query('#cameraReadyBtn');
    this.cameraLiveBtn = query('#cameraLiveBtn');
    this.cameraOffBtn = query('#cameraOffBtn');
    this.enrollVoiceBtn = query('#enrollVoiceBtn');
    this.enrollFaceBtn = query('#enrollFaceBtn');
    this.forgetOwnerBtn = query('#forgetOwnerBtn');
    this.ownerVoiceState = query('#ownerVoiceState');
    this.ownerFaceState = query('#ownerFaceState');
    this.ownerStatus = query('#ownerStatus');
    this.ageGroupSelect = query('#ageGroupSelect');
    this.ageGroupNote = query('#ageGroupNote');
    this.historyBtn = query('#historyBtn');
    this.historyList = query('#historyList');
    this.pinState = query('#pinState');
    this.pinUnlockBtn = query('#pinUnlockBtn');
    this.pinLockBtn = query('#pinLockBtn');
    this.pinSetBtn = query('#pinSetBtn');
    this.pinRemoveBtn = query('#pinRemoveBtn');
    this.liveVisionInterval = query('#liveVisionInterval');
    this.imageUploadInput = query('#imageUploadInput');
    this.pendingImageWrap = query('#pendingImageWrap');
    this.pendingImagePreview = query('#pendingImagePreview');
    this.removeImageBtn = query('#removeImageBtn');
    this.visionPrompt = query('#visionPrompt');
    this.visionPromptText = query('#visionPromptText');
    this.captureVisionBtn = query('#captureVisionBtn');
    this.uploadVisionBtn = query('#uploadVisionBtn');
    this.dismissVisionBtn = query('#dismissVisionBtn');
    this.textComposer = query('#textComposer');
    this.messageInput = query('#messageInput');
    this.sendTextBtn = query('#sendTextBtn');
  }

  setStatus(text, type = 'ready') {
    this.statusEl.textContent = text;
    this.statusDot.className = 'dot';
    const statusClass = ['listening', 'speaking', 'busy', 'error'].includes(type)
      ? type
      : 'ready';
    this.statusDot.classList.add(statusClass);
  }

  // lines: { time, text }; null closes the list.
  showHistory(lines, { error = '' } = {}) {
    this.historyList.hidden = lines === null;
    this.historyBtn.textContent = lines === null ? 'XEM' : 'ẨN';
    this.historyBtn.setAttribute('aria-expanded', String(lines !== null));
    const rows = (lines || []).map(({ time, text }) => {
      const row = document.createElement('li');
      const when = document.createElement('time');
      when.textContent = time;
      row.append(when, text);
      return row;
    });
    if (lines && !rows.length) {
      const row = document.createElement('li');
      row.textContent = error || 'Chưa có thay đổi nào được ghi.';
      rows.push(row);
    }
    this.historyList.replaceChildren(...rows);
  }

  // state null: the server did not say.
  setPinState(state, { error = '' } = {}) {
    const { pinSet = false, locked = true } = state || {};
    this.pinState.textContent =
      error ||
      (!pinSet
        ? 'Chưa đặt. Ai mở trang cũng đổi được cài đặt.'
        : locked
          ? 'Đang khóa. Cần mã để đổi cài đặt, mẫu nhận diện và ký ức.'
          : 'Đang mở, tự khóa lại sau 15 phút.');
    this.pinState.classList.toggle('error', Boolean(error));
    this.pinUnlockBtn.hidden = !(pinSet && locked);
    this.pinLockBtn.hidden = !pinSet || locked;
    this.pinRemoveBtn.hidden = !pinSet || locked;
    this.pinSetBtn.hidden = !state || (pinSet && locked);
    this.pinSetBtn.textContent = pinSet ? 'ĐỔI MÃ' : 'ĐẶT MÃ';
  }

  // group null: unknown, so nothing can be chosen until the page reloads.
  setAgeGroup(group, { saved = false, error = '', locked = false } = {}) {
    this.ageGroupSelect.disabled = locked || group === null;
    if (group !== null) this.ageGroupSelect.value = group;
    const note = AGE_GROUP_NOTES[group] || '';
    this.ageGroupNote.textContent =
      error || (saved ? `Đã lưu, dùng từ lượt nói tiếp theo. ${note}` : note);
    this.ageGroupNote.classList.toggle('error', Boolean(error));
  }

  setVadBadge(text, type = '') {
    this.vadBadge.textContent = text;
    this.vadBadge.className = type ? `vad-badge ${type}` : 'vad-badge';
  }

  // Microphone frames arrive ~125 times per second; paint at most once per
  // animation frame so the Cortex-A53 kiosk is not spending CPU on layout.
  setMeter(level, active) {
    this.pendingMeter = { level, active };
    if (this.meterFrame) return;
    this.meterFrame = requestAnimationFrame(() => {
      this.meterFrame = 0;
      const { level: latest, active: isActive } = this.pendingMeter;
      this.meterBar.style.transform = `scaleX(${latest / 100})`;
      this.meterBar.classList.toggle('active', isActive);
    });
  }

  setActiveModel(modelName) {
    if (modelName) this.activeModel.textContent = modelName;
  }

  setTtsState(text) {
    this.ttsState.textContent = text;
  }

  setBehaviorState(mode, expression, capabilities = []) {
    const normalizedMode = String(mode || 'conversation').toUpperCase();
    const normalizedExpression = String(expression || 'warm').toUpperCase();
    this.behaviorBadge.textContent =
      `${normalizedMode} / ${normalizedExpression}`;
    this.behaviorBadge.className = `behavior-badge ${String(mode || 'conversation')}`;
    this.behaviorBadge.title = capabilities.length
      ? `Active: ${capabilities.join(', ')}`
      : 'General Behavior Orchestration';
  }

  setTtsProgress(percent) {
    this.ttsProgress.style.width = `${percent}%`;
  }

  isConversationNearBottom() {
    const el = this.conversationEl;
    return el.scrollHeight - el.scrollTop - el.clientHeight < 96;
  }

  // Follow the stream only while the reader is at the bottom, so scrolling up
  // to reread an earlier answer is not yanked back on every token.
  scrollConversationToBottom(force = false) {
    if (force || this.isConversationNearBottom()) {
      this.conversationEl.scrollTop = this.conversationEl.scrollHeight;
    }
  }

  setMessageText(content, text, { error = false } = {}) {
    if (!content) return;
    const follow = this.isConversationNearBottom();
    content.textContent = text;
    content.removeAttribute('aria-label');
    const box = content.parentElement;
    box?.classList.remove('pending');
    box?.classList.toggle('error', error);
    if (follow) this.scrollConversationToBottom(true);
  }

  appendMessage(role, initialText = '', { pending = false } = {}) {
    this.conversationEl.querySelector('#emptyPlaceholder')?.remove();

    const box = document.createElement('div');
    box.className = `message ${
      role === 'user' ? 'user-message' : 'ai-message'
    }${pending ? ' pending' : ''}`;

    const heading = document.createElement('div');
    heading.className = 'message-heading';
    const icon = document.createElement('span');
    icon.textContent = role === 'user' ? 'U' : 'D';
    heading.append(icon, role === 'user' ? ' USER INPUT' : ' DORA RESPONSE');

    const content = document.createElement('div');
    content.className = 'message-content';
    content.textContent = initialText;
    if (pending) content.setAttribute('aria-label', 'DORA đang suy nghĩ');

    box.append(heading, content);
    this.conversationEl.appendChild(box);
    this.scrollConversationToBottom(role === 'user');
    return content;
  }

  clearConversation() {
    this.conversationEl.replaceChildren();
    const placeholder = document.createElement('div');
    placeholder.className = 'placeholder';
    placeholder.id = 'emptyPlaceholder';
    placeholder.textContent =
      'Bắt đầu một phiên trò chuyện. DORA sẽ trả lời bằng giọng nói, quan sát khi được yêu cầu và ghi nhớ có chọn lọc.';
    this.conversationEl.appendChild(placeholder);
  }

  updatePromptBadge(isCustom) {
    this.togglePromptBtn.textContent = isCustom
      ? 'SYSTEM PROMPT / CUSTOM'
      : 'SYSTEM PROMPT';
    this.togglePromptBtn.classList.toggle('active', isCustom);
  }

  setOwnerSamples({ voice_samples: voice, face_samples: face, voice_outdated: outdated }) {
    const label = (count) => (count ? `Đã đăng ký (${count} mẫu)` : 'Chưa đăng ký');
    this.ownerVoiceState.textContent = outdated
      ? 'Mẫu cũ, cần đăng ký lại'
      : label(voice);
    this.ownerFaceState.textContent = label(face);
    this.forgetOwnerBtn.hidden = !voice && !face;
  }

  setOwnerStatus(text, { error = false } = {}) {
    this.ownerStatus.textContent = text;
    this.ownerStatus.classList.toggle('error', error);
  }

  setVoiceEnrolling(active) {
    this.enrollVoiceBtn.textContent = active ? 'HỦY' : 'ĐĂNG KÝ GIỌNG';
  }

  setCameraState(mode, statusText) {
    const labels = {
      off: 'CAMERA OFF',
      ready: 'CAMERA READY',
      live: 'LIVE VISION'
    };
    this.cameraModeBadge.textContent = labels[mode] || labels.off;
    this.cameraModeBadge.className = `camera-badge ${mode}`;
    this.cameraStatus.textContent = statusText;
    this.cameraPreviewWrap.classList.toggle('active', mode !== 'off');
    this.cameraReadyBtn.classList.toggle('active', mode === 'ready');
    this.cameraLiveBtn.classList.toggle('active', mode === 'live');
  }

  showVisionPrompt(text) {
    this.visionPromptText.textContent = text;
    this.visionPrompt.hidden = false;
  }

  hideVisionPrompt() {
    this.visionPrompt.hidden = true;
  }

  setPendingImage(attachment, dataUrl) {
    if (!attachment) {
      this.pendingImageWrap.hidden = true;
      this.pendingImagePreview.removeAttribute('src');
      return;
    }
    this.pendingImagePreview.src = dataUrl;
    this.pendingImageWrap.hidden = false;
  }

  setTextBusy(busy) {
    this.messageInput.disabled = busy;
    this.sendTextBtn.disabled = busy;
  }

  renderMemories(items, { onEdit, onDelete, onDeleteName }) {
    this.memoryList.replaceChildren();
    if (!items.length) {
      const empty = document.createElement('div');
      empty.className = 'memory-empty';
      empty.textContent =
        'Chưa có ký ức dài hạn. Hãy nói hoặc nhập điều bạn muốn trợ lý nhớ.';
      this.memoryList.appendChild(empty);
      return;
    }

    // The reflected summary is pinned first; everything else keeps the
    // server's importance/recency order.
    const ordered = [
      ...items.filter((item) => item.kind === 'summary'),
      ...items.filter((item) => item.kind !== 'summary')
    ];
    for (const item of ordered) {
      const row = document.createElement('div');
      row.className = `memory-item memory-${item.kind}`;
      const body = document.createElement('div');
      const text = document.createElement('div');
      text.className = 'memory-text';
      text.textContent = item.text;
      const meta = document.createElement('div');
      meta.className = 'memory-meta';
      meta.textContent = memoryMetaLabel(item);
      body.append(text, meta);

      const actions = document.createElement('div');
      actions.className = 'memory-item-actions';
      const edit = document.createElement('button');
      edit.className = 'secondary';
      edit.textContent = 'Sửa';
      edit.addEventListener('click', () => onEdit(item));
      const remove = document.createElement('button');
      remove.className = 'secondary danger';
      remove.textContent = 'Xóa';
      remove.addEventListener('click', () => onDelete(item));
      actions.append(edit, remove);
      if (item.name) {
        const removeName = document.createElement('button');
        removeName.className = 'secondary danger';
        removeName.textContent = 'Xóa tên';
        removeName.addEventListener('click', () => onDeleteName(item.name));
        actions.append(removeName);
      }

      row.append(body, actions);
      this.memoryList.appendChild(row);
    }
  }

  setMemoryMode(mode) {
    const modelMemory = mode === 'llm';
    this.reflectMemoryBtn.hidden = !modelMemory;
    this.memoryModeNote.textContent = modelMemory
      ? 'AI rút ký ức từ lượt nói đã hoàn tất (không dùng ảnh) và định kỳ tổng hợp hồ sơ.'
      : '';
  }

  refreshSessionUI(state) {
    this.micBadge.textContent = state.sessionActive
      ? state.micPaused
        ? 'MIC PAUSED'
        : 'MIC ON'
      : 'MIC OFF';
    this.micBadge.className = `mic-badge ${
      state.sessionActive && !state.micPaused ? 'on' : 'off'
    }`;

    if (!state.sessionActive) {
      this.sessionBtn.textContent = 'MIC';
      this.sessionBtn.className = 'mic-button';
      this.recordLabel.textContent = 'Nhấn để bắt đầu phiên nói chuyện';
      this.recordHint.textContent =
        'AI tự nhận diện khi bạn nói và tự gửi khi bạn ngừng nói';
      this.pauseMicBtn.disabled = true;
      this.pauseMicBtn.classList.remove('active');
      this.pauseMicBtn.textContent = 'TẠM DỪNG MIC';
      this.sendNowBtn.disabled = true;
      this.setMeter(0, false);
      this.setVadBadge('Chưa bật');
      return;
    }

    this.pauseMicBtn.disabled = false;

    if (state.micPaused) {
      this.sessionBtn.textContent = 'STOP';
      this.sessionBtn.className = 'mic-button';
      this.recordLabel.textContent = 'Mic đang tạm dừng';
      this.recordHint.textContent =
        'Nhấn "Tiếp tục mic" để nói hoặc nhấn nút tròn để kết thúc phiên';
      this.pauseMicBtn.classList.add('active');
      this.pauseMicBtn.textContent = 'TIẾP TỤC MIC';
      this.sendNowBtn.disabled = true;
      this.setMeter(0, false);
      this.setVadBadge('Tạm dừng');
      return;
    }

    this.pauseMicBtn.classList.remove('active');
    this.pauseMicBtn.textContent = 'TẠM DỪNG MIC';

    if (state.vadState === 'speaking') {
      this.sessionBtn.textContent = 'STOP';
      this.sessionBtn.className = 'mic-button session-speaking';
      this.recordLabel.textContent = 'Đang nghe bạn nói...';
      this.recordHint.textContent = 'Ngưng nói một chút để AI tự động trả lời';
      this.sendNowBtn.disabled = false;
      this.setVadBadge('Đang nói', 'speaking');
    } else if (state.isProcessingTurn) {
      this.sessionBtn.textContent = 'STOP';
      this.sessionBtn.className = 'mic-button session-listening';
      this.recordLabel.textContent = 'AI đang xử lý...';
      this.recordHint.textContent =
        'Đang nhận diện giọng nói và stream phản hồi';
      this.sendNowBtn.disabled = true;
      this.setVadBadge('Đang xử lý', 'busy');
    } else if (state.isAISpeaking) {
      this.sessionBtn.textContent = 'STOP';
      this.sessionBtn.className = 'mic-button session-listening';
      this.recordLabel.textContent = 'AI đang nói...';
      this.recordHint.textContent = state.bargeInEnabled
        ? 'Bạn có thể nói xen vào bất cứ lúc nào'
        : 'Tự động lắng nghe lại ngay khi AI nói xong';
      this.sendNowBtn.disabled = true;
      this.setVadBadge('AI đang nói', 'busy');
    } else {
      this.sessionBtn.textContent = 'STOP';
      this.sessionBtn.className = 'mic-button session-listening';
      this.recordLabel.textContent =
        'Phiên đang bật · Hãy nói tiếng Anh hoặc tiếng Việt';
      this.recordHint.textContent =
        'Nhấn nút tròn bất kỳ lúc nào để kết thúc phiên';
      this.sendNowBtn.disabled = true;
      this.setVadBadge('Đang lắng nghe', 'listening');
    }
  }
}

const KIND_LABELS = {
  summary: 'HỒ SƠ TỔNG HỢP',
  profile: 'profile',
  preference: 'preference',
  fact: 'fact',
  episode: 'episode'
};

const SOURCE_LABELS = {
  manual: 'thủ công',
  conversation: 'hội thoại',
  retain: 'AI rút ra',
  reflection: 'AI tổng hợp'
};

export function memoryMetaLabel(item) {
  const parts = [];
  if (item.name) parts.push(item.name);
  parts.push(KIND_LABELS[item.kind] || item.kind);
  parts.push(SOURCE_LABELS[item.source] || item.source);
  if (item.kind === 'episode' && item.created_at) {
    parts.push(item.created_at.slice(0, 10));
  }
  if (item.kind !== 'summary') {
    parts.push(`importance ${Math.round(item.importance * 100)}%`);
  }
  return parts.join(' · ');
}
