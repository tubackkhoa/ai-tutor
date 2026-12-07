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
  }

  setStatus(text, type = 'ready') {
    this.statusEl.textContent = text;
    this.statusDot.className = 'dot';
    const statusClass = ['listening', 'speaking', 'busy', 'error'].includes(type)
      ? type
      : 'ready';
    this.statusDot.classList.add(statusClass);
  }

  setVadBadge(text, type = '') {
    this.vadBadge.textContent = text;
    this.vadBadge.className = type ? `vad-badge ${type}` : 'vad-badge';
  }

  setMeter(level, active) {
    this.meterBar.style.width = `${level}%`;
    this.meterBar.classList.toggle('active', active);
  }

  setTtsState(text) {
    this.ttsState.textContent = text;
  }

  setTtsProgress(percent) {
    this.ttsProgress.style.width = `${percent}%`;
  }

  scrollConversationToBottom() {
    this.conversationEl.scrollTop = this.conversationEl.scrollHeight;
  }

  appendMessage(role, initialText = '') {
    this.conversationEl.querySelector('#emptyPlaceholder')?.remove();

    const box = document.createElement('div');
    box.className = `message ${
      role === 'user' ? 'user-message' : 'ai-message'
    }`;

    const heading = document.createElement('div');
    heading.className = 'message-heading';
    const icon = document.createElement('span');
    icon.textContent = role === 'user' ? '🎤' : '🤖';
    heading.append(icon, role === 'user' ? ' BẠN NÓI' : ' AI TUTOR');

    const content = document.createElement('div');
    content.className = 'message-content';
    content.textContent = initialText;

    box.append(heading, content);
    this.conversationEl.appendChild(box);
    this.scrollConversationToBottom();
    return content;
  }

  clearConversation() {
    this.conversationEl.replaceChildren();
    const placeholder = document.createElement('div');
    placeholder.className = 'placeholder';
    placeholder.id = 'emptyPlaceholder';
    placeholder.textContent =
      'Nhấn nút micro để bắt đầu phiên trò chuyện tiếng Anh tự nhiên.';
    this.conversationEl.appendChild(placeholder);
  }

  updatePromptBadge(isCustom) {
    this.togglePromptBtn.textContent = isCustom
      ? '⚙ System Prompt (Tùy chỉnh)'
      : '⚙ System Prompt';
    this.togglePromptBtn.classList.toggle('active', isCustom);
  }

  refreshSessionUI(state) {
    if (!state.sessionActive) {
      this.sessionBtn.textContent = '🎙';
      this.sessionBtn.className = 'mic-button';
      this.recordLabel.textContent = 'Nhấn để bắt đầu phiên nói chuyện';
      this.recordHint.textContent =
        'AI tự nhận diện khi bạn nói và tự gửi khi bạn ngừng nói';
      this.pauseMicBtn.disabled = true;
      this.pauseMicBtn.classList.remove('active');
      this.pauseMicBtn.textContent = '⏸ Tạm dừng mic';
      this.sendNowBtn.disabled = true;
      this.setMeter(0, false);
      this.setVadBadge('Chưa bật');
      return;
    }

    this.pauseMicBtn.disabled = false;

    if (state.micPaused) {
      this.sessionBtn.textContent = '■';
      this.sessionBtn.className = 'mic-button';
      this.recordLabel.textContent = 'Mic đang tạm dừng';
      this.recordHint.textContent =
        'Nhấn "Tiếp tục mic" để nói hoặc nhấn nút tròn để kết thúc phiên';
      this.pauseMicBtn.classList.add('active');
      this.pauseMicBtn.textContent = '▶ Tiếp tục mic';
      this.sendNowBtn.disabled = true;
      this.setMeter(0, false);
      this.setVadBadge('Tạm dừng');
      return;
    }

    this.pauseMicBtn.classList.remove('active');
    this.pauseMicBtn.textContent = '⏸ Tạm dừng mic';

    if (state.vadState === 'speaking') {
      this.sessionBtn.textContent = '■';
      this.sessionBtn.className = 'mic-button session-speaking';
      this.recordLabel.textContent = 'Đang nghe bạn nói...';
      this.recordHint.textContent = 'Ngưng nói một chút để AI tự động trả lời';
      this.sendNowBtn.disabled = false;
      this.setVadBadge('Đang nói', 'speaking');
    } else if (state.isProcessingTurn) {
      this.sessionBtn.textContent = '■';
      this.sessionBtn.className = 'mic-button session-listening';
      this.recordLabel.textContent = 'AI đang xử lý...';
      this.recordHint.textContent =
        'Đang nhận diện giọng nói và stream phản hồi';
      this.sendNowBtn.disabled = true;
      this.setVadBadge('Đang xử lý', 'busy');
    } else if (state.isAISpeaking) {
      this.sessionBtn.textContent = '■';
      this.sessionBtn.className = 'mic-button session-listening';
      this.recordLabel.textContent = 'AI đang nói...';
      this.recordHint.textContent = state.bargeInEnabled
        ? 'Bạn có thể nói xen vào bất cứ lúc nào'
        : 'Tự động lắng nghe lại ngay khi AI nói xong';
      this.sendNowBtn.disabled = true;
      this.setVadBadge('AI đang nói', 'busy');
    } else {
      this.sessionBtn.textContent = '■';
      this.sessionBtn.className = 'mic-button session-listening';
      this.recordLabel.textContent = 'Phiên đang bật · Hãy nói tiếng Anh';
      this.recordHint.textContent =
        'Nhấn nút tròn bất kỳ lúc nào để kết thúc phiên';
      this.sendNowBtn.disabled = true;
      this.setVadBadge('Đang lắng nghe', 'listening');
    }
  }
}
