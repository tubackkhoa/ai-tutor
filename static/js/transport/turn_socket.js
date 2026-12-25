export class TurnSocketClient {
  constructor(handlers) {
    this.handlers = handlers;
    this.socket = null;
    // The latest turn given to start(), for the test page.
    this.turn = null;
    this.generation = 0;
    this.connectTimer = null;
    this.messageChain = Promise.resolve();
    this.commitOnOpen = false;
  }

  start(turn) {
    this.abort();
    this.turn = turn;
    this._connect(turn, 0);
  }

  respondToVision(requestId, { images = [], unavailableReason = null }) {
    if (!this.socket || this.socket.readyState !== WebSocket.OPEN) {
      throw new Error('WebSocket is not open.');
    }
    this.socket.send(
      JSON.stringify({
        type: 'vision_response',
        request_id: requestId,
        images,
        unavailable_reason: unavailableReason
      })
    );
  }

  // Confirm a provisional (awaitCommit) turn: the pause ended the utterance.
  // Returns false when the socket is gone, so the caller resends the turn.
  commit() {
    const socket = this.socket;
    if (!socket) return false;
    if (socket.readyState === WebSocket.OPEN) {
      socket.send(JSON.stringify({ type: 'commit' }));
      return true;
    }
    if (socket.readyState === WebSocket.CONNECTING) {
      this.commitOnOpen = true;
      return true;
    }
    return false;
  }

  abort() {
    this.generation++;
    this.commitOnOpen = false;
    clearTimeout(this.connectTimer);
    this.connectTimer = null;
    this.messageChain = Promise.resolve();

    if (this.socket) {
      this.socket.onopen = null;
      this.socket.onmessage = null;
      this.socket.onerror = null;
      this.socket.onclose = null;
      if (
        this.socket.readyState === WebSocket.OPEN ||
        this.socket.readyState === WebSocket.CONNECTING
      ) {
        this.socket.close();
      }
      this.socket = null;
    }
  }

  _connect(turn, retryAttempt) {
    const generation = this.generation + 1;
    this.generation = generation;
    const protocol = location.protocol === 'https:' ? 'wss:' : 'ws:';
    const socket = new WebSocket(`${protocol}//${location.host}/ws/turn`);
    socket.binaryType = 'arraybuffer';
    this.socket = socket;

    let opened = false;
    let turnHadStarted = false;
    this.connectTimer = setTimeout(() => {
      if (
        generation === this.generation &&
        socket.readyState === WebSocket.CONNECTING
      ) {
        socket.close();
      }
    }, 12000);

    socket.onopen = () => {
      if (generation !== this.generation) return;
      opened = true;
      clearTimeout(this.connectTimer);
      socket.send(
        JSON.stringify({
          type: 'config',
          input_mode: turn.inputMode || 'audio',
          text: turn.text || null,
          history: turn.history || [],
          system_prompt: turn.systemPrompt || null,
          filename: turn.filename || 'vad.wav',
          conversation_id: turn.conversationId,
          attachments: turn.attachments || [],
          camera_mode: turn.cameraMode || 'off',
          live_visual_context: turn.liveVisualContext || null,
          live_visual_updated_at: turn.liveVisualUpdatedAt || null,
          recent_visual_age_ms: Number.isFinite(turn.recentVisualAgeMs)
            ? Math.max(0, Math.round(turn.recentVisualAgeMs))
            : null,
          await_commit: Boolean(turn.awaitCommit && turn.audio),
          initiative: turn.initiative || null,
          expressions: true,
          // Test page only: debug, respond_to, simulated, remember_simulated.
          ...turn.testFields
        })
      );
      if (turn.audio) socket.send(turn.audio);
      if (this.commitOnOpen) {
        this.commitOnOpen = false;
        socket.send(JSON.stringify({ type: 'commit' }));
      }
    };

    socket.onmessage = (event) => {
      this.messageChain = this.messageChain
        .then(async () => {
          if (generation !== this.generation) return;
          await this._handleMessage(event, () => {
            turnHadStarted = true;
          });
        })
        .catch((error) => {
          console.error('Failed to process turn message:', error);
        });
    };

    socket.onerror = () => {
      if (generation !== this.generation) return;
      this.handlers.onSocketError?.();
    };

    socket.onclose = (event) => {
      clearTimeout(this.connectTimer);
      if (generation !== this.generation) return;
      if (this.socket === socket) this.socket = null;

      if (
        !opened &&
        retryAttempt < 1 &&
        this.handlers.shouldRetry?.()
      ) {
        this.handlers.onRetry?.();
        setTimeout(() => {
          if (generation === this.generation) {
            this._connect(turn, retryAttempt + 1);
          }
        }, 400);
        return;
      }

      const closeInfo = {
        wasClean: event.wasClean,
        opened,
        turnHadStarted
      };
      this.messageChain.then(() => {
        if (generation !== this.generation) return;
        this.handlers.onClose?.(closeInfo);
      });
    };
  }

  async _handleMessage(event, markTurnStarted) {
    if (typeof event.data !== 'string') {
      this.handlers.onAudio?.(event.data);
      return;
    }

    let message;
    try {
      message = JSON.parse(event.data);
    } catch (error) {
      this.handlers.onProtocolError?.(error);
      return;
    }

    if (
      message.type === 'transcript' ||
      message.type === 'text_delta' ||
      message.type === 'tts_start'
    ) {
      markTurnStarted();
    }

    switch (message.type) {
      case 'empty_transcript':
        this.handlers.onEmptyTranscript?.(message);
        break;
      case 'transcript':
        this.handlers.onTranscript?.(message.text);
        break;
      case 'name_called':
        this.handlers.onNameCalled?.(message);
        break;
      case 'expression':
        this.handlers.onExpression?.(message);
        break;
      case 'text_delta':
        this.handlers.onTextDelta?.(message.delta);
        break;
      case 'text_done':
        this.handlers.onTextDone?.(message);
        break;
      case 'tts_start':
        await this.handlers.onTtsStart?.(message.sample_rate || 24000);
        break;
      case 'tts_done':
        this.handlers.onTtsDone?.();
        break;
      case 'tts_error':
        this.handlers.onError?.('tts_error', message.message);
        break;
      case 'turn_info':
        this.handlers.onTurnInfo?.(message);
        break;
      case 'vision_request':
        await this.handlers.onVisionRequest?.(message);
        break;
      case 'error':
        this.handlers.onError?.('error', message.message);
        break;
    }
  }
}
