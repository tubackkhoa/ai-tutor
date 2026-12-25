// The conversation page's side of the test page. Without TEST_CONTROLS on the
// server nothing else is loaded, shown or sent.

const WATCHED = ['onTranscript', 'onTextDone', 'onAudio', 'onTurnInfo'];

/**
 * options: enabled, profile, capture, playback, face, view, prompts, promptKey,
 * state() -> { active, paused, enrolling }, activeTurn() -> the request behind
 * the events that are arriving now.
 */
export function openTestLink({ enabled, ...options }) {
  let bench = null;

  const ready = (async () => {
    if (!enabled) return false;
    try {
      const { TestBench } = await import('./test_bench.js');
      bench = new TestBench(options);
      return true;
    } catch (error) {
      console.warn('Test controls are unavailable:', error);
      return false;
    }
  })();

  return {
    ready,

    /** Turn handlers that also tell the test page; the page's own run first. */
    watch(handlers) {
      const watched = { ...handlers };
      for (const name of WATCHED) {
        watched[name] = (...args) => {
          const result = handlers[name]?.(...args);
          bench?.[name](...args);
          return result;
        };
      }
      return watched;
    },

    /** A turn request with the test fields, or the same request unchanged. */
    prepare(request) {
      return bench ? bench.prepare(request) : request;
    },

    /** Voice samples of the owner must never contain a simulated voice. */
    stopSimulation() {
      bench?.stopSimulation();
    },

    /** A request for silence is shown without becoming a turn. */
    interruptionShown(request) {
      bench?.interruptionShown(request);
    },

    replyPaused() {
      bench?.count('pauses');
    },

    replyResumed() {
      bench?.count('resumes');
    }
  };
}
