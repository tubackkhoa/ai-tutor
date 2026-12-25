// The conversation page's side of the test page. Without TEST_CONTROLS on the
// server nothing else is loaded, shown or sent.

const STATUS_URL = '/api/admin/status';
const WATCHED = ['onTranscript', 'onTextDone', 'onAudio', 'onTurnInfo'];

/**
 * options: profile, capture, playback, face, view, prompts, promptKey,
 * state() -> { active, paused, enrolling }, activeTurn() -> the request behind
 * the events that are arriving now.
 */
export function openTestLink(options, { fetchImpl = (...request) => fetch(...request) } = {}) {
  let bench = null;

  const ready = (async () => {
    try {
      const response = await fetchImpl(STATUS_URL, { cache: 'no-store' });
      if (!response.ok) return false;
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

    replyPaused() {
      bench?.count('pauses');
    },

    replyResumed() {
      bench?.count('resumes');
    }
  };
}
