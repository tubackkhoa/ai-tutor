// With barge-in on the microphone is never closed; the echo guard only serves
// sessions that wait for DORA to finish.
export function microphoneGate({
  isProcessingTurn,
  hasPendingVision,
  isAISpeaking,
  bargeInEnabled,
  echoBlocked
}) {
  const visualWaitCanBeInterrupted = Boolean(
    isProcessingTurn && hasPendingVision
  );
  const busy =
    isAISpeaking || (isProcessingTurn && !visualWaitCanBeInterrupted);
  return {
    blocked: Boolean(!bargeInEnabled && (echoBlocked || busy)),
    visualWaitCanBeInterrupted
  };
}

export function shouldAbortForSpeechStart({
  visualWaitCanBeInterrupted,
  speechStarted
}) {
  return Boolean(visualWaitCanBeInterrupted && speechStarted);
}
