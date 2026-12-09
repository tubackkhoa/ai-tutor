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
  const blocked = Boolean(
    echoBlocked ||
    (isAISpeaking && !bargeInEnabled) ||
    (isProcessingTurn && !visualWaitCanBeInterrupted)
  );
  return { blocked, visualWaitCanBeInterrupted };
}

export function shouldAbortForSpeechStart({
  visualWaitCanBeInterrupted,
  speechStarted
}) {
  return Boolean(visualWaitCanBeInterrupted && speechStarted);
}
