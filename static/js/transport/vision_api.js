export async function observeLiveFrame({
  conversationId,
  image,
  question = 'Describe the current scene briefly.',
  priorContext = null,
  fetchImpl = null
}) {
  const requestFetch = fetchImpl || globalThis.fetch.bind(globalThis);
  const response = await requestFetch('/api/vision/observe', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      conversation_id: conversationId,
      image,
      question,
      prior_context: priorContext
    })
  });
  if (!response.ok) {
    const payload = await response.json().catch(() => ({}));
    throw new Error(payload.detail || 'Live vision request failed.');
  }
  return response.json();
}

// Local face check on the server; no AI service receives the picture.
export async function lookAtFaces({ conversationId, image, fetchImpl = null }) {
  const requestFetch = fetchImpl || globalThis.fetch.bind(globalThis);
  const response = await requestFetch('/api/vision/look', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ conversation_id: conversationId, image })
  });
  if (!response.ok) throw new Error('Face check failed.');
  return response.json();
}
