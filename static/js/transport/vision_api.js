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

