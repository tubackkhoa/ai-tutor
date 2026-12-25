// The signed-in profile. The server decides access; this only sends the browser
// to the login page and keeps two people on one computer apart.

const ASK_ATTEMPTS = 3;
const ASK_AGAIN_MS = 400;

// Profile "default" (no login on this server) keeps the original keys.
export function profileStorageKey(base, profile) {
  return profile === 'default' ? base : `${base}:${profile}`;
}

// { state: 'in', profile, displayName, testControls }, { state: 'out' } or { state: 'unknown' }
export async function askSession(fetchImpl) {
  try {
    const response = await fetchImpl('/api/auth/me', { cache: 'no-store' });
    if (response.status === 401) return { state: 'out' };
    if (!response.ok) return { state: 'unknown' };
    const me = await response.json();
    return {
      state: 'in',
      profile: me.profile,
      displayName: me.display_name,
      testControls: me.test_controls === true
    };
  } catch (_) {
    return { state: 'unknown' };
  }
}

export async function openSession({
  target = globalThis.window,
  logoutButton = null,
  wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms))
} = {}) {
  const fetchImpl = target.fetch.bind(target);
  let leaving = false;
  const leave = () => {
    leaving = true;
    target.location.replace('/login');
  };

  let checking = null;
  // After a refused request or socket: only a real 401 leaves the page, so a
  // network problem never does.
  const check = () => {
    checking ||= askSession(fetchImpl).then((answer) => {
      checking = null;
      if (answer.state === 'out' && !leaving) leave();
      return answer;
    });
    return checking;
  };

  // Every client on the page gets the same reaction to an ended session.
  target.fetch = async (...request) => {
    const response = await fetchImpl(...request);
    if (response.status === 401) check();
    return response;
  };
  // The Back button may restore a page from before the logout.
  target.addEventListener('pageshow', (event) => {
    if (event.persisted) check();
  });

  let answer = await check();
  for (let tries = 1; answer.state === 'unknown' && tries < ASK_ATTEMPTS; tries++) {
    await wait(ASK_AGAIN_MS);
    answer = await check();
  }
  // Leaving: the rest of the page must not start.
  if (answer.state === 'out') return new Promise(() => {});

  // Without an answer, use separate keys rather than somebody else's.
  const profile = answer.profile || 'unknown';
  if (logoutButton && answer.state === 'in' && profile !== 'default') {
    logoutButton.hidden = false;
    logoutButton.textContent = `ĐĂNG XUẤT / ${answer.displayName || profile}`;
    logoutButton.addEventListener('click', async () => {
      logoutButton.disabled = true;
      const response = await fetchImpl('/api/auth/logout', {
        method: 'POST'
      }).catch(() => null);
      if (response && (response.ok || response.status === 401)) {
        leave();
        return;
      }
      logoutButton.disabled = false;
      logoutButton.textContent = 'CHƯA ĐĂNG XUẤT ĐƯỢC, THỬ LẠI';
    });
  }

  return {
    profile,
    testControls: Boolean(answer.testControls),
    check,
    storageKey: (base) => profileStorageKey(base, profile)
  };
}
