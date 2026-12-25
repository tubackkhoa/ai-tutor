// Self-contained: the rest of the site's files are closed until someone signs in.

const NO_ANSWER = 'Chưa kết nối được với DORA. Bạn kiểm tra mạng rồi thử lại nhé.';

// null when signed in, otherwise a message to show.
export async function signIn({ profile, password, fetchImpl = fetch }) {
  try {
    const response = await fetchImpl('/api/auth/login', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ profile, password })
    });
    if (response.ok) return null;
    const { detail } = await response.json().catch(() => ({}));
    return typeof detail === 'string' ? detail : NO_ANSWER;
  } catch (_) {
    return NO_ANSWER;
  }
}

export async function isSignedIn(fetchImpl = fetch) {
  const response = await fetchImpl('/api/auth/me', { cache: 'no-store' }).catch(
    () => null
  );
  return Boolean(response?.ok);
}

function start() {
  const form = document.getElementById('loginForm');
  const button = document.getElementById('loginBtn');
  const message = document.getElementById('loginMessage');
  const { profile, password } = form.elements;

  // Someone still signed in arrives here through a link from another site.
  isSignedIn().then((signedIn) => {
    if (signedIn) location.replace('/');
  });

  form.addEventListener('submit', async (event) => {
    event.preventDefault();
    button.disabled = true;
    message.textContent = 'Đang mở cửa...';
    const problem = await signIn({
      profile: profile.value.trim(),
      password: password.value
    });
    if (!problem) {
      location.replace('/');
      return;
    }
    button.disabled = false;
    message.textContent = problem;
    password.select();
  });
}

if (typeof document !== 'undefined') start();
