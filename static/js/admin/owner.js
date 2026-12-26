// Clusters 1 and 2: the signed-in profile, and who spoke in the last turn.
import { IdentityClient } from '../identity/client.js';
import { $, reporter, setPressed } from './dom.js';
import { SPEAKERS, realVoiceCounts } from './turn_log.js';

export function profileCluster({ session, status, openChat }) {
  const identity = new IdentityClient();
  const say = reporter($('profileStatus'));
  $('profileName').textContent = status.profile || session.profile;
  $('noLoginNote').hidden = session.profile !== 'default';

  const show = ({ voice_samples: voices, face_samples: faces, voice_outdated: old }) => {
    $('voiceSamples').textContent = old ? `${voices} (cũ, cần đăng ký lại)` : voices;
    $('faceSamples').textContent = faces;
    $('forgetBtn').disabled = !voices && !faces;
  };
  const load = async () => show(await identity.status());

  $('enrollBtn').addEventListener('click', () => openChat('#ownerSection'));
  $('forgetBtn').addEventListener('click', () =>
    say.run(async () => {
      const { voice_samples: voices, face_samples: faces } = await identity.status();
      const sure = window.confirm(
        `Xóa ${voices} mẫu giọng và ${faces} mẫu khuôn mặt của hồ sơ này?\n\n` +
          'DORA sẽ không nhận ra chủ nhân cho tới khi đăng ký lại.'
      );
      if (!sure) return;
      await identity.forget();
      await load();
      return 'Đã xóa mẫu giọng và mặt.';
    })
  );
  say.run(load);
  // Samples are recorded in the other window.
  window.addEventListener('focus', () => say.run(load));
}

export function speakerCluster({ chat, status }) {
  const choices = { owner: $('respondOwner'), everyone: $('respondEveryone') };
  for (const [value, choice] of Object.entries(choices)) {
    choice.addEventListener('click', () =>
      chat.send('turn.options', { respond_to: value })
    );
  }
  chat.on('hello', ({ options }) => {
    const byServer = status.owner_only ? 'owner' : 'everyone';
    const chosen = options?.respond_to || byServer;
    for (const [value, choice] of Object.entries(choices)) {
      setPressed(choice, value === chosen);
    }
  });

  return (rows) => {
    const counts = realVoiceCounts(rows);
    $('realVoiceCount').textContent = counts.judged
      ? `Giọng thật trong nhật ký: ${counts.owner}/${counts.judged} lượt nhận là chủ nhân (không tính lượt giả lập).`
      : 'Chưa có lượt giọng thật nào được chấm.';
    const turn = rows.find((row) => row.voiced_seconds !== null);
    $('lastSpeaker').textContent = turn
      ? SPEAKERS[turn.speaker] || 'không chấm (chưa đăng ký giọng)'
      : 'chưa có lượt nói';
    const score = turn?.speaker_score ?? null;
    $('lastScore').textContent = score === null ? 'không có' : score.toFixed(2);
    $('scoreFill').style.width = `${Math.max(0, Math.min(1, score ?? 0)) * 100}%`;
    $('lastNoise').textContent = turn ? `${turn.noise_index.toFixed(1)} / 10` : 'không có';
    $('lastSimulated').hidden = !turn?.simulated.length;
  };
}
