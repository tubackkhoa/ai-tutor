// Cluster 4: every expression as a button, a tour, and a guessing game.
import { DoraFace } from '../ui/dora_face.js';
import { $, button, make, setPressed } from './dom.js';

const LIBRARY_URL = '/static/data/expressions.json';
const THUMBNAIL = 96;
const TOUR_PAUSE_MS = 600;
const CHOICES = 4;

export function faceCluster({ chat, storageKey }) {
  const cluster = $('clusterFaces');
  let intensity = 2;
  let library = null;

  const intensities = [1, 2, 3].map((value) => {
    const choice = button(String(value), 'secondary', () => {
      intensity = value;
      intensities.forEach((other) => setPressed(other, other === choice));
    });
    choice.setAttribute('aria-label', `Cường độ ${value}`);
    setPressed(choice, value === intensity);
    return choice;
  });
  $('intensityChoices').append(...intensities);

  const show = (id, strength = intensity) =>
    chat.send('face.preview', { id, intensity: strength });

  const load = async () => {
    if (library || !cluster.open) return;
    const response = await fetch(LIBRARY_URL);
    if (!response.ok) {
      $('faceStatus').textContent = 'Không tải được danh sách biểu cảm.';
      return;
    }
    if (library) return;
    library = await response.json();
    for (const [id, { label }] of Object.entries(library.expressions)) {
      const canvas = make('canvas');
      canvas.width = canvas.height = THUMBNAIL;
      canvas.setAttribute('aria-hidden', 'true');
      const choice = button('', 'face-choice', () => {
        stopTour();
        show(id);
      });
      choice.dataset.expression = id;
      choice.append(canvas, make('span', '', label));
      $('faceGrid').append(choice);
      drawStill(canvas, library, id);
    }
  };
  cluster.addEventListener('toggle', load);
  load();

  let tour = null;
  const stopTour = () => {
    clearTimeout(tour);
    tour = null;
    $('tourBtn').textContent = 'CHẠY LẦN LƯỢT';
    $('tourLabel').textContent = '';
  };
  $('tourBtn').addEventListener('click', () => {
    if (tour) {
      stopTour();
      return;
    }
    if (!library) return;
    $('tourBtn').textContent = 'DỪNG';
    const ids = Object.keys(library.expressions);
    const step = (index) => {
      if (index >= ids.length) {
        stopTour();
        return;
      }
      const { label, hold_ms: hold } = library.expressions[ids[index]];
      show(ids[index]);
      $('tourLabel').textContent = `${index + 1}/${ids.length}: ${label}`;
      tour = setTimeout(() => step(index + 1), Math.max(1000, hold) + TOUR_PAUSE_MS);
    };
    step(0);
  });

  quiz({ show, stopTour, storageKey, library: () => library });
}

/** One settled picture, drawn with a clock of its own. */
function drawStill(canvas, library, id) {
  let time = 0;
  const face = new DoraFace(canvas, library, { now: () => time, reducedMotion: true });
  face.express(id, 3);
  for (let i = 0; i < 12; i++) {
    time += 80;
    face.update();
  }
  face.blinkStart = -1;
  face.draw();
}

function quiz({ show, stopTour, storageKey, library }) {
  let results = readResults(storageKey);
  let question = null;

  const summary = () => {
    const right = results.filter(({ shown, chosen }) => shown === chosen).length;
    $('quizScore').textContent = results.length
      ? `Đoán đúng ${right}/${results.length} lần.`
      : 'Chưa có lần đoán nào.';
    $('quizClear').disabled = !results.length;
  };

  const ask = () => {
    const expressions = library()?.expressions;
    if (!expressions) return;
    stopTour();
    const ids = shuffled(Object.keys(expressions).filter((id) => id !== 'neutral'));
    question = ids[0];
    show(question, 3);
    $('quizAsk').textContent = 'DORA đang tỏ ra thế nào?';
    $('quizChoices').replaceChildren(
      ...shuffled(ids.slice(0, CHOICES)).map((id) =>
        button(expressions[id].label, 'secondary', () => answer(id))
      )
    );
    $('quizAgain').hidden = false;
  };

  const answer = (chosen) => {
    const { expressions } = library();
    results = [...results, { shown: question, chosen, at: Date.now() }].slice(-500);
    localStorage.setItem(storageKey, JSON.stringify(results));
    $('quizAsk').textContent =
      chosen === question
        ? `Đúng rồi: ${expressions[question].label}.`
        : `Đó là "${expressions[question].label}", bạn chọn "${expressions[chosen].label}".`;
    $('quizChoices').replaceChildren(button('CÂU KHÁC', 'primary-sm', ask));
    $('quizAgain').hidden = true;
    summary();
  };

  $('quizBtn').addEventListener('click', ask);
  $('quizAgain').addEventListener('click', () => question && show(question, 3));
  $('quizClear').addEventListener('click', () => {
    if (!window.confirm(`Xóa kết quả ${results.length} lần đoán khuôn mặt?`)) return;
    results = [];
    localStorage.removeItem(storageKey);
    summary();
  });
  summary();
}

function readResults(key) {
  try {
    const saved = JSON.parse(localStorage.getItem(key));
    return Array.isArray(saved) ? saved : [];
  } catch {
    return [];
  }
}

function shuffled(items) {
  return items
    .map((item) => ({ item, order: Math.random() }))
    .sort((a, b) => a.order - b.order)
    .map(({ item }) => item);
}
