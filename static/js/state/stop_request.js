// Recognizes an utterance that only asks DORA to be quiet. The whole utterance
// must match, so "dừng xe lại" or "thôi kể chuyện khác đi" stay normal turns.

const NAME = '(?:dora|đôra|đora|đô ra|đo ra|do ra|đồ ra|đô da|đô gia)';
const CALL = `(?:(?:này|ê|em|bạn) )*(?:${NAME}(?: (?:ơi|à|này|nè))? )?`;
const STOP = [
  '(?:dừng|ngừng)(?: nói| kể| hát)?(?: lại)?',
  // How the recognizer often writes a short "dừng".
  'rừng(?: lại)?',
  'thôi(?: được rồi| đủ rồi)?',
  'im(?: lặng| miệng| mồm)?(?: lại)?',
  'yên(?: lặng| nào)?',
  'nín',
  'trật tự',
  'đủ rồi',
  '(?:đừng|không|thôi)(?: có)? (?:nói|kể|hát)(?: nữa)?',
  'stop(?: it| talking)?',
  '(?:be )?quiet',
  'shut up'
].join('|');
const SOFTENER = '(?: (?:đi|nhé|nha|nhá|ạ|please))*';
const ONLY_STOP = new RegExp(
  `^${CALL}(?:${STOP})${SOFTENER}(?: (?:${STOP})${SOFTENER})*(?: ${NAME}(?: (?:ơi|à|ạ))?)?$`
);

export function isStopRequest(text) {
  const words = String(text || '')
    .normalize('NFC')
    .toLowerCase()
    .replace(/[^\p{L}\p{N}\s]/gu, ' ')
    .trim()
    .replace(/\s+/g, ' ');
  return ONLY_STOP.test(words);
}
