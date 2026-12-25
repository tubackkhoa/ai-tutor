export const $ = (id) => document.getElementById(id);

/** An element with text; children may be elements or strings. */
export function make(tag, className = '', ...children) {
  const element = document.createElement(tag);
  if (className) element.className = className;
  element.append(...children);
  return element;
}

export function button(text, className, onClick) {
  const element = make('button', className, text);
  element.type = 'button';
  element.addEventListener('click', onClick);
  return element;
}

/** A choice or switch whose state shows in words, not only in color. */
export function setPressed(element, on) {
  element.setAttribute('aria-pressed', String(on));
  element.classList.toggle('active', on);
}

/** Runs an action and shows its error, or its result, in one status line. */
export function reporter(line) {
  const say = (text, { error = false } = {}) => {
    line.textContent = text;
    line.classList.toggle('error', error);
  };
  say.run = async (action) => {
    try {
      const text = await action();
      if (typeof text === 'string') say(text);
    } catch (error) {
      say(error.message, { error: true });
    }
  };
  return say;
}
