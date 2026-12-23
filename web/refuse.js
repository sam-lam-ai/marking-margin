// Which texts get no mark, and which have their words out of order. The twin of marker/textrules.py: change both together.
import commonWords from "./common_words.json" with { type: "json" };
import oddPairs from "./odd_pairs.json" with { type: "json" };

const COMMON = new Set(commonWords);
// Common in code, rare in essays. A row of three or more _ or = counts once: worksheets have lines to write on.
const SYMBOLS = /_{3,}|={3,}|[{}[\]<>=_;]/g;
// word -> the common words that hardly ever follow it (eval/make_odd_pairs.py).
const ODD = new Map(Object.entries(oddPairs).map(([first, seconds]) => [first, new Set(seconds)]));
const WORD = /[A-Za-z]+(?:['’][A-Za-z]+)*/g;
const SPACES = /^[ \t\r\n\u00a0]+$/;

export function countWords(text) {
  return (text.match(WORD) ?? []).length;
}

/**
 * Every two words with only spaces between them, in lower case. A number or a stop between two words separates them, and
 * letters used as labels ("Plan A", "World War I") pair with nothing.
 */
function neighbours(text) {
  const found = [...text.matchAll(WORD)];
  const beside = found.slice(1).map((next, i) => SPACES.test(text.slice(found[i].index + found[i][0].length, next.index)));
  const label = found.map(([word], i) => i > 0 && beside[i - 1]
    && (word === "A" || (word === "I" && /^[A-Z]/.test(found[i - 1][0]))));
  const lower = found.map(([word]) => word.toLowerCase().replaceAll("’", "'"));
  return beside.flatMap((near, i) => (near && !label[i] && !label[i + 1] ? [[lower[i], lower[i + 1]]] : []));
}

/** Why a text gets no mark ("not_english", "short" or "repeated"), or null if it gets one. */
export function refusal(text, rules) {
  let letters = 0;
  let latin = 0;
  for (const c of text) {
    if (/\p{L}/u.test(c)) {
      letters += 1;
      if (/[A-Za-z]/.test(c)) latin += 1;
    }
  }
  if (letters === 0 || latin / letters < rules.letters) return "not_english";
  const words = (text.match(WORD) ?? []).map((word) => word.toLowerCase().replaceAll("’", "'"));
  if (words.length < rules.min_words) return "short";
  if (words.filter((word) => COMMON.has(word)).length / words.length < rules.common) return "not_english";
  if ((text.match(SYMBOLS) ?? []).length / letters > rules.symbols) return "not_english";
  const runs = words.slice(4).map((_, i) => words.slice(i, i + 5).join(" "));
  if (new Set(runs).size / runs.length < rules.distinct) return "repeated";
  return null;
}

/**
 * Whether the words are out of order, so often that the teacher should mark the essay. It never refuses a text, because
 * real essays by new learners can look like this.
 */
export function oddOrder(text, rules) {
  const odd = neighbours(text).filter(([first, second]) => ODD.get(first)?.has(second)).length;
  return odd > 0 && odd / countWords(text) > rules.odd_pairs;
}
