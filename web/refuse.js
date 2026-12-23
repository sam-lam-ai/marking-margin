// Which texts get no mark. The twin of marker/textrules.py: change both together.
import commonWords from "./common_words.json" with { type: "json" };
import oddPairs from "./odd_pairs.json" with { type: "json" };

const COMMON = new Set(commonWords);
// Common in code, rare in essays. A row of three or more _ or = counts once: worksheets have lines to write on.
const SYMBOLS = /_{3,}|={3,}|[{}[\]<>=_;]/g;
// word -> the common words that hardly ever follow it (eval/make_odd_pairs.py).
const ODD = new Map(Object.entries(oddPairs).map(([first, seconds]) => [first, new Set(seconds)]));
const ODD_LEAST = 2; // one odd pair can happen in any sentence
const WORD = /[A-Za-z]+(?:['’][A-Za-z]+)*/g;

export function countWords(text) {
  return (text.match(WORD) ?? []).length;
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
  const odd = words.slice(1).filter((second, i) => ODD.get(words[i])?.has(second)).length;
  if (odd >= ODD_LEAST && odd / words.length > rules.odd_pairs) return "not_english";
  const runs = words.slice(4).map((_, i) => words.slice(i, i + 5).join(" "));
  if (new Set(runs).size / runs.length < rules.distinct) return "repeated";
  return null;
}
