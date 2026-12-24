// From the model's output to what a visitor sees: the mark, its range, and whether to ask the teacher.
// The twin of marker/decode.py: change both together. Numbers are added in the same order as there.
// `settings` is web/settings.json; p is the six probabilities, for the marks 1 to 6.

export function averageMark(p) {
  let total = 0;
  for (let i = 0; i < p.length; i++) total += (i + 1) * p[i];
  if (!Number.isFinite(total)) throw new Error("the model's output is not a number");
  return total;
}

/** 1 + the number of cut-offs at or below the average mark. */
export function shownMark(p, cuts) {
  const average = averageMark(p);
  return 1 + cuts.filter((cut) => average >= cut).length;
}

/**
 * The run of marks around the shown one, grown by the likelier neighbour until its total probability reaches `level`.
 */
export function markRange(p, shown, level) {
  let low = shown;
  let high = shown;
  let total = p[shown - 1];
  while (total < level && (low > 1 || high < 6)) {
    const below = low > 1 ? p[low - 2] : -1;
    const above = high < 6 ? p[high] : -1;
    if (below >= above) { // equal neighbours: the lower mark joins first
      low -= 1;
      total += below;
    } else {
      high += 1;
      total += above;
    }
  }
  return [low, high];
}

/** `cut` sends the essay to the teacher whatever the model says: only its start was read, its words are out of order, or it is short. */
export function decide(p, settings, cut = false) {
  const mark = shownMark(p, settings.cuts);
  const [low, high] = markRange(p, mark, settings.level);
  const confidence = p[mark - 1];
  return { mark, low, high, confidence, handOver: Boolean(cut) || confidence < settings.handover_line };
}

/** Each score as a + b * raw, rounded to the nearest half step (ties go up) and kept within 1.0 to 5.0. */
export function languageScores(raw, stretch) {
  return stretch.map(([a, b], i) => {
    const score = a + b * raw[i];
    if (!Number.isFinite(score)) throw new Error("the model's output is not a number");  // else it would show as a band
    return Math.min(5, Math.max(1, Math.floor(2 * score + 0.5) / 2));
  });
}

/** 0 to 3: the number of borders at or below the score. */
export function band(score, bands) {
  return bands.filter((border) => score >= border).length;
}
