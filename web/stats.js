// The measures shown on the pages: agreement, average difference and their intervals.
// The measures are the twin of marker/stats.py: change both together. All variances and standard deviations are over n.
// The verdict at the end is for the check page only.

const SLACK = 1e-9; // room for binary arithmetic: 0.4 - 0.3 comes out a hair over 0.1

function checkLengths(a, b) {
  if (a.length !== b.length) throw new Error(`the lists differ in length: ${a.length} and ${b.length}`);
}

function meanAndVariance(values) {
  let total = 0;
  let smallest = values[0];
  let largest = values[0];
  for (const value of values) {
    total += value;
    if (value < smallest) smallest = value;
    if (value > largest) largest = value;
  }
  // A list without spread is found by looking, because its computed variance can be a tiny number above 0.
  if (smallest === largest) return [smallest, 0];
  const mean = total / values.length;
  let squares = 0;
  for (const value of values) squares += (value - mean) ** 2;
  return [mean, squares / values.length];
}

/** Quadratic weighted kappa: 1 is perfect, 0 is chance. null when it can't be worked out. */
export function qwk(a, b) {
  checkLengths(a, b);
  if (!a.length) return null;
  const [meanA, varianceA] = meanAndVariance(a);
  const [meanB, varianceB] = meanAndVariance(b);
  const below = varianceA + varianceB + (meanA - meanB) ** 2;
  if (below === 0) return null;
  let products = 0;
  if (varianceA && varianceB) {
    for (let i = 0; i < a.length; i++) products += (a[i] - meanA) * (b[i] - meanB);
  }
  return (2 * (products / a.length)) / below;
}

/** How far the AI's mean is from the human mean, in standard deviations (by default those of `human`). */
export function smd(human, ai, sd = null) {
  checkLengths(human, ai);
  if (!human.length) return null;
  const [meanHuman, variance] = meanAndVariance(human);
  const spread = sd ?? Math.sqrt(variance);
  if (spread === 0) return null;
  return (meanAndVariance(ai)[0] - meanHuman) / spread;
}

function share(a, b, hit) {
  checkLengths(a, b);
  if (!a.length) throw new Error("the lists are empty");
  let hits = 0;
  for (let i = 0; i < a.length; i++) if (hit(a[i], b[i])) hits += 1;
  return hits / a.length;
}

/** The share of essays with identical marks. */
export function same(a, b) {
  return share(a, b, (x, y) => x === y);
}

/** The share of essays whose two marks are at most `step` apart. */
export function within(a, b, step) {
  return share(a, b, (x, y) => Math.abs(x - y) <= step + SLACK);
}

/** A small seeded random generator (mulberry32), so that a page shows the same interval every time. */
export function generator(seed) {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Between the two nearest values, as numpy does.
function percentile(ordered, q) {
  const position = (ordered.length - 1) * q;
  const below = Math.floor(position);
  const above = Math.min(below + 1, ordered.length - 1);
  return ordered[below] + (position - below) * (ordered[above] - ordered[below]);
}

/**
 * The 95% interval of fn(...columns) by bootstrap over essays: all columns are resampled together.
 * [null, null] if no resample gives a figure. Its random draws differ from Python's, so the ends differ slightly.
 */
export function boot(fn, columns, { times = 2000, seed = 7 } = {}) {
  const random = generator(seed);
  for (const column of columns) checkLengths(columns[0], column);
  const n = columns[0].length;
  const drawn = new Array(n);
  const values = [];
  for (let time = 0; time < times; time++) {
    for (let i = 0; i < n; i++) drawn[i] = Math.floor(random() * n);
    const value = fn(...columns.map((column) => drawn.map((i) => column[i])));
    if (value !== null) values.push(value);
  }
  if (!values.length) return [null, null];
  values.sort((x, y) => x - y);
  return [percentile(values, 0.025), percentile(values, 0.975)];
}

// The check page: what a school's own marks say about its AI marker (design, section 8.3).

const NO_FIGURE = { value: null, low: null, high: null };

function figure(fn, columns) {
  const [low, high] = boot(fn, columns, { times: 1000 });
  return { value: fn(...columns), low, high };
}

/** The verdict and the rules that decided it, checked in this order. A limit itself counts as met. */
function judge({ n, qwk: agreement, diff }) {
  if (n < 30) return { verdict: "few", reasons: ["few"] };
  if ([diff?.value ?? null, agreement.value].includes(null)) return { verdict: "unclear", reasons: ["same_marks"] };
  const below = (value, limit) => value < limit - SLACK;
  const above = (value, limit) => value > limit + SLACK;

  const bad = [];
  if (below(agreement.high, 0.7)) bad.push("agreement_low");
  if (above(diff.low, 0.15)) bad.push("marks_high");
  if (below(diff.high, -0.15)) bad.push("marks_low");
  if (bad.length) return { verdict: "dont", reasons: bad };

  const unsure = [];
  if (below(agreement.value, 0.7)) unsure.push("agreement_below");
  if (below(agreement.low, 0.6)) unsure.push("agreement_unsure");
  if (above(Math.abs(diff.value), 0.15)) unsure.push("difference_large");
  if (below(diff.low, -0.3) || above(diff.high, 0.3)) unsure.push("difference_unsure");
  if (unsure.length) return { verdict: "unclear", reasons: unsure };
  return { verdict: "second", reasons: ["agreement_ok", "difference_ok"] };
}

/** "few", "dont", "second" or "unclear", from the number of essays and the two figures. */
export function verdict(figures) {
  return judge(figures).verdict;
}

/** One step is the smallest gap between two different marks; on a scale of more than ten steps, 5% of the scale. */
function closeStep(marks, lowest, highest) {
  const ordered = [...new Set(marks)].sort((a, b) => a - b);
  let step = Infinity;
  for (let i = 1; i < ordered.length; i++) step = Math.min(step, ordered[i] - ordered[i - 1]);
  if (step === Infinity) return 0;
  return (highest - lowest) / step > 10 + SLACK ? 0.05 * (highest - lowest) : step;
}

/** Each group's difference, in standard deviations (`sd`) of all the teachers' marks. Judged from 30 essays. */
function judgeGroups(rows, sd) {
  const groups = new Map();
  for (const row of rows) {
    if (row.group === "") continue;
    if (!groups.has(row.group)) groups.set(row.group, []);
    groups.get(row.group).push(row);
  }
  return [...groups].map(([name, members]) => {
    const n = members.length;
    if (n < 30 || sd === 0) return { name, n, diff: null, flagged: false };
    const diff = figure((teacher, ai) => smd(teacher, ai, sd),
      [members.map((row) => row.teacher), members.map((row) => row.ai)]);
    const flagged = Math.abs(diff.value) > 0.1 + SLACK && (diff.low > 0 || diff.high < 0);
    return { name, n, diff, flagged };
  });
}

/**
 * Every figure the check page shows, from rows of {teacher, ai, group, ...} and the lowest and highest possible marks.
 * The marks must be finite numbers: text would give wrong figures without a word, and null would count as 0.
 */
export function checkMarker(rows, { lowest, highest }) {
  if (![lowest, highest, ...rows.flatMap((row) => [row.teacher, row.ai])].every(Number.isFinite)) {
    throw new Error("every mark, and both ends of the scale, must be a number");
  }
  const teacher = rows.map((row) => row.teacher);
  const ai = rows.map((row) => row.ai);
  const [meanTeacher, variance] = meanAndVariance(teacher);
  const sd = Math.sqrt(variance);
  const step = closeStep([...teacher, ...ai], lowest, highest);
  // With the teachers' marks all the same, neither agreement nor difference says anything.
  const agreement = sd === 0 ? { ...NO_FIGURE } : figure(qwk, [teacher, ai]);
  const diff = sd === 0 ? { ...NO_FIGURE } : figure((h, a) => smd(h, a, sd), [teacher, ai]);
  // Gaps are rounded, so that equal ones stay equal in binary arithmetic and keep their input order.
  const furthest = rows.map((row) => ({ ...row, gap: Math.round(Math.abs(row.teacher - row.ai) * 1e9) / 1e9 }))
    .filter((row) => row.gap > 0)
    .sort((a, b) => b.gap - a.gap)
    .slice(0, 10);
  return {
    n: rows.length,
    same: same(teacher, ai),
    close: within(teacher, ai, step),
    closeStep: step,
    meanGap: meanAndVariance(ai)[0] - meanTeacher,
    qwk: agreement,
    diff,
    ...judge({ n: rows.length, qwk: agreement, diff }),
    groups: judgeGroups(rows, sd),
    furthest,
  };
}
