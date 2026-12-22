// The measures shown on the pages: agreement, average difference and their intervals.
// The twin of marker/stats.py: change both together. All variances and standard deviations are over n.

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

// A small seeded random generator (mulberry32), so that a page shows the same interval every time.
function generator(seed) {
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
