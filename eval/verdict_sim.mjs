// How often does the check page give each verdict? Invented schools mark invented essays, and the page's own
// checkMarker() judges them.
//   node eval/verdict_sim.mjs        writes eval/results/verdict_sim.json (about a minute)
import { writeFileSync } from "node:fs";
import { availableParallelism } from "node:os";
import { isMainThread, parentPort, Worker, workerData } from "node:worker_threads";

import { checkMarker, qwk, smd } from "../web/stats.js";

const SCHOOLS = 700;
const SIZES = [30, 50, 100, 200];
const SEED = 2026;
const CALIBRATION = 200_000;
const SHARES = [0.08, 0.22, 0.30, 0.25, 0.12, 0.03]; // of the marks 1 to 6
// Where a standard normal quality is cut so that the marks come in those shares.
const CUTS = [-1.405072, -0.524401, 0.253347, 1.036433, 1.880794];
const VERDICTS = ["few", "dont", "second", "unclear"];
// The true agreement each marker is to have; "too_high" is the good one, shifted by a true difference of a third.
const MARKERS = { good: { qwk: 0.8 }, borderline: { qwk: 0.7 }, weak: { qwk: 0.51 }, too_high: { qwk: 0.8, smd: 1 / 3 } };

/** Standard normal draws from a small seeded generator (mulberry32, then Box and Muller). */
function normals(seed) {
  let state = seed >>> 0;
  const uniform = () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  return () => Math.sqrt(-2 * Math.log(1 - uniform())) * Math.cos(2 * Math.PI * uniform());
}

const mark = (quality) => 1 + CUTS.filter((cut) => quality > cut).length;

/** The AI sees the same quality through noise; the sum is scaled back, so that the same cuts give the same shares. */
const aiMark = (quality, error, { noise, shift }) => mark((quality + noise * error) / Math.sqrt(1 + noise ** 2) + shift);

/** The value between low and high at which the rising function reaches `target`. */
function solve(rising, target, low, high) {
  for (let step = 0; step < 30; step++) {
    const middle = (low + high) / 2;
    if (rising(middle) < target) low = middle;
    else high = middle;
  }
  return (low + high) / 2;
}

/** Each marker's noise and shift, found on many essays, with the true figures they give. */
function calibrate() {
  const draw = normals(SEED);
  const quality = Array.from({ length: CALIBRATION }, draw);
  const error = Array.from({ length: CALIBRATION }, draw);
  const teacher = quality.map(mark);
  const marksOf = (marker) => quality.map((q, i) => aiMark(q, error[i], marker));
  return Object.fromEntries(Object.entries(MARKERS).map(([name, wanted]) => {
    const noise = solve((x) => -qwk(teacher, marksOf({ noise: x, shift: 0 })), -wanted.qwk, 0, 5);
    const shift = wanted.smd ? solve((x) => smd(teacher, marksOf({ noise, shift: x })), wanted.smd, 0, 2) : 0;
    const ai = marksOf({ noise, shift });
    return [name, { noise, shift, qwk: qwk(teacher, ai), smd: smd(teacher, ai) }];
  }));
}

/** One school: its own essays, drawn from a seed that depends only on marker, size and school number. */
function school(marker, markerNumber, size, number) {
  const draw = normals(SEED + 1 + markerNumber * 1_000_000 + size * 1000 + number);
  const rows = Array.from({ length: size }, () => {
    const quality = draw();
    return { group: "", teacher: mark(quality), ai: aiMark(quality, draw(), marker) };
  });
  return checkMarker(rows, { lowest: 1, highest: 6 }).verdict;
}

/** The share of schools given each verdict, for one marker (by its number) and every size. */
function judgeMarker(marker, markerNumber) {
  return Object.fromEntries(SIZES.map((size) => {
    const counts = Object.fromEntries(VERDICTS.map((verdict) => [verdict, 0]));
    for (let number = 0; number < SCHOOLS; number++) counts[school(marker, markerNumber, size, number)] += 1;
    return [size, Object.fromEntries(VERDICTS.map((verdict) => [verdict, counts[verdict] / SCHOOLS]))];
  }));
}

if (!isMainThread) {
  parentPort.postMessage(judgeMarker(...workerData));
} else {
  const started = Date.now();
  const markers = calibrate();
  // One thread for each marker, at most four; a marker's figures don't depend on where it runs.
  const threads = Math.min(4, availableParallelism());
  const waiting = Object.values(markers).map((marker, number) => [marker, number]);
  const found = [];
  await Promise.all(Array.from({ length: threads }, async () => {
    while (waiting.length) {
      const [marker, number] = waiting.shift();
      found[number] = await new Promise((resolve, reject) => {
        new Worker(new URL(import.meta.url), { workerData: [marker, number] }).on("message", resolve).on("error", reject);
      });
    }
  }));
  Object.values(markers).forEach((marker, number) => { marker.sizes = found[number]; });
  const result = { schools: SCHOOLS, seed: SEED, calibration_essays: CALIBRATION, shares_of_marks: SHARES, markers };
  writeFileSync(new URL("results/verdict_sim.json", import.meta.url), JSON.stringify(result, null, 2) + "\n");
  console.log(JSON.stringify(result, null, 1));
  console.log(`${((Date.now() - started) / 1000).toFixed(0)} s`);
}
