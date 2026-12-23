// The verdict on a school's AI marker: the rules of the design, their order, and the figures behind them.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

import { parseRows } from "../../web/rows.js";
import { checkMarker, verdict } from "../../web/stats.js";

const figure = (value, low = value, high = value) => ({ value, low, high });
const say = ({ n = 100, qwk = figure(0.8, 0.75, 0.85), diff = figure(0, -0.1, 0.1) } = {}) => verdict({ n, qwk, diff });
const rows = (teacher, ai, group = () => "") =>
  teacher.map((t, i) => ({ line: i + 1, id: String(i + 1), teacher: t, ai: ai[i], group: group(i) }));
const cycle = (n) => Array.from({ length: n }, (_, i) => 1 + (i % 6));
const SCALE = { lowest: 1, highest: 6 };

test("29 essays are too few, 30 are enough", () => {
  assert.equal(say({ n: 29 }), "few");
  assert.equal(say({ n: 30 }), "second");
});

test("agreement: 0.70 and its interval's lower end 0.60", () => {
  assert.equal(say({ qwk: figure(0.7, 0.6, 0.8) }), "second");
  assert.equal(say({ qwk: figure(0.699, 0.65, 0.75) }), "unclear");
  assert.equal(say({ qwk: figure(0.75, 0.599, 0.85) }), "unclear");
  assert.equal(say({ qwk: figure(0.6, 0.5, 0.7) }), "unclear"); // the interval reaches 0.70
  assert.equal(say({ qwk: figure(0.6, 0.5, 0.699) }), "dont");
});

test("difference: 0.15, and its interval within 0.30", () => {
  for (const sign of [1, -1]) {
    const diff = (value, near, far) => figure(sign * value, ...[sign * near, sign * far].sort((a, b) => a - b));
    assert.equal(say({ diff: diff(0.15, 0, 0.3) }), "second");
    assert.equal(say({ diff: diff(0.151, 0.05, 0.25) }), "unclear");
    assert.equal(say({ diff: diff(0.1, -0.1, 0.301) }), "unclear");
    assert.equal(say({ diff: diff(0.3, 0.15, 0.45) }), "unclear"); // the interval touches 0.15
    assert.equal(say({ diff: diff(0.3, 0.151, 0.45) }), "dont");
  }
});

test("the rules are checked in their order", () => {
  assert.equal(say({ n: 29, qwk: figure(0.1), diff: figure(1) }), "few");
  assert.equal(say({ n: 29, diff: null }), "few");
  assert.equal(say({ qwk: figure(0.1), diff: null }), "unclear");
  assert.equal(say({ qwk: figure(0.1), diff: figure(null) }), "unclear");
  assert.equal(say({ qwk: figure(0.9), diff: figure(0.5) }), "dont");
  assert.equal(say({ qwk: figure(null) }), "unclear");
});

test("same marks: teachers'", () => {
  const found = checkMarker(rows(Array(40).fill(4), cycle(40)), SCALE);
  assert.equal(found.verdict, "unclear");
  assert.deepEqual(found.reasons, ["same_marks"]);
  assert.deepEqual(found.qwk, { value: null, low: null, high: null });
  assert.deepEqual(found.diff, { value: null, low: null, high: null });
  assert.ok(!JSON.stringify(found).includes("NaN"));
});

test("same marks: the AI's, and everybody's", () => {
  const constantAi = checkMarker(rows(cycle(60), Array(60).fill(4)), SCALE);
  assert.equal(constantAi.verdict, "dont");
  assert.equal(constantAi.qwk.value, 0);
  const all = checkMarker(rows(Array(40).fill(4), Array(40).fill(4)), { lowest: 4, highest: 4 });
  assert.deepEqual([all.verdict, all.same, all.close, all.closeStep, all.furthest], ["unclear", 1, 1, 0, []]);
});

test("the figures, and why", () => {
  const teacher = cycle(60);
  const perfect = checkMarker(rows(teacher, teacher), SCALE);
  assert.deepEqual([perfect.n, perfect.same, perfect.close, perfect.closeStep], [60, 1, 1, 1]);
  assert.deepEqual(perfect.qwk, { value: 1, low: 1, high: 1 });
  assert.deepEqual(perfect.reasons, ["agreement_ok", "difference_ok"]);
  const high = checkMarker(rows(teacher, teacher.map((t) => t + 1)), { lowest: 1, highest: 7 });
  assert.equal(high.verdict, "dont");
  assert.deepEqual(high.reasons, ["marks_high"]);
  assert.equal(high.meanGap, 1);
  assert.deepEqual([high.same, high.close], [0, 1]);
  assert.deepEqual(checkMarker(rows(teacher, teacher.map((t) => t - 1)), SCALE).reasons, ["marks_low"]);
  const reversed = checkMarker(rows(teacher, teacher.map((t) => 7 - t)), SCALE);
  assert.deepEqual(reversed.reasons, ["agreement_low"]);
  assert.deepEqual(checkMarker(rows(teacher, teacher), SCALE), perfect);
});

test("close: one step, or 5% of the scale when it has more than ten steps", () => {
  const halves = checkMarker(rows([1, 1.5, 3], [2, 1.5, 3]), { lowest: 1, highest: 6 });
  assert.equal(halves.closeStep, 0.5); // exactly ten steps of 0.5
  const fine = checkMarker(rows([50, 51, 60], [55, 57, 60]), { lowest: 0, highest: 100 });
  assert.equal(fine.closeStep, 5);
  assert.equal(fine.close, 2 / 3);
});

test("only numbers are accepted", () => {
  for (const bad of ["4", null, undefined, NaN, Infinity]) {
    for (const key of ["teacher", "ai"]) {
      const list = rows([1, 2], [1, 2]);
      list[1][key] = bad;
      assert.throws(() => checkMarker(list, SCALE), /number/, `${key}: ${bad}`);
    }
    assert.throws(() => checkMarker(rows([1, 2], [1, 2]), { lowest: bad, highest: 6 }), /number/);
  }
});

test("a group of 29 isn't judged; one of 30 is", () => {
  const teacher = cycle(89);
  const group = (i) => (i < 29 ? "small" : i < 59 ? "low" : "same");
  const ai = teacher.map((t, i) => (i < 59 ? t - 1 : t));
  const { groups } = checkMarker(rows(teacher, ai, group), SCALE);
  assert.deepEqual(groups.map((g) => [g.name, g.n, g.flagged]),
    [["small", 29, false], ["low", 30, true], ["same", 30, false]]);
  assert.equal(groups[0].diff, null);
  assert.ok(groups[1].diff.value < -0.5 && groups[1].diff.high < 0);
  assert.equal(groups[2].diff.value, 0);
});

test("a group is flagged only when the gap is above 0.10 and its interval excludes 0", () => {
  const teacher = cycle(600);
  const tiny = teacher.map((t, i) => (i % 20 === 0 ? t + 1 : t)); // sure, but only 0.03 standard deviations
  assert.equal(checkMarker(rows(teacher, tiny, () => "a"), SCALE).groups[0].flagged, false);
  const noisy = cycle(30).map((t, i) => t + (i % 2 ? 3 : -2)); // half a mark on average, but unsure
  const [group] = checkMarker(rows(cycle(30), noisy, () => "a"), SCALE).groups;
  assert.ok(Math.abs(group.diff.value) > 0.1 && group.diff.low < 0 && group.diff.high > 0);
  assert.equal(group.flagged, false);
});

test("essays without a group are in no group", () => {
  assert.deepEqual(checkMarker(rows(cycle(40), cycle(40)), SCALE).groups, []);
});

test("the ten furthest, in input order when equal", () => {
  const teacher = Array(30).fill(3);
  const ai = teacher.map((t, i) => (i === 20 ? 6 : i % 2 ? 4 : 3));
  const { furthest } = checkMarker(rows(teacher, ai), SCALE);
  assert.deepEqual(furthest.map((r) => r.line), [21, 2, 4, 6, 8, 10, 12, 14, 16, 18]);
  assert.deepEqual(furthest[0], { line: 21, id: "21", teacher: 3, ai: 6, group: "", gap: 3 });
  // 0.4 - 0.1 and 0.7 - 0.4 are the same gap, whatever binary arithmetic says.
  const equal = checkMarker(rows([0.1, 0.4], [0.4, 0.7]), { lowest: 0, highest: 1 });
  assert.deepEqual(equal.furthest.map((r) => r.line), [1, 2]);
});

test("the example can serve as a second opinion, with one class marked differently", () => {
  const { rows: list, problems, columns } = parseRows(readFileSync(new URL("../../web/example.tsv", import.meta.url), "utf8"));
  assert.deepEqual([list.length, problems.length, columns.doubt], [100, 0, null]);
  assert.ok(list.every((r) => [r.teacher, r.ai].every((m) => Number.isInteger(m) && m >= 1 && m <= 6)));
  const found = checkMarker(list, SCALE);
  assert.equal(found.verdict, "second");
  assert.deepEqual(found.groups.map((g) => g.flagged), [false, true]);
});

test("a group's gap is in standard deviations of all the teachers' marks, and 0.15 of them is enough", () => {
  const teacher = [...Array(600).fill(3), ...Array.from({ length: 600 }, (_, i) => (i % 2 ? 1 : 5))];
  const ai = teacher.map((t, i) => (i < 600 && i % 4 === 0 ? t + 1 : t)); // a quarter mark up in the narrow group
  const [narrow] = checkMarker(rows(teacher, ai, (i) => (i < 600 ? "narrow" : "wide")), SCALE).groups;
  assert.ok(Math.abs(narrow.diff.value - 0.25 / Math.sqrt(2)) < 1e-9, String(narrow.diff.value)); // 0.177
  assert.equal(narrow.flagged, true);
});
