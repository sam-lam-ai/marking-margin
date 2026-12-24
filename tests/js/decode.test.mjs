// web/decode.js against the decisions marker/decode.py takes (tests/make_cases.py writes them).
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

import { averageMark, band, decide, languageScores, markRange, shownMark } from "../../web/decode.js";

const shared = JSON.parse(readFileSync(new URL("../fixtures/decode_cases.json", import.meta.url), "utf8"));

test("same decisions as Python on the shared cases", () => {
  assert.ok(shared.cases.length >= 50);
  for (const { name, p, settings, cut, raw, expected } of shared.cases) {
    assert.ok(Math.abs(averageMark(p) - expected.average) <= 1e-9, `${name}: average`);
    assert.equal(shownMark(p, settings.cuts), expected.mark, `${name}: shown mark`);
    assert.deepEqual(markRange(p, expected.mark, settings.level), [expected.low, expected.high], `${name}: range`);

    const { confidence, ...decision } = decide(p, settings, cut);
    assert.deepEqual(decision, { mark: expected.mark, low: expected.low, high: expected.high,
                                 handOver: expected.handOver }, name);
    assert.ok(Math.abs(confidence - expected.confidence) <= 1e-9, `${name}: confidence`);

    const scores = languageScores(raw, settings.stretch);
    assert.deepEqual(scores, expected.languages, `${name}: language scores`);
    assert.deepEqual(scores.map((score) => band(score, settings.bands)), expected.bands, `${name}: bands`);
  }
});

test("a range stops at the ends", () => {
  assert.deepEqual(markRange([1, 0, 0, 0, 0, 0], 1, 1.5), [1, 6]);
});

test("output that is not a number is refused", () => {
  for (const bad of [NaN, Infinity]) {
    assert.throws(() => decide([bad, 0, 0, 0, 0, 0], shared.cases[0].settings), /not a number/);
  }
});

test("a cut given as 1 still gives true", () => {
  assert.equal(decide([0, 0, 1, 0, 0, 0], shared.cases[0].settings, 1).handOver, true);
});

test("a model's typed array is accepted, and an essay is not cut unless said", () => {
  const settings = shared.cases[0].settings;
  const p = new Float32Array([0, 0, 1, 0, 0, 0]);
  assert.equal(decide(p, settings).mark, 3);
  assert.equal(decide(p, { ...settings, handover_line: 0.5 }).handOver, false);
  assert.equal(decide(p, { ...settings, handover_line: 0.5 }, true).handOver, true);
});

test("language scores that aren't numbers throw, as in Python", () => {
  assert.throws(() => languageScores([0, NaN], [[0, 1], [0, 1]]), /not a number/);
});
