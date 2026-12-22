// web/stats.js against the figures marker/stats.py gives (tests/make_cases.py writes them).
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

import { boot, qwk, same, smd, within } from "../../web/stats.js";

const shared = JSON.parse(readFileSync(new URL("../fixtures/stats_cases.json", import.meta.url), "utf8"));

function close(actual, expected, label, tolerance = 1e-9) {
  if (expected === null) assert.equal(actual, null, label);
  else {
    assert.equal(typeof actual, "number", label);
    assert.ok(Math.abs(actual - expected) <= tolerance, `${label}: ${actual}, Python gives ${expected}`);
  }
}

test("same figures as Python on the shared cases", () => {
  assert.ok(shared.cases.length >= 50);
  for (const { name, a, b, step, sd, expected } of shared.cases) {
    close(qwk(a, b), expected.qwk, `${name}: qwk`);
    close(smd(a, b, sd), expected.smd, `${name}: smd`);
    close(same(a, b), expected.same, `${name}: same`);
    close(within(a, b, step), expected.within, `${name}: within`);
  }
});

test("intervals close to Python's", () => {
  assert.equal(shared.boot.length, 5);
  for (const { name, a, b, expected } of shared.boot) {
    const interval = boot(qwk, [a, b]);
    close(interval[0], expected[0], `${name}: low`, 0.03);
    close(interval[1], expected[1], `${name}: high`, 0.03);
  }
});

test("the same seed gives the same interval", () => {
  const [{ a, b }] = shared.boot;
  const once = boot(qwk, [a, b], { times: 200 });
  assert.deepEqual(boot(qwk, [a, b], { times: 200 }), once);
  assert.notDeepEqual(boot(qwk, [a, b], { times: 200, seed: 8 }), once);
});

test("no spread gives null, never NaN", () => {
  assert.equal(qwk([3, 3, 3], [3, 3, 3]), null);
  assert.equal(qwk([], []), null);
  assert.equal(smd([], []), null);
  assert.equal(smd([0.1, 0.1, 0.1], [0.2, 0.2, 0.2]), null);
  assert.deepEqual(boot(qwk, [[3, 3, 3], [3, 3, 3]], { times: 50 }), [null, null]);
});

test("bad lists are refused", () => {
  for (const measure of [qwk, smd, same, (a, b) => within(a, b, 1)]) {
    assert.throws(() => measure([1, 2, 3], [1, 2]), /length/);
  }
  assert.throws(() => same([], []), /empty/);
  assert.throws(() => within([], [], 1), /empty/);
});
