// web/clean.js on the same texts as marker/model.py (tests/test_model.py).
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

import { cleanText } from "../../web/clean.js";

const cases = JSON.parse(readFileSync(new URL("../fixtures/clean_cases.json", import.meta.url), "utf8"));

test("same clean-up as Python on the shared texts", () => {
  assert.ok(cases.length >= 5);
  for (const [name, text, expected] of cases) assert.equal(cleanText(text), expected, name);
});
