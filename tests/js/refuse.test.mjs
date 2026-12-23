// web/refuse.js against the answers marker/textrules.py gives (tests/make_cases.py writes them).
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

import { countWords, oddOrder, refusal } from "../../web/refuse.js";

const shared = JSON.parse(readFileSync(new URL("../fixtures/refusal_cases.json", import.meta.url), "utf8"));

test("same word counts and answers as Python on the shared cases", () => {
  assert.equal(shared.cases.length, 136);
  for (const { name, text, words, expected, odd } of shared.cases) {
    assert.equal(countWords(text), words, `${name}: words`);
    assert.equal(refusal(text, shared.rules), expected, name);
    assert.equal(oddOrder(text, shared.rules), odd, `${name}: word order`);
  }
});
