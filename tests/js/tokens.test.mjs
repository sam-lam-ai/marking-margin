// The browser's tokenizer against Python's (tests/make_token_cases.py writes what Python gives).
// Needs the downloaded tokenizer, so it skips itself where that is missing, as in CI.
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { test } from "node:test";

import { cleanText } from "../../web/clean.js";

const read = (path) => JSON.parse(readFileSync(new URL(`../../${path}`, import.meta.url), "utf8"));
const there = (path) => existsSync(new URL(`../../${path}`, import.meta.url));
const FOLDER = "var/models/ettin-68m/";
const FIT = "var/token_cases.json"; // fit essays' texts come from the datasets, so they never go into git

/** The names of the cases whose ids differ, so that a failure doesn't print thousands of numbers. */
async function differing(cases) {
  const { Tokenizer } = await import("@huggingface/tokenizers");
  const tokenizer = new Tokenizer(read(FOLDER + "tokenizer.json"), read(FOLDER + "tokenizer_config.json"));
  return cases
    .filter(({ text, ids }) => JSON.stringify(tokenizer.encode(cleanText(text)).ids) !== JSON.stringify(ids))
    .map(({ name }) => name);
}

const skip = (needed) => (there(needed) ? false : `${needed} is not here`);

test("same token ids as Python on 20 odd texts", { skip: skip(FOLDER + "tokenizer.json") }, async () => {
  const cases = read("tests/fixtures/odd_texts.json");
  assert.equal(cases.length, 20);
  assert.deepEqual(await differing(cases), []);
});

test("same token ids as Python on 200 fit essays", { skip: skip(FOLDER + "tokenizer.json") || skip(FIT) }, async () => {
  const cases = read(FIT);
  assert.equal(cases.length, 200);
  assert.deepEqual(await differing(cases), []);
});
