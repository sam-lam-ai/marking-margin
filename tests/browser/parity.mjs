// Chrome gives exactly the marks that Python gives: 50 dev essays, and two texts of our own, marked by both.
//   node tests/browser/parity.mjs       writes eval/results/parity.json (counts and differences, no texts)
// Needs var/export/marker.int8.onnx (python -m marker.export), the datasets and Chrome.
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { copyFileSync, existsSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";

import { findChrome, openPage } from "./chrome.mjs";
import { serve } from "./serve.mjs";

const ROOT = fileURLToPath(new URL("../../", import.meta.url));
const PYTHON = join(ROOT, ".venv", "Scripts", "python.exe");
const MODEL = join(ROOT, "var", "export", "marker.int8.onnx");
const SITE = join(ROOT, "var", "parity", "site");
// Decisions are a blunt gauge: a probability can drift a long way before a mark changes.
const LARGEST_DIFFERENCE = 0.0001;
const FIELDS = ["mark", "low", "high", "handOver", "bands", "tokens", "cut", "oddOrder"];

const python = (...args) => execFileSync(PYTHON, args, { cwd: ROOT, stdio: ["ignore", "ignore", "inherit"] });

// Runs in the page: ask the worker to mark one text, then decide with the page's own code and settings.
const JUDGE = `(async () => {
  const { decide, languageScores, band } = await import("./decode.js");
  const { oddOrder } = await import("./refuse.js");
  const settings = await (await fetch("settings.json")).json();
  await ask({ type: "load", model: settings.model.file, tokenizer: "tokenizer/", maxTokens: settings.max_tokens, threads: 1 });
  window.judge = async (text) => {
    const result = await ask({ type: "mark", id: 0, text });
    const odd = oddOrder(text, settings.rules);
    const { mark, low, high, handOver } = decide(result.probs, settings, result.cut || odd);
    const bands = languageScores(result.language, settings.stretch).map((score) => band(score, settings.bands));
    return { probs: result.probs, language: result.language,
             decision: { mark, low, high, handOver, bands, tokens: result.tokens, cut: result.cut, oddOrder: odd } };
  };
})()`;

const largest = (a, b) => Math.max(...a.map((value, i) => Math.abs(value - b[i])));
const skip = !findChrome() ? "Chrome not found" : !existsSync(MODEL) ? "the exported model is not here" : false;

test("Chrome decides as Python does", { skip, timeout: 1_800_000 }, async () => {
  python("-m", "tests.make_parity_cases");
  const cases = JSON.parse(readFileSync(join(ROOT, "var", "parity", "cases.json"), "utf8"));
  python("-c", "import sys; from pathlib import Path; import build_site; build_site.build(*map(Path, sys.argv[1:]))",
         SITE, MODEL, join(ROOT, "var", "models", "ettin-68m"));
  copyFileSync(join(ROOT, "tests", "browser", "bench.html"), join(SITE, "bench.html"));
  const settings = JSON.parse(readFileSync(join(ROOT, "web", "settings.json"), "utf8"));

  const server = await serve(SITE);
  const page = await openPage(server.url + "bench.html");
  const answers = [];
  try {
    await page.waitFor("typeof ask === 'function'", 10_000);
    await page.evaluate(JUDGE);
    for (const { text } of cases) answers.push(await page.evaluate(`judge(${JSON.stringify(text)})`));
  } finally {
    await page.close();
    await server.close();
  }

  /** How many texts differ in each part of the decision, and the largest differences in the model's numbers. */
  function compare(wanted, got) {
    const differences = Object.fromEntries(FIELDS.map((field) => [field, 0]));
    let differing = 0, probability = 0, language = 0;
    wanted.forEach((one, i) => {
      const fields = FIELDS.filter((f) => JSON.stringify(one.decision[f]) !== JSON.stringify(got[i].decision[f]));
      for (const field of fields) differences[field] += 1;
      differing += fields.length > 0;
      probability = Math.max(probability, largest(one.probs, got[i].probs));
      language = Math.max(language, largest(one.language, got[i].language));
    });
    return { texts: wanted.length, differing, differences,
             largest_probability_difference: probability, largest_language_difference: language };
  }

  const own = (at) => ({ tokens: cases.at(at).decision.tokens, ...compare([cases.at(at)], [answers.at(at)]) });
  const result = {
    model_sha256: settings.model.sha256,
    dev_essays: compare(cases.slice(0, -2), answers.slice(0, -2)),
    long_text: { cut: cases.at(-2).decision.cut, ...own(-2) },
    out_of_order_text: { to_teacher: cases.at(-1).decision.handOver, ...own(-1) },
  };
  writeFileSync(join(ROOT, "eval", "results", "parity.json"), JSON.stringify(result, null, 2) + "\n");
  console.log(JSON.stringify(result, null, 2));

  assert.equal(result.dev_essays.texts, 50);
  assert.equal(result.long_text.cut, true);
  assert.equal(result.out_of_order_text.to_teacher, true);
  for (const part of [result.dev_essays, result.long_text, result.out_of_order_text]) {
    assert.equal(part.differing, 0, "Chrome and Python decide differently");
    assert.ok(part.largest_probability_difference <= LARGEST_DIFFERENCE, "Chrome and Python give other probabilities");
  }
});
