// What the two checks of the mark page share: the site, built with its own model, Chrome, Python's answers about the
// same texts (tests/make_page_cases.py) and the few things a visitor does.
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { after, before } from "node:test";
import { fileURLToPath } from "node:url";

import { findChrome, openPage } from "./chrome.mjs";
import { serve } from "./serve.mjs";
import { makeFolder, removeFolder } from "./with-page.mjs";

export const ROOT = fileURLToPath(new URL("../../", import.meta.url));
const PYTHON = join(ROOT, ".venv", "Scripts", "python.exe");
const MODEL = join(ROOT, "var", "export", "marker.int8.onnx");
const TOKENIZER = join(ROOT, "var", "models", "ettin-68m");
export const skip = !findChrome() ? "Chrome not found" : !existsSync(PYTHON) ? "no Python environment"
  : !existsSync(MODEL) ? "the exported model is not here" : false;

export const read = (path) => JSON.parse(readFileSync(join(ROOT, path), "utf8"));
export const settings = read("web/settings.json");
export const strings = read("web/strings.json");
export const comments = read("web/comments.json");
export const examples = existsSync(join(ROOT, "web", "examples.json")) ? read("web/examples.json") : [];
export const SKILLS = ["cohesion", "syntax", "vocabulary", "phraseology", "grammar", "conventions"];

export const sample = readFileSync(join(ROOT, "tests", "fixtures", "essay_400.txt"), "utf8").replaceAll("\r\n", "\n");
export const long = examples.map((example) => example.text).join("\n\n"); // about 2,000 words or more
export const chinese = "我認為學校應該在九時開始上課，因為學生需要更多睡眠，上課時才能專心。".repeat(3);
export const twenty = "I think that the school day should start later because many students are very tired in the morning.";
const paragraph = sample.split("\n\n")[2];
export const repeated = Array(5).fill(paragraph).join("\n\n");
// Texts of our own with their words shuffled; before() takes the first one that the word-order rule catches.
const bad = read("tests/fixtures/bad_inputs.json").filter((item) => item.kind === "shuffled").map((item) => item.text);
export let shuffled;

export let server, page, site, python;
let folder;

export const q = JSON.stringify;
export const text = (selector) => page.evaluate(`document.querySelector(${q(selector)})?.innerText ?? ""`);
export const texts = (selector) => page.evaluate(`[...document.querySelectorAll(${q(selector)})].map((n) => n.innerText)`);
export const count = (selector) => page.evaluate(`document.querySelectorAll(${q(selector)}).length`);
export const click = (selector) => page.evaluate(`document.querySelector(${q(selector)}).click()`);
export const stage = () => page.evaluate("document.getElementById('result').dataset.stage");
export const hidden = (id) => page.evaluate(`document.getElementById(${q(id)}).hidden`);
export const modelRequests = () => page.requests().filter((url) => url.endsWith(".onnx")).length;
export const cached = () => page.evaluate(
  "caches.open('marking-margin-model').then((c) => c.keys()).then((keys) => keys.map((k) => k.url))");

export const type = (value) => page.evaluate(`(() => {
  const box = document.getElementById("essay");
  box.value = ${q(value)};
  box.dispatchEvent(new Event("input"));
})()`);
export const submit = () => page.evaluate("document.getElementById('mark-form').requestSubmit()");
export const until = (wanted, ms = 90_000) => page.waitFor(`document.getElementById('result').dataset.stage === ${q(wanted)}`, ms);
export async function mark(value, wanted = "done") {
  await type(value);
  await submit();
  await until(wanted);
}

/** Load the page afresh, in English. The model in the browser's cache stays. */
export async function fresh() {
  await page.evaluate("window.stale = true");
  await page.cdp("Page.navigate", { url: server.url + "index.html?lang=en" });
  await page.waitFor("document.readyState === 'complete' && !window.stale"
    + " && document.querySelector('#mark:enabled') !== null", 10_000);
}
export const emptyCache = () => page.evaluate("caches.delete('marking-margin-model')");

/** Run with one file of the site changed, and put it back. */
export async function withFile(name, change, run) {
  const path = join(site, name);
  const before = readFileSync(path, "utf8");
  writeFileSync(path, change(before));
  try {
    return await run();
  } finally {
    writeFileSync(path, before);
  }
}

/** What the page shows of a result, in the terms Python uses. */
export const shown = () => page.evaluate(`(() => {
  const result = document.getElementById("result");
  const strip = [...result.querySelectorAll(".strip span")];
  const inRange = strip.flatMap((cell, i) => (cell.classList.contains("in") ? [i + 1] : []));
  return {
    mark: strip.findIndex((cell) => cell.classList.contains("shown")) + 1,
    low: inRange[0], high: inRange.at(-1),
    handOver: result.querySelector(".summary").classList.contains("ask"),
    bands: [...result.querySelectorAll(".skills li")].map((item) => Number(item.dataset.band)),
  };
})()`);
export const decision = ({ mark, low, high, handOver, bands }) => ({ mark, low, high, handOver, bands });

before(async () => {
  if (skip) return;
  folder = makeFolder({});
  site = join(folder, "site");
  execFileSync(PYTHON, ["-c", "import sys; from pathlib import Path; import build_site; "
    + "build_site.build(*map(Path, sys.argv[1:]))", site, MODEL, TOKENIZER], { cwd: ROOT });
  const caught = "import json, sys; from marker.textrules import RULES, odd_order, refusal; "
    + "print(next(i for i, t in enumerate(json.load(sys.stdin)) if not refusal(t, RULES) and odd_order(t, RULES)))";
  shuffled = bad[Number(execFileSync(PYTHON, ["-c", caught], { cwd: ROOT, input: q(bad) }))];
  const named = { sample, long, shuffled, chinese, twenty, repeated,
    ...Object.fromEntries(examples.map((example) => [example.id, example.text])) };
  const [input, output] = [join(folder, "texts.json"), join(folder, "cases.json")];
  writeFileSync(input, q(Object.values(named)));
  execFileSync(PYTHON, ["-m", "tests.make_page_cases", input, output], { cwd: ROOT, stdio: "ignore" });
  const answers = JSON.parse(readFileSync(output, "utf8"));
  python = Object.fromEntries(Object.keys(named).map((name, i) => [name, answers[i]]));
  server = await serve(site);
  page = await openPage(server.url + "index.html?lang=en");
  await page.waitFor("document.querySelector('#mark:enabled') !== null", 10_000);
}, { timeout: 300_000 });

after(async () => {
  await page?.close();
  await server?.close();
  if (folder) await removeFolder(folder);
});

/** The page says that the model couldn't be loaded, and offers another try. */
export const failed = async () => {
  const result = await text("#result");
  assert.ok(result.includes(strings.en["mark.failed_load"]), result);
  assert.equal(await count("#result #retry"), 1);
  assert.equal(await count("#result .strip"), 0);
  assert.equal(await hidden("status"), true);
};
