// The mark page in real Chrome, with the site's own model.
//   node --test tests/browser/mark.mjs      leaves screenshots in var/shots/ (not in git)
// Needs var/export/marker.int8.onnx, the tokenizer in var/models/ and Chrome. What the page shows is held to what
// Python says about the same texts (tests/make_page_cases.py).
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { after, before, test } from "node:test";
import { fileURLToPath } from "node:url";

import { findChrome, openPage } from "./chrome.mjs";
import { serve } from "./serve.mjs";
import { makeFolder, removeFolder } from "./with-page.mjs";

const ROOT = fileURLToPath(new URL("../../", import.meta.url));
const PYTHON = join(ROOT, ".venv", "Scripts", "python.exe");
const MODEL = join(ROOT, "var", "export", "marker.int8.onnx");
const TOKENIZER = join(ROOT, "var", "models", "ettin-68m");
const SHOTS = join(ROOT, "var", "shots");
const skip = !findChrome() ? "Chrome not found" : !existsSync(PYTHON) ? "no Python environment"
  : !existsSync(MODEL) ? "the exported model is not here" : false;

const read = (path) => JSON.parse(readFileSync(join(ROOT, path), "utf8"));
const settings = read("web/settings.json");
const strings = read("web/strings.json");
const comments = read("web/comments.json");
const examples = existsSync(join(ROOT, "web", "examples.json")) ? read("web/examples.json") : [];
const SKILLS = ["cohesion", "syntax", "vocabulary", "phraseology", "grammar", "conventions"];

const sample = readFileSync(join(ROOT, "tests", "fixtures", "essay_400.txt"), "utf8").replaceAll("\r\n", "\n");
const long = examples.map((example) => example.text).join("\n\n"); // about 2,000 words or more
const chinese = "我認為學校應該在九時開始上課，因為學生需要更多睡眠，上課時才能專心。".repeat(3);
const twenty = "I think that the school day should start later because many students are very tired in the morning.";
const paragraph = sample.split("\n\n")[2];
const repeated = Array(5).fill(paragraph).join("\n\n");
// Texts of our own with their words shuffled; before() takes the first one that the word-order rule catches.
const bad = read("tests/fixtures/bad_inputs.json").filter((item) => item.kind === "shuffled").map((item) => item.text);
let shuffled;

let server, page, folder, site, python;

const q = JSON.stringify;
const text = (selector) => page.evaluate(`document.querySelector(${q(selector)})?.innerText ?? ""`);
const texts = (selector) => page.evaluate(`[...document.querySelectorAll(${q(selector)})].map((n) => n.innerText)`);
const count = (selector) => page.evaluate(`document.querySelectorAll(${q(selector)}).length`);
const click = (selector) => page.evaluate(`document.querySelector(${q(selector)}).click()`);
const stage = () => page.evaluate("document.getElementById('result').dataset.stage");
const hidden = (id) => page.evaluate(`document.getElementById(${q(id)}).hidden`);
const modelRequests = () => page.requests().filter((url) => url.endsWith(".onnx")).length;
const cached = () => page.evaluate(
  "caches.open('marking-margin-model').then((c) => c.keys()).then((keys) => keys.map((k) => k.url))");

const type = (value) => page.evaluate(`(() => {
  const box = document.getElementById("essay");
  box.value = ${q(value)};
  box.dispatchEvent(new Event("input"));
})()`);
const submit = () => page.evaluate("document.getElementById('mark-form').requestSubmit()");
const until = (wanted, ms = 90_000) => page.waitFor(`document.getElementById('result').dataset.stage === ${q(wanted)}`, ms);
async function mark(value, wanted = "done") {
  await type(value);
  await submit();
  await until(wanted);
}

/** Load the page afresh, in English. The model in the browser's cache stays. */
async function fresh() {
  await page.evaluate("window.stale = true");
  await page.cdp("Page.navigate", { url: server.url + "index.html?lang=en" });
  await page.waitFor("document.readyState === 'complete' && !window.stale"
    + " && document.querySelector('#mark:enabled') !== null", 10_000);
}
const emptyCache = () => page.evaluate("caches.delete('marking-margin-model')");

/** Run with one file of the site changed, and put it back. */
async function withFile(name, change, run) {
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
const shown = () => page.evaluate(`(() => {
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
const decision = ({ mark, low, high, handOver, bands }) => ({ mark, low, high, handOver, bands });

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

test("before the first click: what the page does, that the essay stays, and what is downloaded", { skip }, async () => {
  const body = await text("main");
  assert.ok(body.includes(strings.en["mark.intro"]));
  assert.ok(body.includes("Your essay stays on this device."));
  assert.match(await text("#download-note"), /about 86 MB[\s\S]*69 MB/);
  assert.match(await text("#download-note"), /about 1\.0 s/);
  assert.equal(await count("#examples button"), 8);
  assert.equal(modelRequests(), 0);
});

test("an empty box and a refused text download nothing", { skip }, async () => {
  for (const [value, ...wanted] of [
    ["", strings.en["mark.empty"]],
    ["  \n\t ", strings.en["mark.empty"]],
    [chinese, "Not suitable for marking", "This doesn't look like English writing.", strings.en["mark.not_english_more"]],
    [twenty, "Not suitable for marking", "At least 50 English words are needed."],
    [repeated, "Not suitable for marking", "Large parts of the text are repeated."],
  ]) {
    await type(value);
    await submit();
    const result = await text("#result");
    for (const part of wanted) assert.ok(result.includes(part), `${part} in ${result}`);
    assert.equal(await count("#result .strip"), 0);
  }
  assert.deepEqual([python.chinese.refusal, python.twenty.refusal, python.repeated.refusal],
    ["not_english", "short", "repeated"]);
  assert.equal(modelRequests(), 0);
});

test("marks the sample as Python does, and shows everything about it", { skip }, async () => {
  await page.evaluate(`(() => {
    window.bar = [];
    const bar = document.getElementById("bar");
    new MutationObserver(() => bar.hasAttribute("value") && window.bar.push([bar.value, bar.max]))
      .observe(bar, { attributes: true });
  })()`);
  await page.evaluate("caches.open('marking-margin-model').then((c) => c.put('marker-old.onnx', new Response('old')))");
  await mark(sample);
  const wanted = python.sample;
  assert.deepEqual(await shown(), decision(wanted));
  const result = await text("#result");
  assert.ok(result.includes(wanted.handOver ? "Ask the teacher" : "Second opinion only"), result);
  assert.ok(result.includes(`Mark ${wanted.mark} out of 6`), result);
  assert.ok(result.includes(wanted.low === wanted.high ? `Likely range: ${wanted.low}`
    : `Likely range: ${wanted.low} to ${wanted.high}`), result);
  assert.ok(result.includes(comments.marks[wanted.mark].en));
  assert.equal(await count("#result .skills li"), 6);
  assert.equal(await count("#result .comment"), 3);
  for (const comment of await texts("#result .comment p")) {
    assert.ok(SKILLS.some((skill, i) => comments.skills[skill][wanted.bands[i]].en === comment), comment);
  }
  assert.equal(await count("#result .limits li"), 6);
  assert.equal(await page.evaluate("document.querySelector('#result .limits li:last-child').innerText"),
    "A second opinion, not a grade. The teacher decides.");
  assert.equal(await page.evaluate("document.querySelector('#result a').getAttribute('href')"), "trust.html?lang=en");
  assert.doesNotMatch(await text("body"), /NaN|undefined|null|\{\w+\}/);
  assert.ok(!result.includes("A human marker"));
  assert.equal(await hidden("status"), true);

  const bar = await page.evaluate("window.bar");
  assert.ok(bar.length > 0 && bar.every(([value, max]) => max === settings.model.bytes && value <= max), q(bar.slice(-2)));
  assert.equal(bar.at(-1)[0], settings.model.bytes);
  assert.deepEqual(await cached(), [server.url + settings.model.file]); // the older file is gone
  assert.deepEqual(page.errors(), []);
});

test("a changed text takes the result away", { skip }, async () => {
  await type(sample + " More.");
  assert.equal(await text("#result"), "");
});

test("the eight examples are marked live, with the human mark beside them", { skip, timeout: 200_000 }, async () => {
  for (const [i, example] of examples.entries()) {
    await click(`#examples button:nth-of-type(${i + 1})`);
    assert.equal(await text("#result"), "");
    await submit();
    await until("done");
    assert.deepEqual(await shown(), decision(python[example.id]), example.id);
    const result = await text("#result");
    assert.ok(result.includes(`A human marker gave this essay ${example.mark} out of 6.`), result);
    assert.ok(result.includes(example.credit), result);
  }
  const found = examples.map((example) => ({ ...python[example.id], human: example.mark }));
  assert.ok(found.filter((one) => one.handOver).length >= 2);
  assert.ok(found.some((one) => !one.handOver && one.mark !== one.human));
});

test("language switch keeps the result, the text and the focus", { skip }, async () => {
  await mark(sample);
  const before = await shown();
  await click("#toggle");
  assert.equal(await page.evaluate("document.documentElement.lang"), "zh-Hant");
  assert.equal(await stage(), "done");
  assert.deepEqual(await shown(), before);
  const result = await text("#result");
  assert.ok(result.includes(before.handOver ? "建議老師重看" : "只供參考"), result);
  assert.ok(result.includes("這只是第二意見，不是正式分數，最後由老師決定。"));
  assert.ok(result.includes(comments.marks[before.mark].zh));
  assert.equal(await page.evaluate("document.getElementById('essay').value"), sample);
  assert.equal(await page.evaluate("document.activeElement.id"), "toggle");
  await click("#toggle");

  // Switched while the essay is being marked: the result comes in the language now chosen.
  await type(examples[0].text);
  await submit();
  assert.equal(await stage(), "working");
  await click("#toggle");
  assert.equal(await text("#status-text"), strings.zh["mark.marking"]);
  await until("done");
  assert.ok((await text("#result")).includes(comments.marks[python[examples[0].id].mark].zh));
  await click("#toggle");
});

test("long essay: the cut note and Ask the teacher", { skip }, async () => {
  await mark(long);
  assert.equal(python.long.cut, true);
  assert.deepEqual(await shown(), decision(python.long));
  const result = await text("#result");
  assert.ok(result.includes("Ask the teacher"));
  assert.ok(result.includes(
    `Only the first ${python.long.wordsRead} words were read, so the teacher should mark this one.`), result);
});

test("words out of order go to the teacher, with a line that says why", { skip }, async () => {
  await mark(shuffled);
  assert.equal(python.shuffled.refusal, null);
  assert.deepEqual(await shown(), decision(python.shuffled));
  assert.equal(python.shuffled.handOver, true);
  assert.ok((await text("#result")).includes(
    "The order of the words looks unusual, so the teacher should mark this one."));
});

test("latest essay wins", { skip }, async () => {
  const first = examples[0];
  const second = examples.find((example) => python[example.id].mark !== python[first.id].mark);
  await page.evaluate(`(() => {
    window.seen = [];
    new MutationObserver(() => {
      const mark = document.querySelector("#result .mark");
      if (mark) window.seen.push(mark.innerText);
    }).observe(document.getElementById("result"), { childList: true });
  })()`);
  // Sent one right after the other, and then with the first already in the model's hands.
  for (const wait of [0, 150]) {
    await type(first.text);
    await page.evaluate(`(async () => {
      const form = document.getElementById("mark-form");
      const box = document.getElementById("essay");
      form.requestSubmit();
      if (${wait}) await new Promise((done) => setTimeout(done, ${wait}));
      box.value = ${q(second.text)};
      box.dispatchEvent(new Event("input"));
      window.seen = [];
      form.requestSubmit();
    })()`);
    await until("done");
    await new Promise((done) => setTimeout(done, 1500)); // nothing late may replace it
    assert.deepEqual(await shown(), decision(python[second.id]));
    assert.deepEqual([...new Set(await page.evaluate("window.seen"))], [`Mark ${python[second.id].mark} out of 6`]);
  }
  // A refusal also replaces an essay that is still being marked.
  await type(first.text);
  await page.evaluate(`(() => {
    const box = document.getElementById("essay");
    document.getElementById("mark-form").requestSubmit();
    box.value = ${q(twenty)};
    box.dispatchEvent(new Event("input"));
    document.getElementById("mark-form").requestSubmit();
  })()`);
  await new Promise((done) => setTimeout(done, 3000));
  assert.equal(await stage(), "refused");
  assert.equal(await hidden("status"), true);
});

test("no requests after loading, from the page or its worker", { skip }, async () => {
  const before = page.requests().length;
  await mark(sample);
  await mark(examples[1].text);
  assert.equal(page.requests().length, before);
  const own = (url) => url.startsWith(server.url) || url.startsWith("data:");
  assert.deepEqual(page.requests().filter((url) => !own(url) || url.includes("?") && !url.includes("index.html?")), []);
});

test("second visit: the model comes from the cache", { skip }, async () => {
  await fresh();
  const before = modelRequests();
  await mark(sample);
  assert.equal(modelRequests(), before);
  assert.deepEqual(await shown(), decision(python.sample));
});

const failed = async () => {
  const result = await text("#result");
  assert.ok(result.includes(strings.en["mark.failed_load"]), result);
  assert.equal(await count("#result #retry"), 1);
  assert.equal(await count("#result .strip"), 0);
  assert.equal(await hidden("status"), true);
};

test("broken download: a message and a retry button, nothing kept, and the retry works", { skip }, async () => {
  await fresh();
  await emptyCache();
  server.breakAfterBytes = 30_000_000; // only the model is longer
  try {
    await mark(sample, "failed");
    await failed();
    assert.deepEqual(await cached(), []);
  } finally {
    server.breakAfterBytes = undefined;
  }
  await click("#retry");
  await until("done");
  assert.deepEqual(await shown(), decision(python.sample));
  assert.equal((await cached()).length, 1);
});

test("a file that isn't the published one is not kept or used", { skip }, async () => {
  await emptyCache();
  await withFile("settings.json", (json) => json.replace(settings.model.sha256, "0".repeat(64)), async () => {
    await fresh();
    await mark(sample, "failed");
    await failed();
    assert.deepEqual(await cached(), []);
  });
});

test("cache refused: the essay is still marked", { skip }, async () => {
  const refuse = "caches.open = () => Promise.reject(new Error('refused'));\n";
  await withFile("worker.js", (code) => refuse + code, async () => {
    await fresh();
    await mark(sample);
    assert.deepEqual(await shown(), decision(python.sample));
  });
});

test("output that isn't a number gives a message and no mark", { skip }, async () => {
  for (const output of ["probs", "language"]) {
    await withFile("worker.js", (code) => code.replace(`Array.from(output.${output}.data)`,
      `Array.from(output.${output}.data, () => NaN)`), async () => {
      await fresh();
      await mark(sample, "failed");
      const result = await text("#result");
      assert.ok(result.includes(strings.en["mark.failed_mark"]), result);
      assert.equal(await count("#result #retry"), 1);
      assert.equal(await count("#result .strip"), 0);
    });
  }
});

test("no WebAssembly: a clear message and no download", { skip }, async () => {
  const { identifier } = await page.cdp("Page.addScriptToEvaluateOnNewDocument", { source: "delete window.WebAssembly" });
  try {
    await fresh();
    const before = modelRequests();
    await mark(sample, "nowasm");
    assert.ok((await text("#result")).includes(strings.en["mark.no_wasm"]));
    assert.equal(modelRequests(), before);
  } finally {
    await page.cdp("Page.removeScriptToEvaluateOnNewDocument", { identifier });
  }
});

test("phone and desktop, light and dark, both languages: no sideways scrolling", { skip, timeout: 300_000 }, async () => {
  mkdirSync(SHOTS, { recursive: true });
  const shot = async (name, whole) => {
    const { data } = await page.cdp("Page.captureScreenshot", { captureBeyondViewport: whole });
    writeFileSync(join(SHOTS, `${name}.png`), Buffer.from(data, "base64"));
  };
  /** One state of the page in all eight views; switching keeps it. */
  async function views(state) {
    for (const width of [375, 1280]) {
      for (const scheme of ["light", "dark"]) {
        await page.cdp("Emulation.setDeviceMetricsOverride",
          { width, height: width === 375 ? 812 : 800, deviceScaleFactor: 1, mobile: width === 375 });
        await page.cdp("Emulation.setEmulatedMedia", { features: [{ name: "prefers-color-scheme", value: scheme }] });
        for (const language of ["en", "zh"]) {
          if ((await page.evaluate("document.documentElement.lang")).slice(0, 2) !== language) await click("#toggle");
          const name = `mark-${language}-${scheme}-${width}-${state}`;
          await page.evaluate("scrollTo(0, 0)");
          await shot(name, false);
          await shot(`${name}-whole`, true);
          if (state !== "empty") {
            await page.evaluate("document.getElementById('result').scrollIntoView()");
            await shot(`${name}-result`, false);
          }
          const [scroll, inner] = await page.evaluate(
            "[document.documentElement.scrollWidth, document.documentElement.clientWidth]");
          assert.ok(scroll <= inner && inner <= width, `${name}: ${scroll} wide in ${inner}`);
        }
      }
    }
  }
  const example = (handOver) => examples.findIndex((one) => python[one.id].handOver === handOver);
  await fresh();
  await views("empty");
  for (const [state, handOver] of [["ask", true], ["second", false]]) {
    await click(`#examples button:nth-of-type(${example(handOver) + 1})`);
    await submit();
    await until("done");
    await views(state);
  }
  await mark(long);
  await views("long");
  await mark(chinese, "refused");
  await views("refused");
  await emptyCache();
  await fresh();
  server.breakAfterBytes = 30_000_000;
  try {
    await mark(sample, "failed");
    await views("error");
  } finally {
    server.breakAfterBytes = undefined;
  }
});
