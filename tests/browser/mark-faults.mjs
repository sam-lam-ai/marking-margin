// The mark page in real Chrome when something goes wrong, what it keeps, and how it looks on a phone and a desktop.
//   node --test tests/browser/mark-faults.mjs      leaves screenshots in var/shots/ (not in git)
// Needs what mark.mjs needs.
import assert from "node:assert/strict";
import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { test } from "node:test";

import {
  ROOT, skip, settings, strings, examples, sample, long, chinese, server, text, count, click, modelRequests,
  cached, type, submit, until, mark, fresh, emptyCache, withFile, shown, decision, failed, python, page,
} from "./mark-page.mjs";

const SHOTS = join(ROOT, "var", "shots");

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
  // The button is gone, so the focus goes to the one that does the same.
  assert.equal(await page.evaluate("document.activeElement.id"), "mark");
  await until("done");
  assert.deepEqual(await shown(), decision(python.sample));
  assert.equal((await cached()).length, 1);
});

test("a download that stops moving: given up after 30 seconds, and the retry works", { skip }, async () => {
  await fresh();
  await emptyCache();
  server.stallAfterBytes = 20_000_000;
  const start = Date.now();
  try {
    await mark(sample, "failed");
    assert.ok(Date.now() - start >= 29_000, `${Date.now() - start} ms`);
    await failed();
    assert.deepEqual(await cached(), []);
  } finally {
    server.stallAfterBytes = undefined;
  }
  await click("#retry");
  await until("done");
  assert.deepEqual(await shown(), decision(python.sample));
});

test("a slow download that keeps moving is not given up", { skip, timeout: 120_000 }, async () => {
  await fresh();
  await emptyCache();
  server.pauseMs = 20_000; // twice, so the whole download takes longer than the 30 seconds
  try {
    await mark(sample);
    assert.deepEqual(await shown(), decision(python.sample));
  } finally {
    server.pauseMs = undefined;
  }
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

test("nothing of the essay is stored on the device", { skip }, async () => {
  await fresh();
  await mark(sample);
  await click("#toggle");
  await click("#toggle");
  await mark(chinese, "refused");
  await click("#examples button");
  await submit();
  await until("done");
  const stored = await page.evaluate(`(async () => ({
    cookie: document.cookie,
    local: localStorage.length,
    session: sessionStorage.length,
    databases: (await indexedDB.databases()).length,
    caches: await caches.keys(),
  }))()`);
  assert.deepEqual(stored,
    { cookie: "", local: 0, session: 0, databases: 0, caches: ["marking-margin-model"] });
  assert.deepEqual((await page.cdp("Network.getCookies")).cookies, []);
  assert.deepEqual(await cached(), [server.url + settings.model.file]); // the one thing kept: the model
  assert.equal(await page.evaluate("location.search"), "?lang=en");
});
