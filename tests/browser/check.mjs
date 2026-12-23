// The check page in real Chrome, with a site built without any model.
//   node --test tests/browser/check.mjs      leaves screenshots in var/shots/ (not in git)
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { existsSync, mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { after, before, test } from "node:test";
import { fileURLToPath } from "node:url";

import { findChrome, openPage } from "./chrome.mjs";
import { serve } from "./serve.mjs";

const ROOT = fileURLToPath(new URL("../../", import.meta.url));
const PYTHON = join(ROOT, ".venv", "Scripts", "python.exe");
const SITE = join(ROOT, "var", "check", "site");
const SHOTS = join(ROOT, "var", "shots");
const skip = !findChrome() ? "Chrome not found" : !existsSync(PYTHON) ? "no Python environment" : false;

let server, page;

const text = (selector) => page.evaluate(`document.querySelector(${JSON.stringify(selector)}).innerText`);
const count = (selector) => page.evaluate(`document.querySelectorAll(${JSON.stringify(selector)}).length`);
const click = (selector) => page.evaluate(`document.querySelector(${JSON.stringify(selector)}).click()`);
const lang = () => page.evaluate("document.documentElement.lang");

async function open() {
  await page.cdp("Page.navigate", { url: server.url + "check.html" });
  await page.waitFor("document.readyState === 'complete' && !document.getElementById('old') && !window.stale", 10_000);
}

/** A fresh page, in English. */
async function fresh() {
  await page.evaluate("window.stale = true");
  await open();
  if (await lang() !== "en") await click("#toggle");
}

const paste = (marks) => page.evaluate(`(() => {
  const box = document.getElementById("marks");
  box.value = ${JSON.stringify(marks)};
  box.dispatchEvent(new Event("input"));
  document.getElementById("input-form").requestSubmit();
})()`);

const choose = (id, value) => page.evaluate(`(() => {
  const field = document.getElementById(${JSON.stringify(id)});
  field.value = ${JSON.stringify(value)};
  field.dispatchEvent(new Event("change"));
})()`);

async function example() {
  await click("#example");
  await page.waitFor("document.querySelector('.verdict.second')", 10_000);
}

const lines = (n, line) => Array.from({ length: n }, (_, i) => line(i)).join("\n");

before(async () => {
  if (skip) return;
  execFileSync(PYTHON, ["-c", "import sys; from pathlib import Path; import build_site; build_site.build(Path(sys.argv[1]))",
    SITE], { cwd: ROOT, stdio: ["ignore", "ignore", "inherit"] });
  server = await serve(SITE);
  page = await openPage(server.url + "check.html");
  await page.waitFor("!document.getElementById('old')", 10_000);
});

after(async () => {
  await page?.close();
  await server?.close();
});

test("the browser's language picks the first view", { skip }, async () => {
  for (const [accept, wanted, title] of [["zh-HK", "zh-Hant", "檢查你的 AI 評分工具"], ["en-GB", "en", "Check your own AI marker"]]) {
    const agent = await page.evaluate("navigator.userAgent");
    await page.cdp("Emulation.setUserAgentOverride", { userAgent: agent, acceptLanguage: accept });
    await page.evaluate("window.stale = true");
    await open();
    assert.equal(await lang(), wanted);
    assert.equal(await text("h1"), title);
  }
});

test("the example gives a verdict, one flagged class and the figures", { skip }, async () => {
  await fresh();
  await example();
  const verdictBox = await text("#verdict");
  for (const wanted of ["Can serve as a second opinion", "A second opinion, not a grade. The teacher decides.",
    "Passing never means that the AI can mark alone.", "Essays used: 100.", "invented marks",
    "groups concerned: 1."]) assert.ok(verdictBox.includes(wanted), wanted);
  const details = await text("#details");
  assert.match(details, /Marked lower than the teacher does/);
  assert.match(details, /No clear gap/);
  assert.equal(await count("#details tbody tr"), 12); // ten furthest and two classes
  assert.equal(await page.evaluate("Math.abs(Math.round(document.getElementById('verdict').getBoundingClientRect().top))"), 0);
  await click("#rules summary");
  const rules = await text("#rules");
  assert.match(rules, /700 invented schools/);
  assert.match(rules, /in 97\.4% of schools/);
});

test("switching the language keeps the result", { skip }, async () => {
  await fresh();
  await example();
  await click("#toggle");
  assert.equal(await lang(), "zh-Hant");
  const verdictBox = await text("#verdict");
  assert.ok(verdictBox.includes("可作第二意見") && verdictBox.includes("這只是第二意見，不是正式分數，最後由老師決定。"));
  assert.equal(await count("#details tbody tr"), 12);
  assert.equal(await page.evaluate("document.activeElement.id"), "toggle");
});

test("a line that can't be read is listed, and the verdict says so", { skip }, async () => {
  await fresh();
  await paste("teacher\tai\n" + lines(40, (i) => `${1 + (i % 6)}\t${1 + (i % 6)}`) + "\n4\tabsent\n\n3\t");
  assert.match(await text("#verdict"), /Lines that could not be read: 2\./);
  assert.match(await text("#read-count"), /Lines read: 40\. Lines not read: 2\./);
  const unread = await text("#unread");
  assert.match(unread, /42\s+4 \| absent\s+The AI's mark is not a number/);
  assert.match(unread, /44\s+3 \|\s+No AI mark/);
});

test("same marks: agreement can't be worked out, and nothing is NaN", { skip }, async () => {
  await fresh();
  for (const marks of [lines(40, (i) => `4\t${1 + (i % 6)}`), lines(40, () => "4\t4")]) {
    await paste(marks);
    assert.match(await text("#verdict"), /Not clear yet[\s\S]*All the teachers' marks are the same/);
    assert.match(await text("#details"), /Can't be worked out/);
    assert.doesNotMatch(await text("body"), /NaN|Infinity|undefined|null/);
  }
});

test("a guess at the columns gives no verdict until it is confirmed", { skip }, async () => {
  await fresh();
  await paste(lines(40, (i) => `7,5,${1 + (i % 6)},5`)); // decimal commas between commas
  assert.match(await text("#verdict"), /Check the columns first/);
  assert.equal(await text("#details"), "");
  await choose("column-group", ""); // changing a column is not yet saying that the table is right
  assert.match(await text("#verdict"), /Check the columns first/);
  await click("#confirm");
  assert.equal(await page.evaluate("document.activeElement.id"), "verdict");
  assert.doesNotMatch(await text("#verdict"), /Check the columns first/);
  assert.notEqual(await text("#details"), "");
});

test("one column can't be both marks", { skip }, async () => {
  await fresh();
  await example();
  await choose("column-ai", "1");
  assert.match(await text("#verdict"), /two different columns/);
  assert.equal(await count(".verdict.second"), 0);
  assert.equal(await text("#details"), "");
  await choose("column-ai", "2");
  assert.equal(await count(".verdict.second"), 1);
});

test("the scale can be changed, and a wrong one is said", { skip }, async () => {
  await fresh();
  await example();
  await choose("highest", "100");
  assert.match(await text("#details"), /Within 4\.95 of each other/);
  await choose("highest", "4");
  assert.match(await text("#scale-warning"), /outside this scale/);
  await choose("highest", "0");
  assert.match(await text("#scale-warning"), /must be above/);
  assert.match(await text("#details"), /Within 1 of each other/);
});

test("changing the marks takes the old verdict away", { skip }, async () => {
  await fresh();
  await example();
  await page.evaluate("document.getElementById('marks').dispatchEvent(new Event('input'))");
  assert.equal(await text("#verdict"), "");
  assert.equal(await page.evaluate("document.getElementById('read').hidden"), true);
});

test("phone and desktop, light and dark, both languages: no sideways scrolling", { skip, timeout: 300_000 }, async () => {
  mkdirSync(SHOTS, { recursive: true });
  const shot = async (name, whole) => {
    const { data } = await page.cdp("Page.captureScreenshot", { captureBeyondViewport: whole });
    writeFileSync(join(SHOTS, `${name}.png`), Buffer.from(data, "base64"));
  };
  for (const width of [375, 1280]) {
    for (const scheme of ["light", "dark"]) {
      await page.cdp("Emulation.setDeviceMetricsOverride",
        { width, height: width === 375 ? 812 : 800, deviceScaleFactor: 1, mobile: width === 375 });
      await page.cdp("Emulation.setEmulatedMedia", { features: [{ name: "prefers-color-scheme", value: scheme }] });
      for (const language of ["en", "zh"]) {
        const name = `check-${language}-${scheme}-${width}`;
        await fresh();
        if (language === "zh") await click("#toggle");
        await page.evaluate("scrollTo(0, 0)");
        await shot(`${name}-empty`, false);
        await example();
        await click("#rules summary");
        await page.evaluate("document.getElementById('verdict').scrollIntoView()");
        await shot(`${name}-verdict`, false);
        await shot(`${name}-whole`, true);
        // Lines that can't be read make the widest table.
        await paste("teacher\tai\n5\t4\nabsent from the test, see the note in the register\t3");
        const [scroll, inner] = await page.evaluate(
          "[document.documentElement.scrollWidth, document.documentElement.clientWidth]");
        assert.ok(scroll <= inner && inner <= width, `${name}: ${scroll} wide in ${inner}`);
        await shot(`${name}-unread`, true);
      }
    }
  }
});

test("no errors, and nothing from anywhere else", { skip }, async () => {
  assert.deepEqual(page.errors(), []);
  assert.deepEqual(page.requests().filter((url) => !url.startsWith(server.url) && !url.startsWith("data:")), []);
});
