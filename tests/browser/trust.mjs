// The results page in real Chrome, with a site built without any model.
//   node --test tests/browser/trust.mjs      leaves screenshots in var/shots/ (not in git)
// tests/fixtures/trust_page.json holds every word and figure of the page. After a change that is meant, record it again
// with this command and read the file's diff line by line:
//   RECORD=1 node --test tests/browser/trust.mjs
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
const SHOTS = join(ROOT, "var", "shots");
const FIXTURE = join(ROOT, "tests", "fixtures", "trust_page.json");
const skip = !findChrome() ? "Chrome not found" : !existsSync(PYTHON) ? "no Python environment" : false;
const IDS = ["3", "4", "6a", "6b", "1", "5", "2", "7a", "7b"];

let server, page, folder, site;

const run = (js) => page.evaluate(js);
const count = (selector) => run(`document.querySelectorAll(${JSON.stringify(selector)}).length`);
const all = (selector) => run(`[...document.querySelectorAll(${JSON.stringify(selector)})].map((node) => node.textContent)`);
const body = () => run("document.querySelector('main').textContent");
const card = (id) => run(`document.querySelector('.target[data-id="${id}"]').textContent`);
const ready = () => page.waitFor(
  "document.querySelectorAll('.target').length === 9 && !window.stale", 10_000);

async function open(query) {
  await run("window.stale = true").catch(() => {});
  await page.cdp("Page.navigate", { url: server.url + "trust.html" + query });
  await ready();
}

/**
 * The title, the heading and the report as lines: one for every element, with its classes, its attributes and its own
 * words. A table row is one line. In a chart, the attributes are where each mark is drawn.
 */
const read = () => run(`(() => {
  const tidy = (text) => text.replace(/\\s+/g, " ").trim();
  const lines = ["title: " + document.title, "h1: " + tidy(document.querySelector("h1").textContent)];
  const walk = (node, depth) => {
    const attributes = [...node.attributes].map((a) => " " + a.name + "=" + JSON.stringify(a.value)).join("");
    const row = node.tagName === "TR";
    const words = row ? [...node.children].map((cell) => tidy(cell.textContent)).join(" | ")
      : tidy([...node.childNodes].filter((child) => child.nodeType === 3).map((child) => child.data).join(" "));
    lines.push("  ".repeat(depth) + node.tagName.toLowerCase() + attributes + (words ? ": " + words : ""));
    if (!row) for (const child of node.children) walk(child, depth + 1);
  };
  walk(document.getElementById("report"), 0);
  return lines;
})()`);

async function size(width, height) {
  await page.cdp("Emulation.setDeviceMetricsOverride", { width, height, deviceScaleFactor: 1, mobile: width < 700 });
}

async function shot(name, whole = true) {
  const { data } = await page.cdp("Page.captureScreenshot", { format: "png", captureBeyondViewport: whole });
  writeFileSync(join(SHOTS, `${name}.png`), Buffer.from(data, "base64"));
}

before(async () => {
  if (skip) return;
  mkdirSync(SHOTS, { recursive: true });
  folder = makeFolder({});
  site = join(folder, "site");
  execFileSync(PYTHON, ["-c", "import sys; from pathlib import Path; import build_site; build_site.build(Path(sys.argv[1]))",
    site], { cwd: ROOT, stdio: ["ignore", "ignore", "inherit"] });
  server = await serve(site);
  page = await openPage(server.url + "trust.html?lang=en");
  await ready();
});

after(async () => {
  await page?.close();
  await server?.close();
  if (folder) await removeFolder(folder);
});

test("the nine targets show in both languages, with words for met and missed", { skip }, async () => {
  for (const [lang, met, missed] of [["en", "✓ Met", "✕ Missed"], ["zh", "✓ 達標", "✕ 未達標"]]) {
    await open(`?lang=${lang}`);
    assert.deepEqual(await run("[...document.querySelectorAll('.target')].map((node) => node.dataset.id)"), IDS);
    const badges = await run(
      "Object.fromEntries([...document.querySelectorAll('.target')].map((n) => [n.dataset.id, n.querySelector('.badge').textContent]))");
    assert.deepEqual(badges, Object.fromEntries(IDS.map((id) => [id, id === "5" ? missed : met])));
    const text = await body();
    assert.doesNotMatch(text, /NaN|undefined|null|Infinity|\{[a-z_]+\}/);
    assert.doesNotMatch(text, lang === "en" ? /\bfair/i : /公平/);
    assert.equal(await count("svg.chart"), 3);
    assert.equal(await count("figure details table"), 3);
  }
});

test("every word, figure and chart mark is the one the fixture holds, in both languages", { skip }, async () => {
  const found = {};
  for (const lang of ["en", "zh"]) {
    await open(`?lang=${lang}`);
    found[lang] = await read();
  }
  if (process.env.RECORD) writeFileSync(FIXTURE, JSON.stringify(found, null, 1) + "\n");
  const wanted = JSON.parse(readFileSync(FIXTURE, "utf8"));
  for (const lang of ["en", "zh"]) assert.deepEqual(found[lang], wanted[lang], lang);
});

test("the first screen on a phone says what was met, what was missed and what counts", { skip }, async () => {
  await size(375, 740);
  await open("?lang=en");
  const lines = await all(".headline");
  assert.match(lines[0], /met 8 of the 9 targets/);
  assert.match(lines[1], /target 5, “Average gap for each student group”\. The result was 0\.11; the target was within 0\.10/);
  assert.match((await all(".missed-groups"))[0], /^3 of the 13 student groups were marked too high/);
  for (const name of ["new-counts", "schools"]) {
    const bottom = await run(`document.querySelector('.${name}').getBoundingClientRect().bottom`);
    assert.ok(bottom < 740, `the line "${name}" ends at ${bottom}`);
  }
});

test("the figures are those of the results files", { skip }, async () => {
  await open("?lang=en");
  const wanted = {
    1: /Result 0\.81 \(0\.81 to 0\.82\) · Target: 0\.78 or more/, 2: /Result \+0\.05 \(0\.03 to 0\.08\)/,
    3: /Result 0\.77 \(0\.76 to 0\.78\) · Target: 0\.70 or more/, 4: /Result \+0\.11 \(0\.06 to 0\.16\)/,
    5: /Result 0\.11 \(0\.09 to 0\.14\) · Target: within 0\.10/, "6a": /Result 92% \(91% to 92%\) · Target: 88% or more/,
    "6b": /Result \+7 points \(7 to 8\)/, "7a": /Result -0\.0002 \(-0\.002 to 0\.001\)/,
    "7b": /Result 1\.0 s\s+· Target: 5\.0 s or less/,
  };
  for (const [id, pattern] of Object.entries(wanted)) assert.match(await card(id), pattern, `target ${id}`);
  assert.match(await card("1"), /would be 0\.76, below the target/);
  assert.match(await card("3"), /would be 0\.69, below the target/);
  assert.match(await card("3"), /words.*0\.73/);
});

test("length on new topics stands under new topics, and the six skills are folded", { skip }, async () => {
  await open("?lang=en");
  assert.match((await all("#new"))[0], /shortest fifth/);
  assert.doesNotMatch((await all("#known"))[0], /new topics, the shortest/i);
  assert.equal(await count("#skills details.numbers table"), 1);
  assert.equal(await count("#skills > .table-scroll"), 0);
  assert.doesNotMatch(await body(), /test files were opened/);
});

test("another result in the files is another result on the page", { skip }, async () => {
  const path = join(site, "results", "targets.json");
  const kept = readFileSync(path, "utf8");
  const rows = JSON.parse(kept);
  Object.assign(rows[0], { value: 0.6961, bar: 0.7, met: false });
  writeFileSync(path, JSON.stringify(rows));
  try {
    await open("?lang=en");
    assert.match((await all(".headline"))[0], /met 7 of the 9/);
    assert.match(await card("1"), /Missed.*Result 0\.696 /);
  } finally {
    writeFileSync(path, kept);
  }
});

test("without the results the page says so and shows no figure", { skip }, async () => {
  const path = join(site, "results", "school.json");
  const kept = readFileSync(path, "utf8");
  writeFileSync(path, "not json");
  try {
    await run("window.stale = true");
    await page.cdp("Page.navigate", { url: server.url + "trust.html?lang=en" });
    await page.waitFor("!window.stale && document.querySelector('#report .error')", 10_000);
    assert.equal(await count(".target"), 0);
  } finally {
    writeFileSync(path, kept);
  }
});

test("on a phone and on a computer nothing is wider than the screen, in light and dark", { skip }, async () => {
  for (const [device, width, height] of [["phone", 375, 740], ["computer", 1280, 800]]) {
    for (const theme of ["light", "dark"]) {
      for (const lang of ["en", "zh"]) {
        await page.cdp("Emulation.setEmulatedMedia", { features: [{ name: "prefers-color-scheme", value: theme }] });
        await size(width, height);
        await open(`?lang=${lang}`);
        assert.ok(await run("document.documentElement.scrollWidth <= innerWidth"), `${device} ${lang} scrolls sideways`);
        // No label of a chart may run out of its drawing or into the figure beside it.
        assert.deepEqual(await run(`[...document.querySelectorAll('svg.chart text')].filter((node) => {
          const box = node.getBBox(), whole = node.ownerSVGElement.viewBox.baseVal;
          return box.x < -0.5 || box.x + box.width > whole.width + 0.5;
        }).map((node) => node.textContent)`), [], `${device} ${lang}`);
        assert.deepEqual(await run(`[...document.querySelectorAll('svg.chart text.value')].filter((value) => {
          const name = value.previousElementSibling.getBBox(), box = value.getBBox();
          return name.x + name.width > box.x - 2;
        }).map((node) => node.previousElementSibling.textContent)`), [], `${device} ${lang}`);
        // A word in a table is never broken: a wide table scrolls inside its frame instead.
        assert.deepEqual(await run(
          "[...new Set([...document.querySelectorAll('td')].map((cell) => getComputedStyle(cell).overflowWrap))]"),
        ["normal"], `${device} ${lang}`);
        // No dashed limit and no zero line runs through the name of a group.
        assert.deepEqual(await run(`[...document.querySelectorAll('svg.chart line.limit, svg.chart line.zero')]
          .flatMap((line) => {
            const at = line.getBBox();
            return [...line.ownerSVGElement.querySelectorAll('text.name')].filter((name) => {
              const box = name.getBBox();
              return at.x > box.x && at.x < box.x + box.width && at.y < box.y + box.height - 1 && at.y + at.height > box.y + 1;
            }).map((name) => name.textContent);
          })`), [], `${device} ${lang}`);
        await shot(`trust-${device}-${lang}-${theme}`);
        await shot(`trust-${device}-${lang}-${theme}-first`, false);
      }
    }
  }
  await page.cdp("Emulation.setEmulatedMedia", { features: [] });
});

test("the language switch keeps the page, and nothing goes outside the site", { skip }, async () => {
  await open("?lang=en");
  await run("document.getElementById('toggle').click()");
  assert.equal(await run("document.documentElement.lang"), "zh-Hant");
  assert.equal(await count(".target"), 9);
  assert.ok(page.requests().every((url) => url.startsWith(server.url) || url.startsWith("data:") || url === "about:blank"),
    page.requests().join("\n"));
  // The broken results file of an earlier test is the only fault that the console may show.
  assert.deepEqual(page.errors(), []);
});
