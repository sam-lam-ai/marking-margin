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
import { makeFolder, removeFolder } from "./with-page.mjs";

const ROOT = fileURLToPath(new URL("../../", import.meta.url));
const PYTHON = join(ROOT, ".venv", "Scripts", "python.exe");
const SHOTS = join(ROOT, "var", "shots");
const skip = !findChrome() ? "Chrome not found" : !existsSync(PYTHON) ? "no Python environment" : false;

let server, page, folder;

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

// The marks go into the box and, as a visitor would type them, the two ends of the scale; `scale` null leaves them alone.
const paste = (marks, scale = ["1", "6"]) => page.evaluate(`(() => {
  const box = document.getElementById("marks");
  box.value = ${JSON.stringify(marks)};
  box.dispatchEvent(new Event("input"));
  (${JSON.stringify(scale)} ?? []).forEach((mark, i) => {
    document.getElementById(["lowest", "highest"][i]).value = mark;
  });
  document.getElementById("input-form").requestSubmit();
})()`);

const value = (id) => page.evaluate(`document.getElementById(${JSON.stringify(id)}).value`);
const ends = () => Promise.all([value("lowest"), value("highest")]);
const focused = () => page.evaluate("document.activeElement.id");
const submit = () => page.evaluate("document.getElementById('input-form').requestSubmit()");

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
  folder = makeFolder({}); // a new one each time, so that nothing left by an earlier build is served
  const site = join(folder, "site");
  execFileSync(PYTHON, ["-c", "import sys; from pathlib import Path; import build_site; build_site.build(Path(sys.argv[1]))",
    site], { cwd: ROOT, stdio: ["ignore", "ignore", "inherit"] });
  server = await serve(site);
  page = await openPage(server.url + "check.html");
  await page.waitFor("!document.getElementById('old')", 10_000);
});

after(async () => {
  await page?.close();
  await server?.close();
  if (folder) await removeFolder(folder);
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
    "Essays used: 100."]) assert.ok(verdictBox.includes(wanted), wanted);
  assert.equal(await text("#verdict .sign"), "✓");
  assert.ok(verdictBox.includes("Agreement with the teacher is high enough."));
  assert.ok(verdictBox.includes("clearly higher or lower than the teacher does: B."), verdictBox);
  assert.match(await text("#read-count"), /first line was taken as column names/);
  const cells = (selector) => page.evaluate(
    `[...document.querySelector(${JSON.stringify(selector)}).cells].map((cell) => cell.textContent)`);
  assert.deepEqual(await cells("#preview tbody tr"), ["2", "1", "5", "4", "A"]);
  assert.deepEqual(await cells("#details tbody tr"), ["1", "5", "4", "1"]);
  const details = await text("#details");
  // Shown to two places, away from the limits: agreement down (0.8431), differences out (-0.118).
  for (const figure of ["0.84", "-0.12 standard deviations", "average is lower by 0.14"]) {
    assert.ok(details.includes(figure), figure);
  }
  assert.match(details, /Marked lower than by the teacher/);
  assert.match(details, /No clear gap/);
  assert.equal(await count("#details tbody tr"), 12); // ten furthest and two classes
  assert.equal(await page.evaluate("Math.abs(Math.round(document.getElementById('verdict').getBoundingClientRect().top))"), 0);
  await click("#rules summary");
  const rules = await text("#rules");
  assert.match(rules, /700 invented schools/);
  assert.match(rules, /in 97\.4% of schools/);
  assert.match(rules, /at most 1\.5% of schools, with 30, 50, 100 or 200 essays/);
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

test("there is no verdict until the visitor has typed both ends of the scale", { skip }, async () => {
  await fresh();
  await paste(twoTeachers, null); // the scale comes before any other question
  assert.match(await text("#verdict"), /Which marks are possible\?[\s\S]*Type the lowest and the highest mark/);
  assert.equal(await text("#details"), "");
  assert.equal(await count("#confirm"), 0);
  assert.equal(await focused(), "lowest");
  assert.deepEqual(await ends(), ["", ""]);
  assert.equal(await page.evaluate("document.getElementById('lowest').placeholder"), "");
  await choose("lowest", "1");
  await submit();
  assert.match(await text("#verdict"), /Which marks are possible/);
  assert.equal(await focused(), "highest");
  await choose("highest", "1");
  assert.match(await text("#verdict"), /The highest mark must be above the lowest\./);
  assert.equal(await text("#details"), "");
  await click("#toggle");
  assert.match(await text("#verdict"), /請填寫分數範圍[\s\S]*最高分必須高於最低分。/);
  await choose("highest", "");
  assert.match(await text("#verdict"), /請填寫一篇作文可得的最低分和最高分。否則，總分一類的行可能被當成作文，令判斷出錯。/);
  await choose("highest", "6");
  assert.match(await text("#verdict"), /請先核對欄位/);
});

test("the scale is above the buttons, and lines outside it are left out", { skip }, async () => {
  await fresh();
  assert.equal(await page.evaluate("document.querySelector('#input-form #scale').nextElementSibling.className"), "buttons");
  assert.match(await text("#scale"), /Which marks are possible\?[\s\S]*For example 1 and 6/);
  await example();
  assert.deepEqual(await ends(), ["1", "6"]);
  await choose("highest", "100");
  assert.match(await text("#details"), /Within 4\.95 of each other/);
  await choose("highest", "5");
  assert.match(await text("#unread"), /Outside the scale you typed/);
  // A sum without a label can't pass for an essay.
  await paste(lines(40, (i) => `${1 + (i % 6)}\t${1 + (i % 6)}`) + "\n136\t136");
  assert.match(await text("#verdict"), /Essays used: 40\./);
  assert.match(await text("#unread"), /136 \| 136\s+Outside the scale you typed/);
});

test("the example's scale is not left for the visitor's own marks; a typed one stays", { skip }, async () => {
  const marks = "teacher\tai\n" + lines(40, (i) => `${1 + (i % 6)}\t${1 + (i % 6)}`);
  await fresh();
  await example();
  await paste(marks, null);
  assert.deepEqual(await ends(), ["", ""]);
  assert.match(await text("#verdict"), /Which marks are possible/);
  await paste(marks, ["0", "9"]);
  await paste(marks + "\n3\t3", null);
  assert.deepEqual(await ends(), ["0", "9"]);
  await fresh();
  await example();
  await choose("highest", "7"); // now the visitor's own figure
  await paste(marks, null);
  assert.deepEqual(await ends(), ["", "7"]);
});

test("checking the same marks again keeps what the visitor has set", { skip }, async () => {
  await fresh();
  await example();
  await choose("highest", "7");
  await choose("column-group", "");
  await submit();
  assert.equal(await value("column-group"), "");
  assert.equal(await value("highest"), "7");
  assert.match(await text("#verdict"), /invented marks/);
  assert.doesNotMatch(await text("#details"), /By group/);
});

test("no heading for groups when no group can be judged or named", { skip }, async () => {
  await fresh();
  await paste("teacher\tai\tclass\n" + lines(40, (i) => `4\t${1 + (i % 6)}\tA`));
  assert.match(await text("#details"), /The figures/);
  assert.doesNotMatch(await text("#details"), /By group/);
});

test("the verdict box names at most five flagged groups", { skip }, async () => {
  await fresh();
  await paste("teacher\tai\tclass\n"
    + lines(280, (i) => `${1 + (i % 4)}\t${2 + (i % 4)}\tC${Math.floor(i / 40)}`));
  assert.ok((await text("#verdict")).includes("C0, C1, C2, C3, C4 and 2 more"), await text("#verdict"));
});

// Two teachers who agree, then a weak AI: the guess reads the second teacher as the AI.
const twoTeachers = lines(100, (i) => `${i + 1}\t${1 + (i % 6)}\t${1 + (i % 6)}\t${1 + ((i * 5 + 2) % 6)}`);

test("a second marker is asked about, and the corrected column survives the main button", { skip }, async () => {
  await fresh();
  await paste(twoTeachers);
  assert.match(await text("#verdict"), /Check the columns first/);
  await choose("column-ai", "3");
  await click("#confirm");
  assert.equal(await text("#verdict .sign"), "✕");
  await page.evaluate("document.getElementById('input-form').requestSubmit()");
  assert.equal(await text("#verdict .sign"), "✕");
});

test("the button stands below the table that it asks about", { skip }, async () => {
  const below = (table) => page.evaluate(`document.getElementById("confirm").getBoundingClientRect().top
    >= document.getElementById(${JSON.stringify(table)}).getBoundingClientRect().bottom`);
  await fresh();
  await paste(twoTeachers);
  assert.equal(await below("preview"), true);
  await paste("teacher\tai\n4\t4\n4\terror");
  assert.equal(await below("unread"), true);
  // The question about unread lines stands with those lines, above the columns.
  assert.equal(await page.evaluate("document.getElementById('confirm').parentElement.id"), "ask-lines");
  assert.equal(await page.evaluate(`document.getElementById("confirm").getBoundingClientRect().bottom
    <= document.getElementById("column-teacher").getBoundingClientRect().top`), true);
});

const withHeader = (n, line) => `id\tteacher\tai\n${lines(n, line)}`;

test("essays pasted twice are asked about", { skip }, async () => {
  await fresh();
  const essays = lines(20, (i) => `${i + 1}\t${1 + (i % 6)}\t${1 + (i % 6)}`);
  await paste(`id\tteacher\tai\n${essays}\n${essays}`);
  assert.match(await text("#verdict"), /appear twice/);
  assert.equal(await text("#details"), "");
  await choose("column-id", "");
  assert.match(await text("#verdict"), /appear twice/);
  assert.equal(await text("#details"), "");
  await click("#confirm");
  assert.match(await text("#verdict"), /Essays used: 40\./);
});

test("many unread lines hold the verdict until the visitor goes on without them", { skip }, async () => {
  await fresh();
  await paste(withHeader(100, (i) => `${i + 1}\t${1 + (i % 6)}\t${i < 60 ? "error" : 1 + (i % 6)}`));
  assert.match(await text("#verdict"), /60 of 100 lines couldn't be read/);
  assert.equal(await text("#details"), "");
  assert.equal(await text("#confirm"), "Go on without them");
  await click("#confirm");
  assert.match(await text("#verdict"), /Lines that could not be read: 60\./);
  // What was agreed to holds for those lines only: another scale or column asks again.
  await choose("highest", "7");
  assert.match(await text("#verdict"), /couldn't be read\. If the AI gave no mark/);
  await click("#confirm");
  await choose("column-ai", "1");
  await choose("column-ai", "2");
  assert.match(await text("#verdict"), /couldn't be read\. If the AI gave no mark/);
});

test("a total line is named and not counted", { skip }, async () => {
  await fresh();
  await paste(withHeader(40, (i) => `${i + 1}\t${1 + (i % 6)}\t${1 + (i % 6)}`) + "\nTotal\t136\t136\n\t1,200\t3");
  assert.match(await text("#verdict"), /Essays used: 40\./);
  const unread = await text("#unread");
  assert.match(unread, /Looks like a total or average, not an essay/);
  assert.match(unread, /“1,200” can mean 1200 or 1\.2\. Write it without the comma\./);
});

test("a column without a heading is offered by its number", { skip }, async () => {
  await fresh();
  await paste("id\tteacher\tai\t\n1\t4\t4\tfar off");
  assert.match(await text("#column-group"), /Column 4/);
});

test("what is pasted is shown as text, never as HTML", { skip }, async () => {
  await fresh();
  await paste("teacher\tai\tclass\n" + lines(30, () => "4\t5\t<b>x</b>") + "\n" + lines(30, (i) => `${1 + (i % 6)}\t3\t<i>y</i>`));
  assert.match(await text("#details"), /<b>x<\/b>/);
  assert.equal(await count("main td b, main td i, #verdict b, #verdict i"), 0);
});

test("the Chinese sentences run on without spaces", { skip }, async () => {
  await fresh();
  await click("#toggle");
  await example();
  assert.doesNotMatch(await text("#read-count"), /。 /);
});

test("the address names the language, and the links carry it", { skip }, async () => {
  await fresh();
  const links = () => page.evaluate("[...document.querySelectorAll('a[href*=\".html\"]')].map((a) => a.getAttribute('href'))");
  await click("#toggle");
  assert.equal(await page.evaluate("location.search"), "?lang=zh");
  assert.deepEqual((await links()).sort(),
    ["check.html?lang=zh", "index.html?lang=zh", "trust.html?lang=zh", "trust.html?lang=zh"]);
  for (const [query, wanted] of [["?lang=zh", "zh-Hant"], ["?lang=en", "en"], ["?lang=fr", "en"]]) {
    await page.evaluate("window.stale = true");
    await page.cdp("Page.navigate", { url: server.url + "check.html" + query });
    await page.waitFor("document.readyState === 'complete' && !document.getElementById('old') && !window.stale", 10_000);
    assert.equal(await lang(), wanted, query);
  }
  // A value that names no language leaves the browser's language to decide, Chinese too.
  const agent = await page.evaluate("navigator.userAgent");
  await page.cdp("Emulation.setUserAgentOverride", { userAgent: agent, acceptLanguage: "zh-HK" });
  await page.evaluate("window.stale = true");
  await page.cdp("Page.navigate", { url: server.url + "check.html?lang=fr" });
  await page.waitFor("document.readyState === 'complete' && !document.getElementById('old') && !window.stale", 10_000);
  assert.equal(await lang(), "zh-Hant");
  await page.cdp("Emulation.setUserAgentOverride", { userAgent: agent, acceptLanguage: "en-GB" });
  assert.equal(await page.evaluate("localStorage.length + sessionStorage.length + document.cookie.length"), 0);
});

test("another column can be chosen as the group", { skip }, async () => {
  await fresh();
  await paste("id\tteacher\tai\tclass\tschool set\n"
    + lines(40, (i) => `${i + 1}\t${1 + (i % 6)}\t${1 + (i % 6)}\tA\tMonday`));
  await choose("column-group", "4");
  assert.match(await text("#details"), /By group[\s\S]*Monday/);
});

test("essays with 0 from both are pointed out with the verdict, and still counted", { skip }, async () => {
  const marks = (n) => "teacher\tai\n" + lines(n, (i) => `${1 + (i % 6)}\t${1 + (i % 6)}`) + "\n0\t0\n0\t0\n0\t3\n3\t0";
  const notice = "Essays with 0 from both the teacher and the AI: 2. If they are blank scripts, leave them out and check "
    + "again: they make any marker look better.";
  await fresh();
  const scale = ["0", "6"];
  await paste(marks(40), scale);
  assert.ok((await text("#verdict")).includes(notice), await text("#verdict"));
  assert.match(await text("#verdict"), /Essays used: 44\./);
  await click("#toggle");
  assert.ok((await text("#verdict")).includes(
    "老師和 AI 都給 0 分的作文：2 篇。如果是空白卷，請刪去後再檢查，因為它們會令任何 AI 看來更準確。"));
  await fresh();
  await paste(marks(10), scale); // too few to judge
  assert.doesNotMatch(await text("#verdict"), /0 from both/);
  await paste(marks(40).replaceAll("\n0\t0", ""), scale);
  assert.doesNotMatch(await text("#verdict"), /0 from both/);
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
        await shot(`${name}-empty-whole`, true);
        await paste("teacher\tai\n5\t4\n3\t3", null);
        await shot(`${name}-noscale`, false);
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
        const essays = lines(40, (i) => `${i + 1}\t${1 + (i % 6)}\t${1 + (i % 6)}`);
        for (const [kind, marks] of [["total", `id\tteacher\tai\n${essays}\nTotal\t136\t136`],
          ["columns", twoTeachers], ["many", `id\tteacher\tai\n${essays}\n${lines(8, (i) => `${i + 41}\t4\terror`)}`]]) {
          await paste(marks);
          await shot(`${name}-${kind}`, false);
          await shot(`${name}-${kind}-whole`, true);
          const wide = await page.evaluate("document.documentElement.scrollWidth - document.documentElement.clientWidth");
          assert.ok(wide <= 0, `${name} ${kind}: ${wide}`);
        }
      }
    }
  }
});

test("no errors, and nothing from anywhere else", { skip }, async () => {
  assert.deepEqual(page.errors(), []);
  assert.deepEqual(page.requests().filter((url) => !url.startsWith(server.url) && !url.startsWith("data:")), []);
});
