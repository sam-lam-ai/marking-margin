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
  await page.waitFor("document.querySelector('#run:enabled') !== null", 10_000);
  if (await lang() !== "en") await click("#toggle");
}

// The marks go into the box and, as a visitor would type them, the three numbers about them: how many essays there are
// and the two ends of the scale. With `essays` null the three fields are left alone.
const paste = (marks, essays, scale = ["1", "6"]) => page.evaluate(`(() => {
  const box = document.getElementById("marks");
  box.value = ${JSON.stringify(marks)};
  box.dispatchEvent(new Event("input"));
  (${JSON.stringify(essays === null ? [] : [...scale, String(essays)])}).forEach((number, i) => {
    document.getElementById(["lowest", "highest", "essays"][i]).value = number;
  });
  document.getElementById("input-form").requestSubmit();
})()`);

const value = (id) => page.evaluate(`document.getElementById(${JSON.stringify(id)}).value`);
const numbers = () => Promise.all([value("lowest"), value("highest"), value("essays")]);
const focused = () => page.evaluate("document.activeElement.id");
const submit = () => page.evaluate("document.getElementById('input-form').requestSubmit()");

const choose = (id, value) => page.evaluate(`(() => {
  const field = document.getElementById(${JSON.stringify(id)});
  field.value = ${JSON.stringify(value)};
  field.dispatchEvent(new Event("input"));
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

test("the check button waits for the script, so an early press can't leave a dead page", { skip }, async () => {
  const button = "document.querySelector('#input-form button[type=submit]')";
  await page.cdp("Emulation.setScriptExecutionDisabled", { value: true });
  try {
    await page.evaluate("window.stale = true");
    await page.cdp("Page.navigate", { url: server.url + "check.html" });
    await page.waitFor("document.readyState === 'complete' && !window.stale", 10_000);
    assert.equal(await page.evaluate(`${button}.disabled`), true);
  } finally {
    await page.cdp("Emulation.setScriptExecutionDisabled", { value: false });
  }
  await fresh();
  await page.waitFor(`!${button}.disabled`, 10_000);
});

test("the example button waits for the script too, and neither button's state outlasts a reload", { skip }, async () => {
  await page.cdp("Emulation.setScriptExecutionDisabled", { value: true });
  try {
    await page.evaluate("window.stale = true");
    await page.cdp("Page.navigate", { url: server.url + "check.html" });
    await page.waitFor("document.readyState === 'complete' && !window.stale", 10_000);
    assert.equal(await page.evaluate("document.getElementById('example').disabled"), true);
    assert.equal(await page.evaluate("document.getElementById('run').getAttribute('autocomplete')"), "off");
  } finally {
    await page.cdp("Emulation.setScriptExecutionDisabled", { value: false });
  }
  await fresh();
  await page.waitFor("!document.getElementById('example').disabled", 10_000);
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
  assert.match(await text("#preview"), /The first and last lines, as read/);
  assert.equal(await count("#preview tbody tr"), 11);
  assert.deepEqual(await cells("#preview tbody tr:nth-child(6)"), ["…", "", "", "", ""]);
  assert.equal((await cells("#preview tbody tr:last-child"))[0], "101");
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
  await paste("teacher\tai\n" + lines(40, (i) => `${1 + (i % 6)}\t${1 + (i % 6)}`) + "\n4\tabsent\n\n3\t", 42);
  assert.match(await text("#verdict"), /Lines that could not be read: 2\./);
  assert.match(await text("#read-count"), /Lines read: 40\. Lines not read: 2\./);
  const unread = await text("#unread");
  assert.match(unread, /42\s+4 \| absent\s+The AI's mark is not a number/);
  assert.match(unread, /44\s+3 \|\s+No AI mark/);
});

test("same marks: agreement can't be worked out, and nothing is NaN", { skip }, async () => {
  await fresh();
  for (const marks of [lines(40, (i) => `4\t${1 + (i % 6)}`), lines(40, () => "4\t4")]) {
    await paste(marks, 40);
    assert.match(await text("#verdict"), /Not clear yet[\s\S]*All the teachers' marks are the same/);
    assert.match(await text("#details"), /Can't be worked out/);
    assert.doesNotMatch(await text("body"), /NaN|Infinity|undefined|null/);
  }
});

test("a guess at the columns gives no verdict until it is confirmed", { skip }, async () => {
  await fresh();
  await paste(lines(40, (i) => `7,5,${1 + (i % 6)},5`), 40); // decimal commas between commas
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

test("there is no verdict until the visitor has typed all three numbers", { skip }, async () => {
  await fresh();
  await paste(twoTeachers, null); // the numbers come before any other question
  assert.match(await text("#verdict"), /Three numbers are needed[\s\S]*Type the lowest and the highest mark that an essay can get, and the number of marked essays\./);
  assert.equal(await text("#details"), "");
  assert.equal(await count("#confirm"), 0);
  assert.equal(await focused(), "lowest");
  assert.deepEqual(await numbers(), ["", "", ""]);
  assert.equal(await page.evaluate("document.getElementById('lowest').placeholder"), "");
  await choose("highest", "6"); // an empty lowest mark is not 0
  await choose("essays", "100");
  await submit();
  assert.match(await text("#verdict"), /Three numbers are needed/);
  assert.equal(await focused(), "lowest");
  await choose("lowest", "1");
  await choose("essays", "");
  await submit();
  assert.match(await text("#verdict"), /Three numbers are needed/);
  assert.equal(await focused(), "essays");
  const wrong = /The highest mark must be above the lowest, and the number of marked essays must be a whole number\./;
  for (const [highest, essays, field] of [["1", "100", "highest"], ["6", "99.5", "essays"], ["6", "0", "essays"]]) {
    await choose("highest", highest);
    await choose("essays", essays);
    await submit();
    assert.match(await text("#verdict"), wrong, `${highest} ${essays}`);
    assert.equal(await focused(), field, `${highest} ${essays}`);
    assert.equal(await text("#details"), "");
  }
  await click("#toggle");
  assert.match(await text("#verdict"), /請先填寫三個數字[\s\S]*最高分必須高於最低分，已評分的作文篇數必須是整數。/);
  await choose("essays", "");
  assert.match(await text("#verdict"), /請填寫一篇作文可得的最低分和最高分，以及已評分的作文篇數。否則，總分或平均分一類的行可能被當成作文，令判斷出錯。/);
  await choose("essays", "100");
  assert.match(await text("#verdict"), /請先核對欄位/);
});

test("the three numbers are above the buttons, and lines outside the scale are left out", { skip }, async () => {
  await fresh();
  assert.equal(await page.evaluate("document.querySelector('#input-form #scale').nextElementSibling.className"), "buttons");
  assert.match(await text("#scale"), /About these marks[\s\S]*For example 1, 6 and 100[\s\S]*Number of marked essays/);
  await example();
  assert.deepEqual(await numbers(), ["1", "6", "100"]);
  await choose("highest", "100");
  assert.match(await text("#details"), /Within 4\.95 of each other/);
  await choose("highest", "5");
  assert.match(await text("#unread"), /Outside the scale you typed/);
  assert.match(await text("#verdict"), /Check the number of marked essays[\s\S]*the number of lines taken for essays is only \d+\./);
  // A sum without a label can't pass for an essay.
  await paste(lines(40, (i) => `${1 + (i % 6)}\t${1 + (i % 6)}`) + "\n136\t136", 40);
  assert.match(await text("#verdict"), /Essays used: 40\./);
  assert.match(await text("#unread"), /136 \| 136\s+Outside the scale you typed/);
});

test("the example's numbers are not left for the visitor's own marks; typed ones stay", { skip }, async () => {
  const marks = "teacher\tai\n" + lines(40, (i) => `${1 + (i % 6)}\t${1 + (i % 6)}`);
  await fresh();
  await example();
  await paste(marks, null);
  assert.deepEqual(await numbers(), ["", "", ""]);
  assert.match(await text("#verdict"), /Three numbers are needed/);
  await paste(marks, 40, ["0", "9"]);
  await paste(marks + "\n3\t3", null);
  assert.deepEqual(await numbers(), ["0", "9", "40"]);
  await fresh();
  await example();
  await choose("highest", "7"); // now the visitor's own figure
  await paste(marks, null);
  assert.deepEqual(await numbers(), ["", "7", ""]);
});

test("the old verdict goes as soon as one of the three numbers is being changed", { skip }, async () => {
  for (const [id, digit] of [["lowest", "0"], ["highest", "7"], ["essays", "1"]]) {
    await fresh();
    await example();
    await page.evaluate(`(() => { const field = document.getElementById("${id}"); field.focus(); field.select(); })()`);
    await press(digit, { text: digit }); // no Enter and no Tab, so no change event yet
    assert.equal(await text("#verdict"), "", id);
    assert.equal(await text("#details"), "", id);
  }
});

test("more or fewer lines than the number of essays hold the verdict, without a button", { skip }, async () => {
  const marks = "teacher\tai\n" + lines(40, (i) => `${1 + (i % 6)}\t${1 + (i % 6)}`);
  await fresh();
  await paste(marks + "\n3.5\t3.5", 40); // an average without a label
  assert.match(await text("#verdict"), /Check the number of marked essays[\s\S]*You typed 40, but the number of lines taken for essays is 41\. Absent pupils, averages, totals or notes may be among them\./);
  assert.equal(await text("#details"), "");
  assert.equal(await count("#confirm"), 0);
  assert.match(await text("#preview"), /42\s+3\.5\s+3\.5/); // the last line is there to be seen
  await paste(marks, 45);
  assert.match(await text("#verdict"), /You typed 45, but the number of lines taken for essays is only 40\. Some may be missing, or were left out\./);
  await click("#toggle");
  assert.match(await text("#verdict"), /請核對已評分的作文篇數[\s\S]*你填寫了 45 篇，但只有 40 行被當成作文。/);
  await paste(marks, 39);
  assert.match(await text("#verdict"), /你填寫了 39 篇，但有 40 行被當成作文，當中可能混入了缺席學生、平均分、總分或備註。/);
});

// Real keys, for the school test below. Text goes in as a paste or an input method would put it there.
const press = async (key, more = {}) => {
  await page.cdp("Input.dispatchKeyEvent", { type: "keyDown", key, ...more });
  await page.cdp("Input.dispatchKeyEvent", { type: "keyUp", key, ...more });
};
const focusBox = () => page.evaluate(
  "(() => { const box = document.getElementById('marks'); box.focus(); box.setSelectionRange(box.value.length, box.value.length); })()");

// Thirty essays of a weak marker, marks from 0 to 100, then the foot of the sheet without its labels: average, standard
// deviation, highest, lowest, passes and pass rate. Counted as essays, those six lines would pass the marker.
const SCHOOL_MARKS = "47/55 49/54 57/49 60/55 77/74 50/58 62/54 68/58 76/68 53/33 57/54 55/64 58/63 64/68 72/78 52/63 61/59 "
  + "70/62 55/54 49/60 67/71 69/69 51/63 61/45 37/51 75/63 60/76 70/63 67/71 60/59";
const SCHOOL_FOOT = "60.3/60.5 9.5/9.4 77/78 37/33 26/27 87%/90%";
const SCHOOL = SCHOOL_MARKS.split(" ").map((pair) => pair.replace("/", "\t")).join("\n");
const FOOT = SCHOOL_FOOT.split(" ").map((pair) => pair.replace("/", "\t")).join("\n");

test("a school pastes two bare columns with their foot: the number of essays finds it", { skip }, async () => {
  const type = async (id, digits) => {
    await page.evaluate(`document.getElementById("${id}").focus()`);
    for (const digit of digits) await press(digit, { text: digit });
  };
  const send = async (marks) => {
    await fresh();
    await focusBox();
    await page.cdp("Input.insertText", { text: marks });
    await type("lowest", "0");
    await type("highest", "100");
    await type("essays", "30");
    await press("Enter", { code: "Enter", windowsVirtualKeyCode: 13, text: "\r" });
  };
  await send(SCHOOL);
  const alone = [await text("#verdict h2"), await text("#details")];
  assert.match(alone[0], /Don't rely on it yet/);
  await send(`${SCHOOL}\n${FOOT}`);
  assert.match(await text("#verdict"), /You typed 30, but the number of lines taken for essays is 36\./);
  assert.equal(await text("#details"), "");
  await focusBox();
  for (let i = 0; i <= FOOT.length; i++) await press("Backspace", { code: "Backspace", windowsVirtualKeyCode: 8 });
  assert.equal(await page.evaluate("document.getElementById('marks').value"), SCHOOL);
  assert.equal(await text("#verdict"), "");
  await page.evaluate("document.getElementById('input-form').querySelector('[type=submit]').focus()");
  await press("Enter", { code: "Enter", windowsVirtualKeyCode: 13, text: "\r" });
  assert.deepEqual([await text("#verdict h2"), await text("#details")], alone);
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
  await paste("teacher\tai\tclass\n" + lines(40, (i) => `4\t${1 + (i % 6)}\tA`), 40);
  assert.match(await text("#details"), /The figures/);
  assert.doesNotMatch(await text("#details"), /By group/);
});

test("the verdict box names at most five flagged groups", { skip }, async () => {
  await fresh();
  await paste("teacher\tai\tclass\n"
    + lines(280, (i) => `${1 + (i % 4)}\t${2 + (i % 4)}\tC${Math.floor(i / 40)}`), 280);
  assert.ok((await text("#verdict")).includes("C0, C1, C2, C3, C4 and 2 more"), await text("#verdict"));
});

// Two teachers who agree, then a weak AI: the guess reads the second teacher as the AI.
const twoTeachers = lines(100, (i) => `${i + 1}\t${1 + (i % 6)}\t${1 + (i % 6)}\t${1 + ((i * 5 + 2) % 6)}`);

test("a second marker is asked about, and the corrected column survives the main button", { skip }, async () => {
  await fresh();
  await paste(twoTeachers, 100);
  assert.match(await text("#verdict"), /Check the columns first/);
  await choose("column-ai", "3");
  await click("#confirm");
  assert.equal(await text("#verdict .sign"), "✕");
  await page.evaluate("document.getElementById('input-form').requestSubmit()");
  assert.equal(await text("#verdict .sign"), "✕");
});

// Fix round 4: the check total sends the visitor to the marks. The columns that they corrected must outlast the edit.

/** Take the last lines out of the box with real keys, then check the marks again. */
async function cutLast(n) {
  await page.evaluate(`(() => {
    const box = document.getElementById("marks");
    box.focus();
    box.setSelectionRange(box.value.trimEnd().split("\\n").slice(0, -${n}).join("\\n").length, box.value.length);
  })()`);
  await press("Backspace", { code: "Backspace", windowsVirtualKeyCode: 8 });
  await submit();
}

const HEADINGS = "No.\tMr Chan\tMs Lee\tGemini\n";

/** Put the marks in, choose the fourth column as the AI's and confirm: the guess is the third, a second teacher. */
async function chooseGemini(marks) {
  await paste(marks, 100);
  await choose("column-ai", "3");
  await click("#confirm");
}

test("taking lines out keeps the corrected columns, and the figures are the right column's", { skip }, async () => {
  const shown = () => Promise.all([text("#verdict h2"), text("#details")]);
  for (const headings of [HEADINGS, ""]) {
    await fresh();
    await chooseGemini(headings + twoTeachers);
    const gemini = await shown();
    assert.match(gemini[0], /Don't rely on it yet/);
    await fresh();
    await chooseGemini(`${headings}${twoTeachers}\n101\t\t\t\n102\t\t\t`); // two absent pupils
    assert.match(await text("#verdict"), /the number of lines taken for essays is 102\./);
    await cutLast(2);
    assert.equal(await value("column-ai"), "3");
    assert.deepEqual(await shown(), gemini);
  }
});

test("a group chosen by hand is still judged after a line is taken out", { skip }, async () => {
  const house = (i) => (i < 40 ? `${2 + (i % 4)}\tRed` : `${1 + (i % 4)}\tBlue`); // the AI marks Red one point higher
  await fresh();
  const essays = lines(80, (i) => `${i + 1}\t${1 + (i % 4)}\t${house(i)}`);
  await paste(`No.\tTeacher\tAI\tHouse\n${essays}\n81\t\t\tBlue`, 80);
  assert.equal(await value("column-group"), "");
  await choose("column-group", "3");
  await cutLast(1);
  assert.equal(await value("column-group"), "3");
  assert.match(await text("#verdict"), /clearly higher or lower than the teacher does: Red\./);
});

test("another first line means another table: the columns are a guess again", { skip }, async () => {
  const swapped = "No.\tMs Lee\tGemini\tMr Chan\n";
  // An empty row above the headings is not the first line: it is the same in every table. Tabs, commas or semicolons.
  const tables = [[HEADINGS, swapped], [HEADINGS, ""], [`\t\t\t\n${HEADINGS}`, `\t\t\t\n${swapped}`]]
    .map((table) => [...table, "\t"]);
  for (const sign of [",", ";"]) {
    const empty = `${sign}${sign}${sign}\n`;
    tables.push([empty + HEADINGS, empty + swapped, sign]);
  }
  for (const [first, second, sign] of tables) {
    const marks = (headings) => (headings + twoTeachers).replaceAll("\t", sign);
    await fresh();
    await chooseGemini(marks(first));
    assert.equal(await text("#verdict .sign"), "✕");
    await paste(marks(second), null);
    assert.match(await text("#verdict"), /Check the columns first/, JSON.stringify(second));
    assert.equal(await value("column-ai"), "2", JSON.stringify(second));
  }
  // The example starts afresh too, even after an edit of its own marks.
  await example();
  await choose("column-group", "");
  await cutLast(1);
  await choose("column-group", "");
  await example();
  assert.equal(await value("column-group"), "3");
});

test("a column chosen for the example doesn't carry over to the visitor's own marks", { skip }, async () => {
  await fresh();
  await example();
  await choose("column-group", "");
  // The same headings as the example's.
  await paste("id\tteacher\tai\tclass\n" + lines(40, (i) => `${i + 1}\t${1 + (i % 6)}\t${1 + (i % 6)}\tA`), 40);
  assert.equal(await value("column-group"), "3");
});

test("the button stands below the table that it asks about", { skip }, async () => {
  const below = (table) => page.evaluate(`document.getElementById("confirm").getBoundingClientRect().top
    >= document.getElementById(${JSON.stringify(table)}).getBoundingClientRect().bottom`);
  await fresh();
  await paste(twoTeachers, 100);
  assert.equal(await below("preview"), true);
  await paste("teacher\tai\n4\t4\n4\terror", 2);
  assert.equal(await below("unread"), true);
  // The question about unread lines stands with those lines, above the columns.
  assert.equal(await page.evaluate("document.getElementById('confirm').parentElement.id"), "ask-lines");
  assert.equal(await page.evaluate(`document.getElementById("confirm").getBoundingClientRect().bottom
    <= document.getElementById("column-teacher").getBoundingClientRect().top`), true);
});

const withHeader = (n, line) => `id\tteacher\tai\n${lines(n, line)}`;

test("marks pasted twice are more lines than essays", { skip }, async () => {
  await fresh();
  const essays = lines(20, (i) => `${i + 1}\t${1 + (i % 6)}\t${1 + (i % 6)}`);
  await paste(`id\tteacher\tai\n${essays}\n${essays}`, 20);
  assert.match(await text("#verdict"), /You typed 20, but the number of lines taken for essays is 40\./);
  assert.equal(await text("#details"), "");
});

test("many unread lines hold the verdict until the visitor goes on without them", { skip }, async () => {
  const marks = (errors) => withHeader(100, (i) => `${i + 1}\t${1 + (i % 6)}\t${i < errors ? "error" : 1 + (i % 6)}`);
  await fresh();
  await paste(marks(60), 100);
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
  await click("#confirm");
  await paste(marks(59), null); // one of them corrected
  assert.match(await text("#verdict"), /59 of 100 lines couldn't be read/);
});

test("a total line is named and not counted", { skip }, async () => {
  await fresh();
  await paste(withHeader(40, (i) => `${i + 1}\t${1 + (i % 6)}\t${1 + (i % 6)}`) + "\nTotal\t136\t136\n\t1,200\t3", 41);
  assert.match(await text("#verdict"), /Essays used: 40\./);
  const unread = await text("#unread");
  assert.match(unread, /Looks like a total or average, not an essay/);
  assert.match(unread, /“1,200” can mean 1200 or 1\.2\. Write it without the comma\./);
});

test("a column without a heading is offered by its number", { skip }, async () => {
  await fresh();
  await paste("id\tteacher\tai\t\n1\t4\t4\tfar off", 1);
  assert.match(await text("#column-group"), /Column 4/);
});

test("what is pasted is shown as text, never as HTML", { skip }, async () => {
  await fresh();
  await paste("teacher\tai\tclass\n" + lines(30, () => "4\t5\t<b>x</b>") + "\n" + lines(30, (i) => `${1 + (i % 6)}\t3\t<i>y</i>`), 60);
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
    + lines(40, (i) => `${i + 1}\t${1 + (i % 6)}\t${1 + (i % 6)}\tA\tMonday`), 40);
  await choose("column-group", "4");
  assert.match(await text("#details"), /By group[\s\S]*Monday/);
});

test("essays with 0 from both are pointed out with the verdict, and still counted", { skip }, async () => {
  const marks = (n) => "teacher\tai\n" + lines(n, (i) => `${1 + (i % 6)}\t${1 + (i % 6)}`) + "\n0\t0\n0\t0\n0\t3\n3\t0";
  const notice = "Essays with 0 from both the teacher and the AI: 2. If they are blank scripts, leave them out and check "
    + "again: they make any marker look better.";
  await fresh();
  const scale = ["0", "6"];
  await paste(marks(40), 44, scale);
  assert.ok((await text("#verdict")).includes(notice), await text("#verdict"));
  assert.match(await text("#verdict"), /Essays used: 44\./);
  await click("#toggle");
  assert.ok((await text("#verdict")).includes(
    "老師和 AI 都給 0 分的作文：2 篇。如果是空白卷，請刪去後再檢查，因為它們會令任何 AI 看來更準確。"));
  await fresh();
  await paste(marks(10), 14, scale); // too few to judge
  assert.doesNotMatch(await text("#verdict"), /0 from both/);
  await paste(marks(40).replaceAll("\n0\t0", ""), 42, scale);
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
        await paste("teacher\tai\n5\t4\nabsent from the test, see the note in the register\t3", 2);
        const [scroll, inner] = await page.evaluate(
          "[document.documentElement.scrollWidth, document.documentElement.clientWidth]");
        assert.ok(scroll <= inner && inner <= width, `${name}: ${scroll} wide in ${inner}`);
        await shot(`${name}-unread`, true);
        const essays = lines(40, (i) => `${i + 1}\t${1 + (i % 6)}\t${1 + (i % 6)}`);
        for (const [kind, marks, n] of [["total", `id\tteacher\tai\n${essays}\nTotal\t136\t136`, 40],
          ["columns", twoTeachers, 100], ["many", `id\tteacher\tai\n${essays}\n${lines(8, (i) => `${i + 41}\t4\terror`)}`, 48],
          ["more", `id\tteacher\tai\n${essays}\n\t4\t4`, 40], ["fewer", `id\tteacher\tai\n${essays}`, 45]]) {
          await paste(marks, n);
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
