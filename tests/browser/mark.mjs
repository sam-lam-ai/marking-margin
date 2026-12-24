// The mark page in real Chrome, with the site's own model: what it shows of an essay.
//   node --test tests/browser/mark.mjs
// Needs var/export/marker.int8.onnx, the tokenizer in var/models/ and Chrome. What the page shows is held to what
// Python says about the same texts (tests/make_page_cases.py). Failures, storage and the screen's sizes are checked in
// mark-faults.mjs; the two can run side by side.
import assert from "node:assert/strict";
import { test } from "node:test";

import {
  skip, read, settings, strings, comments, examples, SKILLS, sample, long, chinese, twenty, repeated,
  shuffled, server, q, text, texts, count, click, stage, hidden, modelRequests, cached, type, submit, until,
  mark, fresh, withFile, shown, decision, python, page,
} from "./mark-page.mjs";

test("before the first click: what the page does, that the essay stays, and what is downloaded", { skip }, async () => {
  const body = await text("main");
  assert.ok(body.includes(strings.en["mark.intro"]));
  assert.ok(body.includes("Your essay stays on this device."));
  assert.match(await text("#download-note"), /about 86 MB[\s\S]*69 MB/);
  assert.match(await text("#download-note"), /about 1\.0 s/);
  assert.equal(await count("#examples button"), 8);
  assert.equal(await page.evaluate("document.getElementById('mark').getAttribute('autocomplete')"), "off");
  // Letters, so that a button can't be taken for one of the marks 1 to 6.
  assert.deepEqual(await texts("#examples button"), [..."ABCDEFGH"]);
  const spoken = () => page.evaluate("document.querySelector('#examples button').getAttribute('aria-label')");
  assert.equal(await spoken(), "Essay A");
  await click("#toggle");
  assert.equal(await spoken(), "學生作文 A");
  await click("#toggle");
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
  assert.equal(await count("#result .comment"), wanted.comments);
  assert.ok(result.includes(strings.en["mark.skills_note"]), result);
  for (const comment of await texts("#result .comment p")) {
    assert.ok(SKILLS.some((skill, i) => comments.skills[skill][wanted.bands[i]].en === comment), comment);
  }
  assert.equal(await count("#result .limits li"), 7);
  assert.equal(await page.evaluate("document.querySelectorAll('#result .limits li')[3].innerText"),
    strings.en["limit.length"]);
  assert.equal(await page.evaluate("document.querySelector('#result .limits li:last-child').innerText"),
    "A second opinion, not a grade. The teacher decides.");
  assert.equal(await page.evaluate("document.querySelector('#result a').getAttribute('href')"), "trust.html?lang=en");
  assert.doesNotMatch(await text("body"), /NaN|undefined|null|\{\w+\}/);
  assert.ok(!result.includes("human mark"));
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
    assert.ok(result.includes(`The human mark for this essay is ${example.mark} out of 6.`), result);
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

test("a text shorter than any that taught the mark goes to the teacher, with the reason", { skip }, async () => {
  const sure = read("tests/fixtures/ordinary_texts.json")[16];  // 118 words; the model alone is sure of a 1
  await mark(sure);
  const result = await text("#result");
  assert.ok(result.includes("Ask the teacher") && !result.includes("Second opinion only"), result);
  assert.ok(result.includes(strings.en["mark.short"].replace("{n}", "150")), result);
  assert.ok(!result.includes(strings.en["mark.unsure"]), result);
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

test("a screen reader hears the label, the mark and the range, not the whole result", { skip }, async () => {
  await fresh();
  const said = () => page.evaluate("document.getElementById('said').textContent");
  await mark(sample);
  assert.equal(await page.evaluate("document.querySelector('#result[aria-live], #result [aria-live]')"), null);
  assert.equal(await page.evaluate("document.getElementById('said').getAttribute('aria-live')"), "polite");
  const [label, shownMark, range] = await Promise.all(
    ["#result .label", "#result .mark", "#result .range"].map(text));
  await page.waitFor("document.getElementById('said').textContent !== ''", 5_000);
  assert.equal(await said(), `${label}. ${shownMark}. ${range}.`);
  // A message that isn't a mark is short, and said whole.
  await mark(twenty, "refused");
  await page.waitFor("document.getElementById('said').textContent !== ''", 5_000);
  assert.equal(await said(), "Not suitable for marking. At least 50 English words are needed.");
  await type("");
  assert.equal(await said(), "");
});

/** Keep every message that appears in the spoken line. */
const listen = () => page.evaluate(`(() => {
  window.spoken = [];
  const said = document.getElementById("said");
  new MutationObserver(() => said.textContent && window.spoken.push(said.textContent))
    .observe(said, { childList: true });
})()`);
const spokenSoFar = () => page.evaluate("window.spoken");

test("a message that comes a second time is said again", { skip }, async () => {
  await fresh();
  await listen();
  await type("Too short.");
  for (let press = 0; press < 2; press++) {
    await submit();
    await new Promise((done) => setTimeout(done, 500));
  }
  const message = "Not suitable for marking. At least 50 English words are needed.";
  assert.deepEqual(await spokenSoFar(), [message, message]);
});

test("how far the marking is goes to the same spoken line", { skip }, async () => {
  await fresh();
  assert.equal(await count("[role=status]"), 0); // a box that appears together with its text is often not heard
  await listen();
  await mark(long);
  await new Promise((done) => setTimeout(done, 500));
  const spoken = await spokenSoFar();
  const stages = ["mark.starting", "mark.marking"].map((key) => strings.en[key].replace("…", ""));
  assert.ok(spoken.length > 1 && stages.some((stage) => spoken[0].startsWith(stage)), q(spoken));
  assert.ok(!q(spoken).includes("…"), q(spoken)); // three dots and a full stop would be read out
});

test("the keyboard focus stays on an example button when its result arrives", { skip }, async () => {
  await fresh();
  await page.evaluate("document.querySelectorAll('#examples button')[2].focus()");
  await page.evaluate("document.activeElement.click()");
  await submit();
  await until("done");
  assert.equal(await page.evaluate("document.activeElement.textContent"), "C");
  assert.equal(await page.evaluate("document.activeElement.getAttribute('aria-pressed')"), "true");
  await type(sample);
  assert.equal(await count("#examples button[aria-pressed=true]"), 0);
});

test("no third comment for a skill that is no stronger than the two lowest, or that needs work", { skip }, async () => {
  // The model's six language numbers are replaced by ones that give these scores.
  const raw = (scores) => scores.map((score, i) => (score - settings.stretch[i][0]) / settings.stretch[i][1]);
  for (const [scores, third] of [
    [[3, 3, 3, 3, 3, 3], null],          // all alike
    [[2.5, 3, 3, 3, 3, 3], null],        // the best of the others equals the second lowest
    [[1, 1, 1.5, 2, 2, 2], null],        // the best of the others needs work
    [[2.5, 2.5, 4, 3, 3, 3], "Vocabulary · Strong"],
  ]) {
    await withFile("worker.js", (code) => code.replace("Array.from(output.language.data)", q(raw(scores))), async () => {
      await fresh();
      await mark(sample);
      assert.equal(await count("#result .comment"), third ? 3 : 2, q(scores));
      assert.equal(await count("#result h3"), third ? 2 : 1, q(scores));
      if (third) assert.equal(await page.evaluate("document.querySelector('#result .comment:last-of-type h4, "
        + "#result h3:last-of-type + .comment h4').innerText"), third);
    });
  }
});

test("one essay at a time: presses don't pile up in the worker", { skip }, async () => {
  const { identifier } = await page.cdp("Page.addScriptToEvaluateOnNewDocument", { source: `
    window.sent = [];
    const post = Worker.prototype.postMessage;
    Worker.prototype.postMessage = function (message, ...rest) {
      if (message.type === "mark") window.sent.push(message.text);
      return post.call(this, message, ...rest);
    };` });
  // The texts are typed and sent one after another, a moment apart, as a visitor would.
  const press = (values) => page.evaluate(`(async () => {
    window.sent = [];
    const box = document.getElementById("essay");
    for (const value of ${q(values)}) {
      box.value = value;
      box.dispatchEvent(new Event("input"));
      document.getElementById("mark-form").requestSubmit();
      await new Promise((done) => setTimeout(done, 100));
    }
  })()`);
  try {
    await fresh();
    await mark(sample);
    // Ten presses on one text: the box doesn't change between them.
    await page.evaluate(`(async () => {
      window.sent = [];
      for (let i = 0; i < 10; i++) {
        document.getElementById("mark-form").requestSubmit();
        await new Promise((done) => setTimeout(done, 100));
      }
    })()`);
    await until("done");
    assert.equal(await page.evaluate("window.sent.length"), 1);
    // Three texts sent while a long one is marked: only the last of them is marked after it.
    await press([long, examples[0].text, examples[1].text, examples[2].text]);
    await until("done");
    assert.deepEqual(await page.evaluate("window.sent"), [long, examples[2].text]);
    assert.deepEqual(await shown(), decision(python[examples[2].id]));
  } finally {
    await page.cdp("Page.removeScriptToEvaluateOnNewDocument", { identifier });
  }
});
