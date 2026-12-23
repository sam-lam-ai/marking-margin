// The browser harness itself: the local server, the Chrome driver and the sample essay.
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { test } from "node:test";

import { findChrome, openPage } from "../browser/chrome.mjs";
import { serve } from "../browser/serve.mjs";
import { makeFolder, removeFolder, withPage } from "../browser/with-page.mjs";

const needsChrome = { skip: findChrome() ? false : "Chrome not found", timeout: 60_000 };

/** A server for some files, stopped and cleared away when the test ends. */
async function served(t, files, options) {
  const dir = makeFolder(files);
  const server = await serve(dir, options);
  t.after(async () => {
    await server.close();
    await removeFolder(dir);
  });
  return server;
}

test("serves files without cross-origin headers", async (t) => {
  const server = await served(t, { "index.html": "<p>hello</p>", "a.wasm": "x" });
  const page = await fetch(server.url);
  assert.equal(await page.text(), "<p>hello</p>");
  assert.match(page.headers.get("content-type"), /^text\/html/);
  assert.equal(page.headers.get("cross-origin-opener-policy"), null);
  assert.equal(page.headers.get("cross-origin-embedder-policy"), null);
  assert.equal((await fetch(server.url + "a.wasm")).headers.get("content-type"), "application/wasm");
  assert.equal((await fetch(server.url + "missing.js")).status, 404);
});

test("breaks off after the given bytes, until that is switched off", async (t) => {
  const server = await served(t, { "big.bin": "a".repeat(1000), "small.txt": "ok" }, { breakAfterBytes: 100 });
  assert.equal(await (await fetch(server.url + "small.txt")).text(), "ok");
  let received = 0;
  await assert.rejects(async () => {
    for await (const chunk of (await fetch(server.url + "big.bin")).body) received += chunk.length;
  });
  assert.equal(received, 100);
  server.breakAfterBytes = undefined;
  assert.equal((await (await fetch(server.url + "big.bin")).text()).length, 1000);
});

test("opens a page and reads a value from it", needsChrome, async () => {
  await withPage({ "index.html": "<script>window.answer = 6 * 7;</script>" }, async (page) => {
    await page.waitFor("window.answer !== undefined", 10_000);
    assert.equal(await page.evaluate("window.answer"), 42);
    await assert.rejects(page.evaluate("nothing.here"), /nothing is not defined/);
    await assert.rejects(page.waitFor("false", 200), /Timed out/);
  });
});

test("gives up waiting when the page never answers", needsChrome, async () => {
  await withPage({ "index.html": "" }, async (page) => {
    await assert.rejects(page.waitFor("new Promise(() => {})", 200), /Timed out/);
  });
});

test("an evaluation that never answers fails with a clear message", needsChrome, async () => {
  await withPage({ "index.html": "" }, async (page) => {
    await assert.rejects(page.evaluate("new Promise(() => {})", 200), /No answer after 200 ms: new Promise/);
    assert.equal(await page.evaluate("1"), 1); // the connection still works
  });
});

test("fails, and doesn't hang, once Chrome is gone", needsChrome, async () => {
  await withPage({ "index.html": "" }, async (page) => {
    await page.close();
    await assert.rejects(page.evaluate("1"), /closed/);
    await assert.rejects(page.waitFor("1", 200), /Timed out/);
  });
});

test("cleans up after a failing check", needsChrome, async () => {
  let url;
  await assert.rejects(withPage({ "index.html": "" }, async (page, server) => {
    url = server.url;
    throw new Error("the check failed");
  }), /the check failed/);
  await assert.rejects(fetch(url));
});

test("sees a request made by a worker", needsChrome, async () => {
  await withPage({
    "index.html": `<script>new Worker("w.js", { type: "module" }).onmessage = (e) => { window.got = e.data; };</script>`,
    "w.js": `postMessage(await (await fetch("data.txt")).text());`,
    "data.txt": "from the worker",
  }, async (page, server) => {
    await page.waitFor("window.got", 10_000);
    assert.ok(page.requests().includes(server.url + "data.txt"), page.requests().join("\n"));
  });
});

test("closing removes the profile folder it made", needsChrome, async () => {
  const page = await openPage("about:blank");
  try {
    assert.ok(existsSync(page.profile), "a profile folder while open");
  } finally {
    await page.close();
  }
  assert.ok(!existsSync(page.profile), "gone once closed");
});

test("sample has 400 words", () => {
  const essay = readFileSync(new URL("../fixtures/essay_400.txt", import.meta.url), "utf8");
  assert.equal(essay.match(/\S+/g).length, 400);
});
