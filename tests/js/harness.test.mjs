// The browser harness itself: the local server, the Chrome driver and the sample essay.
import assert from "node:assert/strict";
import { existsSync, mkdtempSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";

import { findChrome, openPage } from "../browser/chrome.mjs";
import { serve } from "../browser/serve.mjs";

const needsChrome = { skip: findChrome() ? false : "Chrome not found", timeout: 60_000 };

function folder(files) {
  const dir = mkdtempSync(join(tmpdir(), "marking-margin-"));
  for (const [name, content] of Object.entries(files)) writeFileSync(join(dir, name), content);
  return dir;
}

test("serves files without cross-origin headers", async () => {
  const server = await serve(folder({ "index.html": "<p>hello</p>", "a.wasm": "x" }));
  try {
    const page = await fetch(server.url);
    assert.equal(await page.text(), "<p>hello</p>");
    assert.match(page.headers.get("content-type"), /^text\/html/);
    assert.equal(page.headers.get("cross-origin-opener-policy"), null);
    assert.equal(page.headers.get("cross-origin-embedder-policy"), null);
    assert.equal((await fetch(server.url + "a.wasm")).headers.get("content-type"), "application/wasm");
    assert.equal((await fetch(server.url + "missing.js")).status, 404);
  } finally {
    await server.close();
  }
});

test("breaks off after the given bytes", async () => {
  const server = await serve(folder({ "big.bin": "a".repeat(1000), "small.txt": "ok" }), { breakAfterBytes: 100 });
  try {
    assert.equal(await (await fetch(server.url + "small.txt")).text(), "ok");
    let received = 0;
    await assert.rejects(async () => {
      for await (const chunk of (await fetch(server.url + "big.bin")).body) received += chunk.length;
    });
    assert.ok(received <= 100, `received ${received} bytes`);
  } finally {
    await server.close();
  }
});

test("opens a page and reads a value from it", needsChrome, async () => {
  const server = await serve(folder({ "index.html": "<script>window.answer = 6 * 7;</script>" }));
  const page = await openPage(server.url);
  try {
    await page.waitFor("window.answer !== undefined", 10_000);
    assert.equal(await page.evaluate("window.answer"), 42);
    await assert.rejects(page.evaluate("nothing.here"), /nothing is not defined/);
    await assert.rejects(page.waitFor("false", 200), /Timed out/);
  } finally {
    await page.close();
    await server.close();
  }
});

test("sees a request made by a worker", needsChrome, async () => {
  const server = await serve(folder({
    "index.html": `<script>new Worker("w.js", { type: "module" }).onmessage = (e) => { window.got = e.data; };</script>`,
    "w.js": `postMessage(await (await fetch("data.txt")).text());`,
    "data.txt": "from the worker",
  }));
  const page = await openPage(server.url);
  try {
    await page.waitFor("window.got", 10_000);
    assert.ok(page.requests().includes(server.url + "data.txt"), page.requests().join("\n"));
  } finally {
    await page.close();
    await server.close();
  }
});

test("closing removes the profile folder it made, and no other", needsChrome, async () => {
  const profiles = fileURLToPath(new URL("../../var/chrome/", import.meta.url));
  const list = () => (existsSync(profiles) ? readdirSync(profiles).sort() : []);
  const before = list();
  const page = await openPage("about:blank");
  assert.equal(list().length, before.length + 1);
  await page.close();
  assert.deepEqual(list(), before);
});

test("sample has 400 words", () => {
  const essay = readFileSync(new URL("../fixtures/essay_400.txt", import.meta.url), "utf8");
  assert.equal(essay.match(/\S+/g).length, 400);
});
