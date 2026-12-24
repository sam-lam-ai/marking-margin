// The marker, run off the page's main thread so the page stays responsive. Nothing here sends the essay anywhere.
import * as ort from "./vendor/ort.wasm.min.mjs";
import { Tokenizer } from "./vendor/tokenizers.min.mjs";
import { cleanText } from "./clean.js";
import { countWords } from "./refuse.js";

const CACHE = "marking-margin-model";  // every site of one GitHub account shares an address, so the name says whose
const STALL_MS = 30_000;  // no byte of the model for this long: it isn't coming
let session, tokenizer, maxTokens;

/** Fetch a file that must be there. */
async function get(url, signal) {
  const response = await fetch(url, { signal });
  if (!response.ok) throw new Error(`${response.status} for ${url}`);
  return response;
}

/**
 * The model's bytes, with a progress message for every part. A broken download throws, so no half file is used. One
 * that stops without breaking off is given up through `stop` after 30 seconds, so the page can offer another try.
 */
async function download(url, stop) {
  let timer;
  const wait = () => {
    clearTimeout(timer);
    timer = setTimeout(() => stop.abort(new Error("the download stopped moving")), STALL_MS);
  };
  try {
    wait();
    const response = await get(url, stop.signal);
    // GitHub Pages compresses the model, and content-length is then the compressed size. 0 means: size not known.
    const total = response.headers.has("content-encoding") ? 0 : Number(response.headers.get("content-length"));
    const parts = [];
    let loaded = 0;
    const reader = response.body.getReader();  // not "for await": Safari has that only since version 27
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      wait();
      parts.push(value);
      loaded += value.length;
      postMessage({ type: "progress", loaded, total });
    }
    return new Uint8Array(await new Blob(parts).arrayBuffer());
  } finally {
    clearTimeout(timer);
  }
}

const fingerprint = async (bytes) => Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256", bytes)),
  (byte) => byte.toString(16).padStart(2, "0")).join("");

/**
 * The published model: from the browser's cache, else downloaded, checked and kept. A file that fails the check is not
 * kept. A browser that refuses its cache (a private window can) downloads each time and still works.
 */
async function modelBytes(url, sha256, stop) {
  if (!sha256) return download(url, stop);  // the speed and parity checks name a file of their own
  const address = new URL(url, location.href).href;
  let cache = null;
  try {
    cache = await caches.open(CACHE);
    const kept = await cache.match(address);
    if (kept) {
      const bytes = new Uint8Array(await kept.arrayBuffer());
      if (await fingerprint(bytes) === sha256) return bytes;
      await cache.delete(address);
    }
  } catch {
    // no cache, or a kept file that can't be read: download it
  }
  const bytes = await download(address, stop);
  if (await fingerprint(bytes) !== sha256) throw new Error("the model file is not the published one");
  try {
    for (const old of await cache.keys()) await cache.delete(old);  // earlier models, before room is needed
    await cache.put(address, new Response(bytes));
  } catch {
    // not kept: the next visit downloads it again
  }
  return bytes;
}

async function load(message) {
  const start = performance.now();
  ort.env.wasm.wasmPaths = new URL("vendor/", import.meta.url).href;
  ort.env.wasm.numThreads = message.threads;
  maxTokens = message.maxTokens;
  const folder = message.tokenizer.replace(/\/?$/, "/");
  // If one file fails, stop the others: a retry must not load the model while the old download still runs.
  const stop = new AbortController();
  const json = async (url) => (await get(url, stop.signal)).json();
  const [bytes, words, settings] = await Promise.all([
    modelBytes(message.model, message.sha256, stop),
    json(folder + "tokenizer.json"),
    json(folder + "tokenizer_config.json"),
  ]).catch((error) => {
    stop.abort();
    throw error;
  });
  tokenizer = new Tokenizer(words, settings);
  session = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });
  postMessage({ type: "ready", ms: performance.now() - start });
}

async function mark({ id, text }) {
  const start = performance.now();
  let { ids } = tokenizer.encode(cleanText(text));
  const tokens = ids.length;
  const cut = tokens > maxTokens;
  if (cut) ids = [...ids.slice(0, maxTokens - 1), ids[tokens - 1]];  // as encode() in marker/model.py
  const shape = [1, ids.length];
  const output = await session.run({
    input_ids: new ort.Tensor("int64", BigInt64Array.from(ids, BigInt), shape),
    attention_mask: new ort.Tensor("int64", new BigInt64Array(ids.length).fill(1n), shape),
  });
  // How far into the essay the model read, in words, for the note on an essay that was cut.
  const wordsRead = countWords(tokenizer.decode(ids, { skip_special_tokens: true, clean_up_tokenization_spaces: false }));
  postMessage({
    type: "result", id, probs: Array.from(output.probs.data), language: Array.from(output.language.data),
    tokens, cut, wordsRead, ms: performance.now() - start,
  });
}

// One message at a time: the model can't mark two essays at once.
let queue = Promise.resolve();
onmessage = ({ data }) => {
  const step = data.type === "load" ? load : mark;
  queue = queue.then(() => step(data)).catch((error) => {
    postMessage({ type: "error", id: data.id ?? null, code: data.type, message: String(error.message ?? error) });
  });
};
