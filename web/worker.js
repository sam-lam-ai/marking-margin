// The marker, run off the page's main thread so the page stays responsive. Nothing here sends the essay anywhere.
import * as ort from "./vendor/ort.wasm.min.mjs";
import { Tokenizer } from "./vendor/tokenizers.min.mjs";

let session, tokenizer, maxTokens;

/** Fetch a file that must be there. */
async function get(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${response.status} for ${url}`);
  return response;
}

/** The model's bytes, with a progress message for every part. A broken download throws, so no half file is used. */
async function download(url) {
  const response = await get(url);
  const total = Number(response.headers.get("content-length"));
  const parts = [];
  let loaded = 0;
  for await (const part of response.body) {
    parts.push(part);
    loaded += part.length;
    postMessage({ type: "progress", loaded, total });
  }
  return new Uint8Array(await new Blob(parts).arrayBuffer());
}

async function load(message) {
  const start = performance.now();
  ort.env.wasm.wasmPaths = new URL("vendor/", import.meta.url).href;
  ort.env.wasm.numThreads = message.threads;
  maxTokens = message.maxTokens;
  const folder = message.tokenizer.replace(/\/?$/, "/");
  const [bytes, words, settings] = await Promise.all([
    download(message.model),
    get(folder + "tokenizer.json").then((response) => response.json()),
    get(folder + "tokenizer_config.json").then((response) => response.json()),
  ]);
  tokenizer = new Tokenizer(words, settings);
  session = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });
  postMessage({ type: "ready", ms: performance.now() - start });
}

async function mark({ id, text }) {
  const start = performance.now();
  let { ids } = tokenizer.encode(text);
  const tokens = ids.length;
  const cut = tokens > maxTokens;
  if (cut) ids = [...ids.slice(0, maxTokens - 1), ids[tokens - 1]];  // as encode() in marker/model.py
  const shape = [1, ids.length];
  const output = await session.run({
    input_ids: new ort.Tensor("int64", BigInt64Array.from(ids, BigInt), shape),
    attention_mask: new ort.Tensor("int64", new BigInt64Array(ids.length).fill(1n), shape),
  });
  postMessage({
    type: "result", id, probs: Array.from(output.probs.data), language: Array.from(output.language.data),
    tokens, cut, ms: performance.now() - start,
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
