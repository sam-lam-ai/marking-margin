// How long one essay takes in Chrome on this computer, for each model size. Saved in eval/results/browser_speed.json.
//   node tests/browser/speed.mjs --threads 1 [--size 68m] [--headed] [--full]
//   node tests/browser/speed.mjs --trained [--headed]     the site's own file, var/export/marker.int8.onnx
// The official figure is a --headed run with the window uncovered from start to end, on mains power.
// Needs the files var/export/speed-<size>.int8.onnx (--full: speed-<size>.onnx) and the downloaded tokenizers.
import { execFileSync } from "node:child_process";
import { copyFileSync, existsSync, mkdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";

import { openPage } from "./chrome.mjs";
import { serve } from "./serve.mjs";

const ROOT = fileURLToPath(new URL("../../", import.meta.url));
const RESULTS = join(ROOT, "eval", "results", "browser_speed.json");
const WARM_UP = 2, TIMED = 20, MAX_TOKENS = 1024;

const { values: args } = parseArgs({ options: {
  threads: { type: "string", default: "1" },
  size: { type: "string" },
  headed: { type: "boolean", default: false },
  full: { type: "boolean", default: false },  // the full-precision file, for information only
  trained: { type: "boolean", default: false },  // the site's file, saved under "trained"
} });
const threads = Number(args.threads);
const published = args.trained
  ? JSON.parse(readFileSync(join(ROOT, "web", "settings.json"), "utf8")).model
  : null;
const essay = readFileSync(join(ROOT, "tests", "fixtures", "essay_400.txt"), "utf8");

/** A folder like the published site, with the test page added. */
function buildFolder(size, model) {
  const out = join(ROOT, "var", "speed", published ? "trained" : size);
  execFileSync(join(ROOT, ".venv", "Scripts", "python.exe"), [
    "-c", "import sys; from pathlib import Path; import build_site; build_site.build(*map(Path, sys.argv[1:]))",
    out, model, join(ROOT, "var", "models", `ettin-${size}`),
  ], { cwd: ROOT });
  copyFileSync(join(ROOT, "tests", "browser", "bench.html"), join(out, "bench.html"));
  return out;
}

async function measure(size) {
  const file = published ? "marker.int8.onnx" : `speed-${size}${args.full ? "" : ".int8"}.onnx`;
  const name = published?.file ?? file;  // build_site gives the site's file its published name
  const model = join(ROOT, "var", "export", file);
  const folder = buildFolder(size, model);
  const server = await serve(folder);
  const page = await openPage(server.url + "bench.html", { headed: args.headed });
  try {
    await page.waitFor("typeof ask === 'function'", 10_000);
    // Without these headers the runtime quietly uses one thread, so check instead of recording a wrong number.
    if (threads > 1 && !await page.evaluate("crossOriginIsolated")) throw new Error("This page can't use threads");
    const load = { type: "load", model: name, tokenizer: "tokenizer/", maxTokens: MAX_TOKENS, threads };
    await page.evaluate(`ask(${JSON.stringify(load)})`);
    const marks = [];
    for (let id = 0; id < WARM_UP + TIMED; id++) {
      marks.push(await page.evaluate(`ask(${JSON.stringify({ type: "mark", id, text: essay })})`));
    }
    if (args.headed && await page.evaluate("wasHidden")) {
      throw new Error("The window was hidden during the run, which slows Chrome down. Run again and leave it uncovered.");
    }
    const mains = await page.evaluate("navigator.getBattery().then((battery) => battery.charging)");
    const seconds = marks.slice(WARM_UP).map((mark) => mark.ms / 1000).sort((a, b) => a - b);
    const chrome = await page.evaluate(
      "navigator.userAgentData.getHighEntropyValues(['fullVersionList']).then((data) => " +
      "data.fullVersionList.find((entry) => entry.brand === 'Google Chrome')?.version)");

    // Everything the browser asked for, the worker's requests included, at its size on disk (no compression).
    const fetched = [...new Set(page.requests())].filter((url) => /^(https?|wss?):/.test(url));
    const outside = fetched.filter((url) => !url.startsWith(server.url));
    if (outside.length) throw new Error(`The page asked for something from elsewhere: ${outside.join(", ")}`);
    const files = fetched
      .map((url) => url.slice(server.url.length))
      .filter((file) => existsSync(join(folder, file)));
    for (const needed of [name, "tokenizer/tokenizer.json", "vendor/ort-wasm-simd-threaded.wasm"]) {
      if (!files.includes(needed)) throw new Error(`The request for ${needed} was not seen`);
    }
    const bytes = files.reduce((total, file) => total + statSync(join(folder, file)).size, 0);

    return {
      size, threads, headed: args.headed, mains,
      ...(published && { model_sha256: published.sha256 }),
      median_s: Number(((seconds[TIMED / 2 - 1] + seconds[TIMED / 2]) / 2).toFixed(3)),
      slowest_s: Number(seconds.at(-1).toFixed(3)),
      runs: seconds.length,
      tokens: marks[0].tokens,
      model_bytes: statSync(model).size,
      first_visit_bytes: bytes,
      chrome,
    };
  } finally {
    await page.close();
    await server.close();
  }
}

/** Put one row in the results file, replacing the same setting and keeping everything else there. */
function save(row) {
  const results = existsSync(RESULTS) ? JSON.parse(readFileSync(RESULTS, "utf8")) : {};
  const same = (other) => other.size === row.size && other.threads === row.threads && other.headed === row.headed;
  const list = args.trained ? "trained" : "sizes";
  const before = args.full ? results[`full_precision_${row.size}`] : results[list]?.find(same);
  if (args.full) {
    results[`full_precision_${row.size}`] = row;
  } else {
    results[list] ??= [];
    const at = results[list].findIndex(same);
    results[list].splice(at < 0 ? results[list].length : at, at < 0 ? 0 : 1, row);
  }
  mkdirSync(join(ROOT, "eval", "results"), { recursive: true });
  writeFileSync(RESULTS, JSON.stringify(results, null, 2) + "\n");
  console.log(JSON.stringify(row));
  if (before) console.log(`  the run before this one had a median of ${before.median_s} s`);
}

const sizes = args.trained ? ["68m"] : args.size ? [args.size] : ["17m", "32m", "68m"];
for (const size of sizes) save(await measure(size));
