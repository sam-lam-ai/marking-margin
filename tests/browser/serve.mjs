// A small static server for the browser checks. Like GitHub Pages, it sends no special headers.
import { createReadStream, readFileSync, statSync } from "node:fs";
import { createServer } from "node:http";
import { extname, resolve, sep } from "node:path";

const TYPES = {
  ".html": "text/html; charset=utf-8", ".js": "text/javascript", ".mjs": "text/javascript", ".css": "text/css",
  ".json": "application/json", ".wasm": "application/wasm", ".txt": "text/plain; charset=utf-8", ".svg": "image/svg+xml",
};

async function sendWithPauses(response, bytes, ms) {
  const third = Math.ceil(bytes.length / 3);
  for (let start = 0; start < bytes.length && !response.destroyed; start += third) {
    if (start) await new Promise((done) => setTimeout(done, ms));
    response.write(bytes.subarray(start, start + third));
  }
  response.end();
}

/**
 * Serve a folder on this computer. breakAfterBytes cuts every longer file off there, like a lost connection; set the
 * returned server's breakAfterBytes to undefined to mend it. Set its stallAfterBytes to stop sending there without
 * closing, and its pauseMs to send the model in three parts with that wait between them.
 */
export async function serve(dir, { breakAfterBytes } = {}) {
  const root = resolve(dir);
  const settings = { breakAfterBytes };
  const server = createServer((request, response) => {
    let path, size;
    try {
      const name = decodeURIComponent(new URL(request.url, "http://localhost").pathname);
      path = resolve(root, "." + (name.endsWith("/") ? name + "index.html" : name));
      const file = statSync(path);
      if (!path.startsWith(root + sep) || !file.isFile()) throw new Error("not served");
      size = file.size;
    } catch {
      response.writeHead(404).end();
      return;
    }
    response.writeHead(200, {
      "Content-Type": TYPES[extname(path)] ?? "application/octet-stream",
      "Content-Length": size,
    });
    if (size > settings.breakAfterBytes) {  // never true when it is undefined
      createReadStream(path, { end: settings.breakAfterBytes - 1 })
        .on("end", () => response.socket.end())  // the promised length is never reached
        .pipe(response, { end: false });
    } else if (size > settings.stallAfterBytes) {
      createReadStream(path, { end: settings.stallAfterBytes - 1 }).pipe(response, { end: false });
    } else if (settings.pauseMs && size > 30_000_000) {
      sendWithPauses(response, readFileSync(path), settings.pauseMs);
    } else {
      createReadStream(path).pipe(response);
    }
  });
  await new Promise((done) => server.listen(0, "127.0.0.1", done));
  return Object.assign(settings, {
    url: `http://127.0.0.1:${server.address().port}/`,
    close() {
      server.closeAllConnections();
      return new Promise((done) => server.close(done));
    },
  });
}
