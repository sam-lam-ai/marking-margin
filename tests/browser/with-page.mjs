// What a browser check needs around it: a folder of files, a server for it, and Chrome on its front page.
import { mkdtempSync, writeFileSync } from "node:fs";
import { rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { openPage } from "./chrome.mjs";
import { serve } from "./serve.mjs";

/** A new temporary folder holding the given files: {name: content}. */
export function makeFolder(files) {
  const dir = mkdtempSync(join(tmpdir(), "marking-margin-"));
  for (const [name, content] of Object.entries(files)) writeFileSync(join(dir, name), content);
  return dir;
}

/** Remove a folder that makeFolder made. */
export const removeFolder = (dir) => rm(dir, { recursive: true, force: true, maxRetries: 10, retryDelay: 200 });

/** Serve the files, open the page, run(page, server), and clean everything up whether run succeeds or not. */
export async function withPage(files, run) {
  const dir = makeFolder(files);
  try {
    const server = await serve(dir);
    try {
      const page = await openPage(server.url);
      try {
        return await run(page, server);
      } finally {
        await page.close();
      }
    } finally {
      await server.close();
    }
  } finally {
    await removeFolder(dir);
  }
}
