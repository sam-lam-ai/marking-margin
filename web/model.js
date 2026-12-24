// The page's side of the model, which runs in a Web Worker (worker.js).

/**
 * Start the worker and load the model. `ready` settles when it can mark. mark(text) resolves with the worker's result,
 * or with null when a newer essay has replaced this one. An error's `code` says what failed: "load" or "mark".
 * onProgress({loaded, total}) follows the download, in bytes of the model file.
 */
export function createMarker({ settings, onProgress }) {
  const worker = new Worker(new URL("worker.js", import.meta.url), { type: "module" });
  const waiting = new Map();  // 0 for the load, else the essay's number
  let latest = 0;
  let busy = Promise.resolve();  // settles when the worker has finished the essay it is marking
  let broken = null;  // what ended the worker
  const answer = (id) => new Promise((resolve, reject) => waiting.set(id, { resolve, reject }));
  const fail = (error) => {
    broken = error;
    for (const { reject } of waiting.values()) reject(error);
    waiting.clear();
  };
  const ready = answer(0);
  ready.catch(() => {});  // mark() passes the failure on
  worker.onmessage = ({ data }) => {
    if (data.type === "progress") {
      // The server may not say how big the file is; the settings do.
      const total = data.total || settings.model.bytes;
      onProgress({ loaded: Math.min(data.loaded, total), total });
      return;
    }
    const id = data.id ?? 0;
    if (data.type === "error") {
      waiting.get(id)?.reject(Object.assign(new Error(data.message), { code: data.code }));
    } else {
      waiting.get(id)?.resolve(data);
    }
    waiting.delete(id);
  };
  worker.onerror = () => fail(Object.assign(new Error("the worker stopped"), { code: "load" }));
  worker.postMessage({
    type: "load", model: settings.model.file, sha256: settings.model.sha256, tokenizer: "tokenizer/",
    maxTokens: settings.max_tokens, threads: 1,  // more threads need headers that GitHub Pages doesn't send
  });

  return {
    ready,
    async mark(text) {
      const id = ++latest;
      try {
        await ready;
        await busy;
        if (id !== latest) return null;  // never sent: the model marks one essay at a time
        if (broken) throw broken;
        const result = answer(id);
        busy = result.catch(() => {});
        worker.postMessage({ type: "mark", id, text });
        const found = await result;
        return id === latest ? found : null;
      } catch (error) {
        if (id !== latest) return null;
        throw error;
      }
    },
    close() {
      worker.terminate();
      fail(Object.assign(new Error("closed"), { code: "load" }));
    },
  };
}
