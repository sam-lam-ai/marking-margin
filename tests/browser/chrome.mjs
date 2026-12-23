// Drive the installed Chrome over its DevTools protocol, with no packages.
import { spawn } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync } from "node:fs";
import { rm } from "node:fs/promises";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

const PROFILES = fileURLToPath(new URL("../../var/chrome/", import.meta.url));

/** The path of Chrome (CHROME_PATH, then the usual Windows folders), or null. */
export function findChrome() {
  const folders = [process.env.PROGRAMFILES, process.env["PROGRAMFILES(X86)"], process.env.LOCALAPPDATA];
  const paths = [
    process.env.CHROME_PATH,
    ...folders.filter(Boolean).map((folder) => join(folder, "Google", "Chrome", "Application", "chrome.exe")),
  ];
  return paths.find((path) => path && existsSync(path)) ?? null;
}

/** Start Chrome with a fresh profile: the process, the profile folder and the address of its DevTools socket. */
function launch(headed) {
  mkdirSync(PROFILES, { recursive: true });
  const profile = mkdtempSync(join(PROFILES, "profile-"));
  const chrome = spawn(findChrome(), [
    ...(headed ? [] : ["--headless=new"]),
    "--remote-debugging-port=0",
    `--user-data-dir=${profile}`,
    "--no-first-run", "--no-default-browser-check", "--disable-background-networking",
    "about:blank",
  ], { stdio: ["ignore", "ignore", "pipe"] });
  const address = new Promise((resolve, reject) => {
    let log = "";
    chrome.stderr.on("data", (chunk) => {
      log += chunk;
      const found = log.match(/DevTools listening on (ws:\/\/\S+)/);
      if (found) resolve(found[1]);
    });
    chrome.on("error", reject);
    chrome.on("exit", () => reject(new Error(`Chrome stopped at once:\n${log}`)));
  });
  return { chrome, profile, address };
}

/** A DevTools connection: send(method, params, sessionId) gives a promise, onEvent gets everything else. */
async function connect(address, onEvent) {
  const socket = new WebSocket(address);
  await new Promise((resolve, reject) => {
    socket.onopen = resolve;
    socket.onerror = () => reject(new Error("Could not connect to Chrome"));
  });
  const waiting = new Map();
  let lastId = 0;
  socket.onmessage = ({ data }) => {
    const message = JSON.parse(data);
    if (!message.id) return onEvent(message);
    const { resolve, reject } = waiting.get(message.id);
    waiting.delete(message.id);
    if (message.error) reject(new Error(message.error.message));
    else resolve(message.result);
  };
  socket.onclose = () => waiting.forEach(({ reject }) => reject(new Error("Chrome closed the connection")));
  return (method, params = {}, sessionId) => new Promise((resolve, reject) => {
    // A socket that is closing drops what it is sent without a word, and no answer would ever come.
    if (socket.readyState !== WebSocket.OPEN) return reject(new Error("Chrome closed the connection"));
    const id = ++lastId;
    waiting.set(id, { resolve, reject });
    socket.send(JSON.stringify({ id, method, params, sessionId }));
  });
}

/** Open a page in a new Chrome. Always call close() when done: it stops Chrome and removes the profile. */
export async function openPage(url, { headed = false } = {}) {
  const { chrome, profile, address } = launch(headed);
  const kill = () => chrome.kill();
  process.on("exit", kill);
  // "error" instead of "exit" is what comes when Chrome could not be started at all.
  const exited = new Promise((resolve) => chrome.on("exit", resolve).on("error", resolve));
  const requested = [];
  const errors = [];
  let send;

  // Record the requests of one target, and do the same for every worker it starts before the worker runs.
  async function watch(sessionId) {
    await send("Network.enable", {}, sessionId);
    await send("Target.setAutoAttach", { autoAttach: true, waitForDebuggerOnStart: true, flatten: true }, sessionId);
    await send("Runtime.runIfWaitingForDebugger", {}, sessionId);
  }

  async function close() {
    if (send) send("Browser.close").catch(() => {});
    else kill();
    const timer = setTimeout(kill, 5000);
    await exited;
    clearTimeout(timer);
    process.off("exit", kill);
    // Only the folder made above. Chrome can hold its files for a moment after it stops, hence the retries.
    await rm(profile, { recursive: true, force: true, maxRetries: 10, retryDelay: 200 });
  }

  try {
    send = await connect(await address, ({ method, params }) => {
      if (method === "Network.requestWillBeSent") requested.push(params.request.url);
      // What the console would show in red: uncaught exceptions, blocked requests and failed loads.
      if (method === "Runtime.exceptionThrown") errors.push(params.exceptionDetails.exception?.description
        ?? params.exceptionDetails.text);
      if (method === "Log.entryAdded" && params.entry.level === "error") errors.push(params.entry.text);
      // A worker can be gone before these calls are answered; that is not a fault.
      if (method === "Target.attachedToTarget") watch(params.sessionId).catch(() => {});
    });
    const { targetId } = await send("Target.createTarget", { url: "about:blank" });
    const { sessionId } = await send("Target.attachToTarget", { targetId, flatten: true });
    await watch(sessionId);
    await send("Page.enable", {}, sessionId);
    await send("Runtime.enable", {}, sessionId);
    await send("Log.enable", {}, sessionId);
    const { errorText } = await send("Page.navigate", { url }, sessionId);
    if (errorText) throw new Error(`Could not open ${url}: ${errorText}`);

    // Chrome may never answer, for example when a worker dies without a word, so every question has a time limit.
    const evaluate = async (js, ms = 120_000) => {
      let timer;
      const { result, exceptionDetails } = await Promise.race([
        send("Runtime.evaluate", { expression: js, awaitPromise: true, returnByValue: true }, sessionId),
        new Promise((resolve, reject) => {
          timer = setTimeout(() => reject(new Error(`No answer after ${ms} ms: ${js.slice(0, 200)}`)), ms);
        }),
      ]).finally(() => clearTimeout(timer));
      if (exceptionDetails) {
        throw new Error(exceptionDetails.exception?.description ?? exceptionDetails.exception?.value
          ?? exceptionDetails.text);
      }
      return result.value;
    };

    return {
      profile,
      evaluate,
      /** Ask until the value is truthy, then give it back. */
      async waitFor(js, ms) {
        const end = Date.now() + ms;
        for (;;) {
          // While the page is still loading, an expression can fail; only running out of time counts.
          // An answer may never come, so each question also has only the time that is left.
          let timer;
          const value = await Promise.race([
            evaluate(js).catch(() => undefined),
            new Promise((resolve) => { timer = setTimeout(resolve, Math.max(0, end - Date.now())); }),
          ]);
          clearTimeout(timer);
          if (value) return value;
          if (Date.now() >= end) throw new Error(`Timed out after ${ms} ms waiting for: ${js}`);
          await new Promise((resolve) => setTimeout(resolve, 100));
        }
      },
      requests: () => [...requested],
      errors: () => [...errors],
      /** Any other DevTools command for this page, such as setting the screen's size. */
      cdp: (method, params) => send(method, params, sessionId),
      close,
    };
  } catch (error) {
    await close();
    throw error;
  }
}
