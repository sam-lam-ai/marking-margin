// Page 1: a visitor pastes an English essay and the model in their browser marks it. Nothing sends the essay anywhere.
import { el, fill, startPage } from "./app.js";
import { band, decide, languageScores } from "./decode.js";
import { createMarker } from "./model.js";
import { countWords, oddOrder, refusal } from "./refuse.js";

const SKILLS = ["cohesion", "syntax", "vocabulary", "phraseology", "grammar", "conventions"];  // as marker/config.py
const MARKS = [1, 2, 3, 4, 5, 6];
// No essay that taught or tested the overall mark is shorter. A shorter text nearly always gets a 1 or a 2, however
// good it is.
const SHORTEST = 150;
const REASONS = { short: "copy.too_short", not_english: "copy.not_english", repeated: "copy.repeated" };
const LIMITS = ["limit.american", "limit.topics", "limit.chinese", "limit.length", "limit.bands", "limit.why",
  "copy.every_result"];

const byId = (id) => document.getElementById(id);
const box = byId("essay");

let strings, language, settings, comments, examples, speed;
// The essay last sent with the button: {text, stage, reason, outcome, code}. Any change to the box drops it, so a result
// never stands next to another text.
let job = null;
let marker = null;
let ready = false;  // whether the marker has loaded
let progress = null;  // {loaded, total} of the model's download

const t = (key, values) => fill(strings[key], values);
const megabytes = (bytes) => Math.round(bytes / 1e6);

function dropMarker() {
  marker?.close();
  marker = null;
  ready = false;
  progress = null;
}

function startMarker() {
  const started = createMarker({ settings, onProgress: (found) => { progress = found; drawStatus(); } });
  marker = started;
  started.ready.then(
    () => { if (marker === started) { ready = true; drawStatus(); } },
    () => { if (marker === started) dropMarker(); },  // the next attempt starts afresh
  );
}

/** Everything the page says about one essay, from the worker's numbers. Throws if they aren't numbers. */
function judge(found, odd, short) {
  const decision = decide(found.probs, settings, found.cut || odd || short);
  const scores = languageScores(found.language, settings.stretch);
  return { ...decision, cut: found.cut, wordsRead: found.wordsRead, odd, short, scores };
}

async function run(mine) {
  mine.stage = "working";
  draw();
  byId("status").scrollIntoView({ block: "nearest" });
  try {
    if (!marker) startMarker();
    // The text goes exactly as it stands: trimming it would change its tokens, and with them the mark.
    const found = await marker.mark(mine.text);
    if (job !== mine || !found) return;
    mine.outcome = judge(found, oddOrder(mine.text, settings.rules), countWords(mine.text) < SHORTEST);
    mine.stage = "done";
  } catch (error) {
    if (job !== mine) return;
    console.warn(error.message);
    dropMarker();
    mine.stage = "failed";
    mine.code = error.code === "load" ? "load" : "mark";
  }
  draw();
  byId("result").scrollIntoView({ block: mine.stage === "done" ? "start" : "nearest" });
}

function send() {
  const text = box.value;
  if (job?.stage === "working" && job.text === text) return;  // it is being marked already
  const mine = { text };
  job = mine;
  if (!text.trim()) mine.stage = "empty";  // before refusal(), which would call it "not English"
  else if ((mine.reason = refusal(text, settings.rules))) mine.stage = "refused";
  else if (typeof WebAssembly !== "object") mine.stage = "nowasm";
  else {
    run(mine);
    return;
  }
  draw();
  byId("result").scrollIntoView({ block: "nearest" });
}

function drawStatus() {
  const working = job?.stage === "working";
  byId("status").hidden = !working;
  if (!working) return;
  const downloading = !ready && progress;
  const key = ready ? "mark.marking" : downloading && progress.loaded < progress.total ? "mark.downloading"
    : "mark.starting";
  if (byId("status-text").textContent !== t(key)) {
    byId("status-text").textContent = t(key);
    say();
  }
  const bar = byId("bar");
  bar.setAttribute("aria-label", t(key));
  if (downloading) {
    bar.max = progress.total;
    bar.value = progress.loaded;
    byId("status-numbers").textContent = t("mark.progress",
      { loaded: megabytes(progress.loaded), total: megabytes(progress.total) });
  } else {
    bar.removeAttribute("value");  // moving, with no end in sight
    byId("status-numbers").textContent = speed ? t("mark.speed", { seconds: speed.median_s.toFixed(1) }) : "";
  }
}

/** A box for a result that isn't a mark: a title and some sentences. */
function notice(kind, title, lines, extra = []) {
  return el("div", { class: `notice ${kind}` }, [
    el("h2", {}, title), ...lines.map((line) => el("p", {}, line)), ...extra,
  ]);
}

function strip({ mark, low, high }) {
  return el("div", { class: "strip", "aria-hidden": "true" }, MARKS.map((value) => {
    const names = [value >= low && value <= high ? "in" : "", value === mark ? "shown" : ""].join(" ").trim();
    return el("span", { class: names }, String(value));
  }));
}

/** The label, the mark and its range: what to see first. */
function summary(outcome, text) {
  const { mark, low, high, handOver, cut, wordsRead, odd, short } = outcome;
  const why = [
    ...(cut ? [t("copy.cut", { n: wordsRead })] : []),
    ...(odd ? [t("mark.odd")] : []),
    ...(short ? [t("mark.short", { n: SHORTEST })] : []),
    ...(handOver && !cut && !odd && !short ? [t("mark.unsure")] : []),
  ];
  const example = examples.find((one) => one.text === text);
  return el("div", { class: `summary ${handOver ? "ask" : "second"}` }, [
    el("h2", { class: "label" }, t(handOver ? "copy.ask_teacher" : "copy.second_only")),
    el("p", { class: "mark" }, t("mark.out_of", { mark })),
    ...why.map((line) => el("p", { class: "why" }, line)),
    strip(outcome),
    el("p", { class: "range" }, t(low === high ? "mark.range_one" : "mark.range", { low, high })),
    ...(example ? [
      el("p", { class: "human" }, t("mark.human", { mark: example.mark })),
      el("p", { class: "note" }, t("mark.example_credit", { credit: example.credit })),
    ] : []),
  ]);
}

/**
 * The six skills as bands, then comments on the two lowest, and on the highest of the rest if it is stronger than both
 * and doesn't need work.
 */
function skills({ scores }) {
  const bands = scores.map((score) => band(score, settings.bands));
  const lowestFirst = SKILLS.map((_, i) => i).sort((a, b) => scores[a] - scores[b]);  // equal ones keep their order
  const weak = lowestFirst.slice(0, 2);
  const rest = SKILLS.map((_, i) => i).filter((i) => !weak.includes(i));
  const best = rest.reduce((found, i) => (scores[i] > scores[found] ? i : found));
  const strong = scores[best] > scores[weak[1]] && bands[best] > 0 ? [best] : [];
  const comment = (i) => el("div", { class: "comment" }, [
    el("h4", {}, `${t(`skill.${SKILLS[i]}`)} · ${t(`band.${bands[i]}`)}`),
    el("p", {}, comments.skills[SKILLS[i]][bands[i]][language]),
  ]);
  return [
    el("h2", {}, t("mark.skills")),
    el("p", { class: "note" }, t("mark.skills_note")),
    el("ul", { class: "skills" }, SKILLS.map((skill, i) => el("li", { "data-band": bands[i] }, [
      el("span", {}, t(`skill.${skill}`)),
      el("span", { class: "steps", "aria-hidden": "true" },
        [0, 1, 2, 3].map((step) => el("i", step <= bands[i] ? { class: "on" } : {}))),
      el("strong", {}, t(`band.${bands[i]}`)),
    ]))),
    el("h2", {}, t("mark.comments")),
    el("p", { class: "note" }, t("mark.comments_note")),
    el("h3", {}, t("mark.weak")), ...weak.map(comment),
    ...strong.flatMap((i) => [el("h3", {}, t("mark.strong")), comment(i)]),
  ];
}

function resultNodes() {
  const { stage, outcome } = job;
  if (stage === "empty") return [el("p", { class: "warn" }, t("mark.empty"))];
  if (stage === "nowasm") return [notice("problem", t("mark.failed_title"), [t("mark.no_wasm")])];
  if (stage === "refused") {
    const more = job.reason === "not_english" ? [t("mark.not_english_more")] : [];
    return [notice("refused", t("copy.refused"), [t(REASONS[job.reason]), ...more])];
  }
  if (stage === "failed") {
    const retry = el("button", { type: "button", id: "retry" }, t("mark.retry"));
    retry.addEventListener("click", () => {
      send();
      byId("mark").focus({ preventScroll: true });  // this button is gone
    });
    return [notice("problem", t("mark.failed_title"), [t(`mark.failed_${job.code}`)], [retry])];
  }
  if (stage !== "done") return [];
  return [
    summary(outcome, job.text),
    el("h2", {}, t("mark.meaning", { mark: outcome.mark })),
    el("p", {}, comments.marks[outcome.mark][language]),
    ...skills(outcome),
    el("h2", {}, t("mark.limits")),
    el("ul", { class: "limits" }, LIMITS.map((key) => el("li", {}, t(key)))),
    el("p", {}, [el("a", { href: `trust.html?lang=${language}` }, t("check.why_link"))]),
  ];
}

/** The buttons, drawn once for each language: a button that is drawn anew would lose the keyboard focus. */
function drawExamples() {
  byId("example-row").hidden = examples.length === 0;
  byId("examples").replaceChildren(...examples.map((example, i) => {
    const letter = String.fromCharCode(65 + i);  // figures would look like the marks
    const button = el("button", { type: "button", class: "toggle", "aria-label": t("mark.example_n", { n: letter }) },
      letter);
    button.addEventListener("click", () => {
      box.value = example.text;
      changed();
    });
    return button;
  }));
}

let voice;
/** What a screen reader hears, from one line that is always there: how far the marking is, then of a mark the label, the mark and the range only; any other message whole. */
function say() {
  const stage = job?.stage;
  const parts = stage === "working" ? [byId("status-text")]
    : byId("result").querySelectorAll(stage === "done" ? ".label, .mark, .range" : "h2, p");
  const stop = language === "zh" ? "。" : ". ";
  const words = [...parts].map((part) => part.textContent.replace(/[.。…]+$/, "") + stop).join("").trim();
  // Emptied first: a message that comes a second time would change nothing, and nothing would be heard.
  clearTimeout(voice);
  byId("said").textContent = "";
  voice = setTimeout(() => { byId("said").textContent = words; }, 100);
}

function draw() {
  for (const [i, button] of [...byId("examples").children].entries()) {
    button.setAttribute("aria-pressed", box.value === examples[i].text);
  }
  byId("result").dataset.stage = job?.stage ?? "";
  byId("result").replaceChildren(...(job ? resultNodes() : []));
  drawStatus();
  say();
}

/** The text in the box is another one now. A download goes on; its essay's result will not show. */
function changed() {
  job = null;
  draw();
}

/** What is downloaded and how long marking takes, said before the first click. */
function drawNote() {
  const note = [t("mark.download", {
    total: megabytes(speed?.first_visit_bytes ?? settings.model.bytes), model: megabytes(settings.model.bytes),
  })];
  if (speed) note.push(t("mark.speed", { seconds: speed.median_s.toFixed(1) }));
  byId("download-note").textContent = note.join(language === "zh" ? "" : " ");
}

const json = async (path) => {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`${response.status} for ${path}`);
  return response.json();
};

async function start() {
  let measured;
  [settings, comments, examples, measured] = await Promise.all([
    json("settings.json"),
    json("comments.json"),
    json("examples.json").catch(() => []),
    json("results/browser_speed.json").catch(() => null),
  ]);
  // The time measured for this very file, with the browser's window in view.
  speed = measured?.trained?.find((row) => row.headed && row.model_sha256 === settings.model.sha256);
  await startPage((texts, lang) => {
    strings = texts;
    language = lang;
    document.title = `${t("mark.title")} · ${t("site.name")}`;
    drawNote();
    drawExamples();
    draw();
  });
  byId("mark-form").addEventListener("submit", (event) => {
    event.preventDefault();
    send();
  });
  box.addEventListener("input", changed);
  byId("mark").disabled = false;
}

start().catch((error) => {
  const old = byId("old");
  if (old) old.textContent = "The page couldn't load. Please reload it. 未能載入網頁，請重新載入。";
  throw error;
});
