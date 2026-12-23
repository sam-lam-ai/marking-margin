// Page 3: a school pastes its own marks next to its AI marker's and gets a verdict. Nothing leaves the browser.
import { el, fill, startPage } from "./app.js";
import { parseRows } from "./rows.js";
import { checkMarker } from "./stats.js";

const ROLES = ["id", "teacher", "ai", "group"];
const SIGNS = { few: "…", dont: "✕", second: "✓", unclear: "?" };
const SHOWN = 50; // unread lines listed, and group names spelt out, before "and more"

const byId = (id) => document.getElementById(id);

// What the visitor has done; the page is drawn again from this after every change and language switch.
let checked = null; // {text, columns: the visitor's choice or null, confirmed, example}
let strings;
let simulation; // eval/results/verdict_sim.json, or null if it couldn't be loaded

const t = (key, values) => fill(strings[key], values);

/** At most `places` decimals; `round` says which way, so that a figure never seems to meet a limit that it misses. */
function number(value, places = 2, round = Math.round) {
  const unit = 10 ** places;
  const rounded = Math.sign(value) * (round(Math.abs(value) * unit + (round === Math.ceil ? -1e-6 : 1e-6)) / unit);
  return String(rounded || 0);
}

const agreementText = (value) => number(value, 2, Math.floor);
const differenceText = (value) => number(value, 2, Math.ceil);
const percent = (share) => `${number(share * 100, 1)}%`;
const interval = (figure, text) => t("figures.interval", { low: text(figure.low), high: text(figure.high) });

function table(headings, rows) {
  return el("div", { class: "table-scroll" }, [el("table", {}, [
    el("thead", {}, [el("tr", {}, headings.map((heading) => el("th", { scope: "col" }, heading)))]),
    el("tbody", {}, rows.map((cells) => el("tr", {}, cells.map((cell) => el("td", {}, String(cell)))))),
  ])]);
}

function box(kind, sign, title, lines, extra = []) {
  return el("div", { class: `verdict ${kind}` }, [
    el("h2", {}, [el("span", { class: "sign", "aria-hidden": "true" }, sign), title]),
    ...lines.map(([text, name = ""]) => el("p", { class: name }, text)),
    ...extra,
  ]);
}

/** The scale the visitor set, or the smallest and largest marks found; also shows what is wrong with it. */
function scale(rows) {
  const marks = rows.flatMap((row) => [row.teacher, row.ai]);
  const found = { lowest: Math.min(...marks), highest: Math.max(...marks) };
  const set = {};
  for (const end of ["lowest", "highest"]) {
    byId(end).placeholder = String(found[end]);
    set[end] = byId(end).value === "" ? found[end] : Number(byId(end).value);
  }
  const typed = byId("lowest").value !== "" || byId("highest").value !== "";
  let warning = "";
  let used = set;
  if (typed && !(set.highest > set.lowest)) {
    warning = t("scale.wrong");
    used = found;
  } else if (found.lowest < set.lowest || found.highest > set.highest) warning = t("scale.outside");
  byId("scale-warning").textContent = warning;
  return used;
}

function drawRead(found) {
  const { rows, problems, columns } = found;
  byId("read").hidden = false;
  const header = columns.names.some((name) => name !== null);
  byId("read-count").textContent = t("read.count", { n: rows.length, bad: problems.length })
    + (header ? ` ${t("read.header")}` : "")
    + (checked.example ? ` ${t("check.example_note")}` : "");

  const listed = problems.slice(0, SHOWN).map((p) => [p.line, p.text.replaceAll("\t", "  |  "), t(`problem.${p.reason}`)]);
  byId("unread").replaceChildren(...(problems.length ? [
    el("h3", {}, t("read.unread_title")),
    table([t("read.line"), t("read.text"), t("read.why")], listed),
    ...(problems.length > SHOWN ? [el("p", {}, t("read.more", { n: problems.length - SHOWN }))] : []),
  ] : []));

  for (const role of ROLES) {
    const select = byId(`column-${role}`);
    const options = columns.names.map((name, i) =>
      el("option", { value: i }, name || t("columns.nth", { n: i + 1 })));
    select.replaceChildren(el("option", { value: "" }, t("columns.none")), ...options);
    select.value = columns[role] ?? "";
  }

  byId("preview").replaceChildren(...(rows.length ? [
    el("h3", {}, t("columns.preview")),
    table([t("read.line"), ...ROLES.map((role) => t(`columns.${role}`))],
      rows.slice(0, 5).map((row) => [row.line, ...ROLES.map((role) => row[role])])),
  ] : []));
}

function figureList(found) {
  const unknown = found.diff.value === null;
  const gap = number(Math.abs(found.meanGap));
  const direction = gap === "0" ? t("figures.level")
    : t(found.meanGap > 0 ? "figures.higher" : "figures.lower", { points: gap });
  const entries = [
    [t("figures.same"), [percent(found.same)]],
    [t("figures.close", { step: number(found.closeStep) }), [percent(found.close)]],
    [t("figures.agreement"), unknown ? [t("figures.unknown")]
      : [agreementText(found.qwk.value), interval(found.qwk, agreementText)]],
    [t("figures.direction"), unknown ? [direction, t("figures.unknown")]
      : [direction, t("figures.sd", { value: differenceText(found.diff.value) }),
        interval(found.diff, differenceText)]],
  ];
  return el("dl", { class: "figures" }, entries.map(([name, [first, ...more]]) => el("div", {}, [
    el("dt", {}, name), el("dd", {}, [el("strong", {}, first), ...more.map((text) => el("span", {}, text))]),
  ])));
}

function groupSection(groups) {
  if (!groups.length) return [];
  const judged = groups.filter((group) => group.diff !== null);
  const small = groups.filter((group) => group.n < 30).map((group) => `${group.name} (${group.n})`);
  const list = small.slice(0, SHOWN).join(", ")
    + (small.length > SHOWN ? ` ${t("groups.more", { n: small.length - SHOWN })}` : "");
  const finding = ({ diff, flagged }) => t(!flagged ? "groups.clear" : diff.value > 0 ? "groups.higher" : "groups.lower");
  return [
    el("h2", {}, t("groups.title")),
    el("p", {}, t("groups.intro")),
    ...(judged.length ? [
      table([t("groups.group"), t("groups.essays"), t("groups.difference"), t("groups.finding")],
        judged.map((group) => [group.name, group.n,
          `${differenceText(group.diff.value)} (${interval(group.diff, differenceText)})`, finding(group)])),
      el("p", { class: "note" }, t("groups.caution")),
    ] : []),
    ...(small.length ? [el("p", {}, t("groups.small", { list }))] : []),
  ];
}

function drawDetails(found) {
  const furthest = found.furthest.map((row) =>
    [row.id === "" ? t("furthest.line", { n: row.line }) : row.id, row.teacher, row.ai, number(row.gap)]);
  byId("details").replaceChildren(
    el("h2", {}, t("figures.title")),
    figureList(found),
    el("p", { class: "note" }, t("figures.agreement_help")),
    el("p", { class: "note" }, t("figures.sure", { n: found.n })),
    el("h2", {}, t("furthest.title")),
    ...(furthest.length ? [
      el("p", {}, t("furthest.intro")),
      table([t("furthest.essay"), t("furthest.teacher"), t("furthest.ai"), t("furthest.gap")], furthest),
    ] : [el("p", {}, t("furthest.none"))]),
    ...groupSection(found.groups),
  );
}

function drawVerdict(found, unread) {
  const flagged = found.groups.filter((group) => group.flagged).length;
  const lines = [
    ...found.reasons.map((reason) => [t(`reason.${reason}`), "reason"]),
    [t("result.from", { n: found.n })],
    ...(unread ? [[t("result.unread", { n: unread }), "warn"]] : []),
    ...(flagged ? [[t("result.groups_flagged", { n: flagged }), "warn"]] : []),
    ...(checked.example ? [[t("check.example_note"), "note"]] : []),
    [t("copy.every_result"), "copy"],
    [t("result.never"), "copy"],
  ];
  byId("verdict").replaceChildren(box(found.verdict, SIGNS[found.verdict], t(`verdict.${found.verdict}`), lines));
}

/** Show a box in place of a verdict, without any figures. */
function hold(title, text, extra = []) {
  byId("verdict").replaceChildren(box("unclear", "?", title, [[text]], extra));
  byId("details").replaceChildren();
}

function draw() {
  if (!checked) {
    byId("read").hidden = true;
    byId("verdict").replaceChildren();
    byId("details").replaceChildren();
    return;
  }
  const found = parseRows(checked.text, checked.columns);
  const { rows, problems, columns } = found;
  drawRead(found);
  byId("scale").hidden = !rows.length;
  const { doubt } = parseRows(checked.text).columns; // what had to be guessed before any choice of the visitor's
  if (columns.teacher !== null && columns.teacher === columns.ai) {
    hold(t("result.doubt_title"), t("result.same_column"));
  } else if (doubt && !checked.confirmed) {
    // Choosing another column doesn't lift the doubt; only saying that the table is right does.
    const confirm = el("button", { type: "button", id: "confirm" }, t("result.confirm"));
    confirm.addEventListener("click", () => {
      checked.confirmed = true;
      draw();
      showVerdict();
      byId("verdict").focus(); // the button that had the focus is gone
    });
    hold(t("result.doubt_title"), t(`result.doubt_${doubt}`), [confirm]);
  } else if (!rows.length) {
    hold(t("read.title"), t("result.none"));
  } else {
    const result = checkMarker(rows, scale(rows));
    drawVerdict(result, problems.length);
    drawDetails(result);
  }
}

function drawSimulation() {
  if (!simulation) {
    byId("simulation").replaceChildren(el("p", {}, t("rules.sim_missing")));
    return;
  }
  const { good, borderline, weak, too_high: tooHigh } = simulation.markers;
  const passedBadly = Math.max(...[weak, tooHigh].flatMap((m) => Object.values(m.sizes).map((size) => size.second)));
  const lines = [
    t("rules.sim_good_30", { share: percent(good.sizes[30].dont) }),
    t("rules.sim_good_100", { share: percent(good.sizes[100].second) }),
    t("rules.sim_bad", { share: percent(passedBadly) }),
    t("rules.sim_border", { share: percent(borderline.sizes[100].second) }),
  ];
  byId("simulation").replaceChildren(
    el("p", {}, t("rules.sim_intro", { schools: simulation.schools })),
    el("ul", {}, lines.map((line) => el("li", {}, line))),
    el("p", { class: "note" }, t("rules.sim_limit")),
  );
}

/** Bring the verdict to the top of the screen: it is the first thing to see. */
function showVerdict() {
  byId("verdict").scrollIntoView();
}

function check(example = false) {
  const text = byId("marks").value;
  byId("lowest").value = "";
  byId("highest").value = "";
  checked = text.trim() === "" ? null : { text, columns: null, confirmed: false, example };
  draw();
  if (checked) showVerdict();
}

byId("input-form").addEventListener("submit", (event) => {
  event.preventDefault();
  check();
});
// A verdict must never stand next to marks that it wasn't worked out from.
byId("marks").addEventListener("input", () => {
  if (!checked) return;
  checked = null;
  draw();
});
byId("example").addEventListener("click", async () => {
  const response = await fetch("example.tsv").catch(() => null);
  if (!response?.ok) {
    hold(t("check.example"), t("check.example_failed"));
    return;
  }
  byId("marks").value = await response.text();
  check(true);
});
for (const role of ROLES) {
  byId(`column-${role}`).addEventListener("change", () => {
    checked.columns = Object.fromEntries(ROLES.map((name) => {
      const value = byId(`column-${name}`).value;
      return [name, value === "" ? null : Number(value)];
    }));
    draw();
  });
}
for (const end of ["lowest", "highest"]) byId(end).addEventListener("change", draw);

const results = fetch("results/verdict_sim.json").then((response) => response.json()).catch(() => null);
results.then((found) => {
  simulation = found;
  startPage((texts) => {
    strings = texts;
    document.title = `${t("check.title")} · ${t("site.name")}`;
    drawSimulation();
    draw();
  });
});
