// Page 3: a school pastes its own marks next to its AI marker's and gets a verdict. Nothing leaves the browser.
import { el, fill, startPage } from "./app.js";
import { leaveOutsideScale, parseRows, tooManyUnread } from "./rows.js";
import { checkMarker } from "./stats.js";

const ROLES = ["id", "teacher", "ai", "group"];
const SIGNS = { few: "…", dont: "✕", second: "✓", unclear: "?" };
const SHOWN = 50; // unread lines listed, and small groups named, before "and more"
const NAMED = 5; // flagged groups named in the verdict box

const byId = (id) => document.getElementById(id);

// What the visitor has done; the page is drawn again from this after every change and language switch.
// {text, example, columns: the visitor's choice or null, and what has been agreed to: confirmed (the columns),
// different (no essay pasted twice), goneOn (the number of unread lines to go on without)}
let checked = null;
let strings;
let language;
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

const marksOf = (rows) => rows.flatMap((row) => [row.teacher, row.ai]);

/** The ends of the scale that the visitor typed (null: not typed), and both null when they can't be right. */
function typedScale(rows) {
  const marks = marksOf(rows);
  const found = { lowest: Math.min(...marks), highest: Math.max(...marks) };
  const typed = {};
  for (const end of ["lowest", "highest"]) {
    byId(end).placeholder = rows.length ? String(found[end]) : "";
    typed[end] = byId(end).value === "" ? null : Number(byId(end).value);
  }
  const wrong = (typed.lowest !== null || typed.highest !== null)
    && !((typed.highest ?? found.highest) > (typed.lowest ?? found.lowest));
  byId("scale-warning").textContent = wrong ? t("scale.wrong") : "";
  return wrong ? { lowest: null, highest: null } : typed;
}

/** The scale for the figures: what was typed, else the smallest and largest marks. */
function scale(rows, typed) {
  const marks = marksOf(rows);
  return { lowest: typed.lowest ?? Math.min(...marks), highest: typed.highest ?? Math.max(...marks) };
}

const reasonText = ({ reason, cell }) => t(`problem.${reason}`, cell === undefined ? {}
  : { cell, whole: cell.replace(",", ""), decimal: Number.parseFloat(cell.replace(",", ".")) });

/** Sentences one after another; Chinese ones need no space between them. */
const sentences = (parts) => parts.join(language === "zh" ? "" : " ");

function drawRead(found) {
  const { rows, problems, columns } = found;
  byId("read").hidden = false;
  const header = columns.names.some((name) => name !== null);
  byId("read-count").textContent = sentences([
    t("read.count", { n: rows.length, bad: problems.length }),
    ...(header ? [t("read.header")] : []),
    ...(checked.example ? [t("check.example_note")] : []),
  ]);

  const listed = problems.slice(0, SHOWN).map((p) => [p.line, p.text.replaceAll("\t", "  |  "), reasonText(p)]);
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
  const judged = groups.filter((group) => group.diff !== null);
  const small = groups.filter((group) => group.n < 30).map((group) => `${group.name} (${group.n})`);
  const list = small.slice(0, SHOWN).join(", ")
    + (small.length > SHOWN ? ` ${t("groups.more", { n: small.length - SHOWN })}` : "");
  const finding = ({ diff, flagged }) => t(!flagged ? "groups.clear" : diff.value > 0 ? "groups.higher" : "groups.lower");
  if (!judged.length && !small.length) return [];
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

/** The first few names, then how many more. */
function nameList(names) {
  const more = names.length > NAMED ? ` ${t("groups.more", { n: names.length - NAMED })}` : "";
  return names.slice(0, NAMED).join(t("list.separator")) + more;
}

function drawVerdict(found, unread, blanks) {
  const flagged = found.groups.filter((group) => group.flagged).map((group) => group.name);
  const lines = [
    ...found.reasons.map((reason) => [t(`reason.${reason}`), "reason"]),
    [t("result.from", { n: found.n })],
    ...(unread ? [[t("result.unread", { n: unread }), "warn"]] : []),
    ...(flagged.length ? [[t("result.groups_flagged", { names: nameList(flagged) }), "warn"]] : []),
    // Only pointed out: 0 is an ordinary mark on many scales.
    ...(blanks && found.verdict !== "few" ? [[t("result.blanks", { n: blanks }), "warn"]] : []),
    ...(checked.example ? [[t("check.example_note"), "note"]] : []),
    [t("copy.every_result"), "copy"],
    [t("result.never"), "copy"],
  ];
  byId("verdict").replaceChildren(box(found.verdict, SIGNS[found.verdict], t(`verdict.${found.verdict}`), lines));
}

/** Show a box in place of a verdict, without any figures. */
function hold(title, text) {
  byId("verdict").replaceChildren(box("unclear", "?", title, [[text]]));
  byId("details").replaceChildren();
}

/** Hold the verdict until the visitor presses the button, which stands below the table in question. */
function ask(place, title, text, label, agree) {
  hold(title, text);
  const button = el("button", { type: "button", id: "confirm" }, label);
  button.addEventListener("click", () => {
    agree();
    draw();
    showVerdict();
    byId("verdict").focus(); // the button that had the focus is gone
  });
  byId(place).replaceChildren(button);
}

/** The verdict and the figures, or the first thing that the visitor has to settle before them. */
function drawResult(found, typed) {
  const { rows, problems, columns, twice } = found;
  const guess = parseRows(checked.text).columns.doubt; // what had to be guessed before any choice of the visitor's
  const unread = tooManyUnread(found);
  if (columns.teacher !== null && columns.teacher === columns.ai) {
    hold(t("result.doubt_title"), t("result.same_column"));
  } else if ((guess === "names" || guess === "repeats") && !checked.confirmed) {
    // Choosing another column doesn't lift the doubt; only saying that the table is right does.
    ask("ask-table", t("result.doubt_title"), t(`result.doubt_${guess}`), t("result.confirm"),
      () => { checked.confirmed = true; });
  } else if (twice && !checked.different) {
    ask("ask-table", t("result.twice_title"), t("result.doubt_twice"), t("result.different"),
      () => { checked.different = true; });
  } else if (unread && unread.unread > checked.goneOn) {
    ask("ask-lines", t("result.unread_title"), t("result.doubt_unread", unread), t("result.go_on"),
      () => { checked.goneOn = unread.unread; });
  } else if (!rows.length) {
    hold(t("read.title"), t("result.none"));
  } else {
    const result = checkMarker(rows, scale(rows, typed));
    drawVerdict(result, problems.length, rows.filter((row) => row.teacher === 0 && row.ai === 0).length);
    drawDetails(result);
  }
}

function draw() {
  byId("ask-lines").replaceChildren();
  byId("ask-table").replaceChildren();
  if (!checked) {
    byId("read").hidden = true;
    byId("verdict").replaceChildren();
    byId("details").replaceChildren();
    return;
  }
  const parsed = parseRows(checked.text, checked.columns);
  byId("scale").hidden = !parsed.rows.length;
  const typed = typedScale(parsed.rows);
  const found = leaveOutsideScale(parsed, typed);
  if (found.rows.length < parsed.rows.length) byId("scale-warning").textContent = t("scale.outside");
  drawRead(found);
  drawResult(found, typed);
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
    t("rules.sim_bad", { share: `${number(passedBadly * 100, 1, Math.ceil)}%` }), // rounded up, after "at most"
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

/** Read the marks in the box. The same marks again keep what the visitor has chosen and agreed to. */
function check(example = false) {
  const text = byId("marks").value;
  if (checked?.text !== text) {
    byId("lowest").value = "";
    byId("highest").value = "";
    checked = text.trim() === "" ? null
      : { text, example, columns: null, confirmed: false, different: false, goneOn: 0 };
  }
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
  checked = null; // the example starts afresh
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
  startPage((texts, lang) => {
    strings = texts;
    language = lang;
    document.title = `${t("check.title")} · ${t("site.name")}`;
    drawSimulation();
    draw();
  });
});
