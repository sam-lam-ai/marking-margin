// Page 3: a school pastes its own marks next to its AI marker's and gets a verdict. Nothing leaves the browser.
import { el, fill, startPage } from "./app.js";
import { essayLines, leaveOutsideScale, parseRows, tooManyUnread } from "./rows.js";
import { checkMarker } from "./stats.js";

const ROLES = ["id", "teacher", "ai", "group"];
const SIGNS = { few: "…", dont: "✕", second: "✓", unclear: "?" };
const SHOWN = 50; // unread lines listed, and small groups named, before "and more"
const NAMED = 5; // flagged groups named in the verdict box

const byId = (id) => document.getElementById(id);

// What the visitor has done; the page is drawn again from this after every change and language switch.
// {text, example, columns: the visitor's choice or null, and what has been agreed to: confirmed (the columns),
// goneOn (go on without the unread lines)}
let checked = null;
let edited = null; // what was in "checked" before the marks were changed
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

// What the pasted text can't show and the visitor knows: the possible marks and the number of marked essays.
const FIELDS = ["lowest", "highest", "essays"];

/** The three numbers as the visitor typed them, or null while one is missing or they can't be right. */
function typedNumbers() {
  if (FIELDS.some((id) => byId(id).value === "")) return null; // an empty field would otherwise be read as 0
  const [lowest, highest, essays] = FIELDS.map((id) => Number(byId(id).value));
  return highest > lowest && Number.isInteger(essays) && essays > 0 ? { lowest, highest, essays } : null;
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

  // The first five lines, a line of dots, and the last five, because the foot of a sheet is at its end.
  const all = rows.map((row) => [row.line, ...ROLES.map((role) => row[role])]);
  const shown = all.length > 10 ? [...all.slice(0, 5), ["…", "", "", "", ""], ...all.slice(-5)] : all;
  const headings = [t("read.line"), ...ROLES.map((role) => t(`columns.${role}`))];
  byId("preview").replaceChildren(...(rows.length ? [el("h3", {}, t("columns.preview")), table(headings, shown)] : []));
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
function drawResult(found, numbers) {
  const { rows, problems, columns } = found;
  const guess = parseRows(checked.text).columns.doubt; // as read before any choice of the visitor's
  const lines = essayLines(found);
  const unread = tooManyUnread(found);
  if (columns.teacher !== null && columns.teacher === columns.ai) {
    hold(t("result.doubt_title"), t("result.same_column"));
  } else if (guess && !checked.confirmed) {
    // Choosing another column doesn't lift the doubt; only saying that the table is right does.
    ask("ask-table", t("result.doubt_title"), t(`result.doubt_${guess}`), t("result.confirm"),
      () => { checked.confirmed = true; });
  } else if (lines !== numbers.essays) {
    // No button: only other marks or another number settle this.
    const key = lines > numbers.essays ? "result.total_more" : "result.total_fewer";
    hold(t("result.total_title"), t(key, { n: numbers.essays, lines }));
  } else if (unread && !checked.goneOn) {
    ask("ask-lines", t("result.unread_title"), t("result.doubt_unread", unread), t("result.go_on"),
      () => { checked.goneOn = true; });
  } else if (!rows.length) {
    hold(t("read.title"), t("result.none"));
  } else {
    const result = checkMarker(rows, numbers);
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
  const numbers = typedNumbers();
  const found = numbers ? leaveOutsideScale(parsed, numbers) : parsed;
  drawRead(found);
  // Without the three numbers no line can count as an essay, so they are asked for before anything else.
  const all = FIELDS.every((id) => byId(id).value !== "");
  if (numbers) drawResult(found, numbers);
  else hold(t("result.scale_title"), t(all ? "result.scale_wrong" : "result.scale_text"));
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

/** Send the visitor to the first of the three numbers that is empty or wrong, with its box in sight. */
function showNumbers() {
  byId("scale").scrollIntoView();
  const [lowest, highest, essays] = FIELDS.map(byId);
  let field = [lowest, highest, essays].find(({ value }) => value === ""); // the first empty one, if there is one
  // With none empty, one is wrong: the highest mark if it isn't above the lowest, else the number of essays.
  if (!field) field = Number(highest.value) > Number(lowest.value) ? essays : highest;
  field.focus({ preventScroll: true });
}

/** The first line with something in it: the headings, if the marks have any. */
const firstLine = (marks) => marks.split("\n").find((line) => line.replace(/[,;\s]/g, "") !== "");

/**
 * Read the marks in the box. The same marks again keep all that the visitor has chosen and agreed to. After an edit the
 * columns stay as they were left, as long as the first line is the same; another first line means another table. Nothing
 * chosen for the example's marks is carried over: its headings are common ones.
 */
function check(example = false) {
  const text = byId("marks").value;
  if (checked?.text !== text) {
    const sameTable = edited !== null && !edited.example && firstLine(edited.text) === firstLine(text);
    const { columns, confirmed } = sameTable ? edited : { columns: null, confirmed: false };
    checked = text.trim() === "" ? null : { text, example, columns, confirmed, goneOn: false };
  }
  draw();
  if (!checked) return;
  if (typedNumbers()) showVerdict();
  else showNumbers();
}

byId("input-form").addEventListener("submit", (event) => {
  event.preventDefault();
  check();
});
// A verdict must never stand next to marks that it wasn't worked out from.
byId("marks").addEventListener("input", () => {
  // A number that the example filled in must not stay for other marks.
  for (const field of FIELDS.map(byId)) {
    if (field.dataset.example) field.value = "";
    delete field.dataset.example;
  }
  if (!checked) return;
  edited = checked;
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
  // Its three numbers are marked as the example's, so that they go with the first change of its marks.
  for (const [id, given] of [["lowest", "1"], ["highest", "6"], ["essays", "100"]]) {
    byId(id).value = given;
    byId(id).dataset.example = "yes";
  }
  checked = null; // the example starts afresh
  edited = null;
  check(true);
});
for (const role of ROLES) {
  byId(`column-${role}`).addEventListener("change", () => {
    checked.columns = Object.fromEntries(ROLES.map((name) => {
      const value = byId(`column-${name}`).value;
      return [name, value === "" ? null : Number(value)];
    }));
    checked.goneOn = false; // other columns, other lines: what was agreed to no longer holds
    draw();
  });
}
for (const id of FIELDS) {
  // While a number is being typed, the verdict that was worked out with the old one is already gone.
  byId(id).addEventListener("input", () => {
    delete byId(id).dataset.example; // the visitor's own figure now
    for (const part of ["verdict", "details", "ask-lines", "ask-table"]) byId(part).replaceChildren();
  });
  byId(id).addEventListener("change", () => {
    if (checked) checked.goneOn = false;
    draw();
  });
}

const results = fetch("results/verdict_sim.json").then((response) => response.json()).catch(() => null);
results.then((found) => {
  simulation = found;
  startPage((texts, lang) => {
    strings = texts;
    language = lang;
    document.title = `${t("check.title")} · ${t("site.name")}`;
    drawSimulation();
    draw();
  }).then(() => {
    for (const id of ["run", "example"]) byId(id).disabled = false;  // pressed earlier, they would leave the page dead
  });
});
