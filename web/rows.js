// Read the rows a school pastes from a spreadsheet: the teacher's mark, the AI's and, if given, an essay number and a
// group. A line that can't be read is named with a reason; only blank lines and the header are passed over.

const ROLES = ["id", "teacher", "ai", "group"];
// The words that name each column in a header: whole words in English, any part of the text in Chinese.
const NAMES = {
  teacher: [/\bteachers?\b/i, /老師|教師/],
  ai: [/\b(ai|machine)\b/i, /機器/],
  id: [/\b(id|essay|no|(student|candidate|script) number)\b/i, /編號|學號/],
  group: [/\b(group|class)\b/i, /組別|班別|班級/],
};
// A cell that is nothing but one of these words names a line of totals or averages. A word for the class or the school
// may stand in front, and "mark" or "score" behind.
const FRONT = ["class", "overall", "grand", "year", "form", "grade", "school", "group", "set"];
const FRONT_ZH = ["全班", "全級", "全校", "全組", "本班", "本組", "各班", "班", "整體"];
const englishLabel = (words) => new RegExp(`^(?:(?:${FRONT.join("|")}) )*(?:${words.join("|")})(?: (?:mark|score)s?)?$`);
const chineseLabel = (words) => new RegExp(`^(?:${FRONT_ZH.join("|")})?(?:${words.join("|")})$`);

// These can't mean anything else.
const COUNTED = ["students", "essays", "scripts", "papers", "candidates", "pupils", "entries"];
const ONLY_SUMMARY = [
  englishLabel(["totals?", "sub[- ]?totals?", "median", "variance", "s ?d", "st ?dev", "std ?dev", "st deviation",
    "std deviation", "standard dev", "standard deviation", "full marks?", "out of", "pass rate", "passes", "count",
    `(?:number|no) of (?:${COUNTED.join("|")})`]),
  chineseLabel(["總分", "總計", "合計", "小計", "中位數", "標準差", "滿分", "及格率", "及格人數", "應考人數", "考生人數",
    "學生人數", "人數", "篇數"]),
];
// These can also be a level, a remark or a name, so they name a summary only on a few lines without an essay number.
const MAYBE_SUMMARY = [
  englishLabel(["average", "avg", "ave", "mean", "highest", "lowest", "max(?:imum)?", "min(?:imum)?", "sum"]),
  chineseLabel(["平均", "平均分", "平均數", "平均分數", "最高", "最高分", "最高分數", "最低", "最低分", "最低分數"]),
];
// "Class A" and "A class" are one class by its letter.
const BY_LETTER = new RegExp(`\\b(${FRONT.join("|")}) [a-z]\\b|\\b[a-z] (class)\\b`);
const LABEL_SHARE = 0.1;
// These are also people's and groups' names, so they count only at the foot of a table.
const ALSO_NAMES = ["max", "min", "sum"];
const FOOT = 5;
// Above this share of unread lines, the rows that are left may not speak for the marker.
const UNREAD_SHARE = 0.1;

/** Tabs if there are any outside quotes, else semicolons, else commas. */
function separatorOf(text) {
  const unquoted = text.replace(/(^|[\t;,\n])[ ]*"(?:[^"\t]|"")*"(?=[\t;,\r\n]|$)/g, "$1");
  return ["\t", ";"].find((separator) => unquoted.includes(separator)) ?? ",";
}

/** The cells of one line. A cell in double quotes may hold the separator. */
function split(line, separator) {
  const cell = new RegExp(`[^\\S\\t]*"((?:[^"]|"")*)"[^\\S\\t]*(?=${separator}|$)|[^${separator}]*`, "y");
  const cells = [];
  for (let at = 0; at <= line.length; at = cell.lastIndex + 1) {
    cell.lastIndex = at;
    const [all, quoted] = cell.exec(line);
    cells.push((quoted === undefined ? all : quoted.replaceAll('""', '"')).trim());
  }
  return cells;
}

/**
 * The lines that hold something, as {line, raw, cells}. In tab text a quoted cell may hold line breaks, as Excel copies
 * them; the row then has the number of its first line.
 */
function linesOf(text, separator) {
  const BREAK = "\u0000";
  let joined = text.replace(/^\uFEFF/, "").replaceAll(BREAK, "").replace(/\r\n?/g, "\n");
  if (separator === "\t") {
    joined = joined.replace(/(^|[\t\n])("(?:[^"\t]|"")*")(?=[\t\n]|$)/g,
      (all, before, cell) => before + cell.replaceAll("\n", BREAK));
  }
  let next = 1;
  return joined.split("\n").map((piece) => {
    const line = next;
    next += piece.split(BREAK).length;
    const raw = piece.replaceAll(BREAK, " ");
    return { line, raw, cells: split(raw, separator) };
  }).filter(({ cells }) => used(cells) > 0);
}

/** "1,200" may be twelve hundred or one point two, so it is not read either way. */
const isThousands = (cell) => /^[+-]?\d+,\d{3}\s*[%％]?$/.test(cell);

/** "85%" is 85; "7,5" is 7.5 where the comma can't be the separator. null for anything that isn't a plain number. */
function number(cell, separator) {
  let text = cell.replace(/\s*[%％]$/, "");
  if (separator !== ",") text = text.replace(/^([+-]?\d+),(\d{1,2}|\d{4,})$/, "$1.$2");
  if (!/^[+-]?(\d+(\.\d*)?|\.\d+)$/.test(text)) return null;
  const value = Number(text);
  return Number.isFinite(value) ? value : null;
}

/** Whether a cell looks like a mark, readable or not: a line with one is not a header. */
const looksNumeric = (cell, separator) => number(cell, separator) !== null || isThousands(cell);

/** How many cells a line has once the empty ones at its end are left off. */
function used(cells) {
  let length = cells.length;
  while (length > 0 && cells[length - 1] === "") length -= 1;
  return length;
}

/** The most common number of cells; of two equally common ones, the smaller. */
function usualWidth(table) {
  const counts = new Map();
  for (const { cells } of table) counts.set(cells.length, (counts.get(cells.length) ?? 0) + 1);
  return [...counts].sort((a, b) => b[1] - a[1] || a[0] - b[0])[0]?.[0] ?? 0;
}

/** Which column holds what, from the header's names, else from the number of columns. `sure` is false for a guess. */
function findColumns(header, width) {
  const places = width < 3 ? { teacher: 0, ai: 1 } : { id: 0, teacher: 1, ai: 2, group: 3 };
  const byPlace = (role, taken) => (places[role] < width && !taken.includes(places[role]) ? places[role] : null);
  const columns = { id: null, teacher: null, ai: null, group: null };
  let sure = header ? true : width <= 4;
  if (header) {
    for (const role of ["teacher", "ai", "id", "group"]) {
      const named = header.flatMap((name, i) =>
        (!Object.values(columns).includes(i) && NAMES[role].some((pattern) => pattern.test(name)) ? [i] : []));
      columns[role] = named[0] ?? null;
      if ((role === "teacher" || role === "ai") && named.length !== 1) sure = false;
    }
  }
  // A header that names neither or only one of the marks leaves the rest to their places.
  for (const role of header && sure ? [] : ["teacher", "ai", "id", "group"]) {
    columns[role] ??= byPlace(role, Object.values(columns));
  }
  return { columns, sure };
}

/**
 * The summary label a cell consists of, as {word, only}, or null; `only` if it can't mean anything else. "Total 5A:",
 * "Class A average" and "甲班總分" are labels too, and so is "Total 總分": English and Chinese, each a label.
 */
function labelIn(cell) {
  const word = cell.toLowerCase()
    .replace(/[(（][^)）]*[)）]/g, " ")
    .replace(/[a-z0-9.\-]*\d[a-z0-9.\-]*/g, " ") // words that hold a digit, such as a class
    .replace(/\./g, "")
    .replace(/[:：/\s]+/g, " ")
    .replace(BY_LETTER, "$1$2")
    .replace(/(^| )[a-z甲乙丙丁戊] ?班/, "$1班")
    .trim();
  const chinese = (word.match(/[一-鿿]+/g) ?? []).join("");
  const english = word.replace(/[一-鿿]+/g, " ").replace(/ +/g, " ").trim();
  const parts = [english, chinese].filter(Boolean);
  const isOne = (patterns) => (part) => patterns.some((pattern) => pattern.test(part));
  if (!parts.length || !parts.every(isOne([...ONLY_SUMMARY, ...MAYBE_SUMMARY]))) return null;
  return { word, only: parts.some(isOne(ONLY_SUMMARY)) };
}

/** For each label, the number of lines that hold it. */
function countLabels(table) {
  const counts = new Map();
  for (const { cells } of table) {
    for (const word of new Set(cells.map((cell) => labelIn(cell)?.word))) counts.set(word, (counts.get(word) ?? 0) + 1);
  }
  return counts;
}

/**
 * Whether a line is labelled as a summary. A word such as "Average" may be an ordinary value, such as a group's name:
 * it isn't one on a line with its own essay number, or when many lines hold it.
 */
function isSummary({ cells }, position, table, idColumn, counts) {
  const labels = cells.map(labelIn).filter(Boolean);
  if (labels.some((label) => label.only)) return true;
  const id = idColumn === null ? "" : cells[idColumn] ?? "";
  if (id !== "" && !labelIn(id)) return false;
  return labels.some(({ word }) => counts.get(word) <= table.length * LABEL_SHARE
    && (!ALSO_NAMES.includes(word) || position >= table.length - FOOT));
}

/** Why a line that should be an essay can't be read ({reason}, and the cell where the words need it), or null. */
function fault(cells, width, columns, separator) {
  if (used(cells) > width) return { reason: "extra_cells" };
  for (const role of ["teacher", "ai"]) {
    const cell = cells[columns[role]] ?? "";
    if (cell === "") return { reason: `no_${role}` };
    if (isThousands(cell)) return { reason: "thousands", cell };
    if (number(cell, separator) === null) return { reason: `${role}_not_number` };
  }
  return null;
}

/** Whether an essay number turns up twice; with `alsoGroup`, only twice in the same group counts. */
function repeats(rows, alsoGroup) {
  const keys = rows.filter((row) => row.id !== "").map((row) => (alsoGroup ? `${row.id}\n${row.group}` : row.id));
  return new Set(keys).size < keys.length;
}

/**
 * The unread and all the lines, when more than a tenth were not read; else null. Summary lines don't count: they are no
 * essays.
 */
export function tooManyUnread({ rows, problems }) {
  const unread = problems.filter((problem) => problem.reason !== "summary").length;
  const all = rows.length + unread;
  return unread > all * UNREAD_SHARE ? { unread, all } : null;
}

/** Leave out the lines with a mark outside the scale that the visitor typed: they are no essay's marks. */
export function leaveOutsideScale(found, { lowest, highest }) {
  const inside = (mark) => mark >= lowest && mark <= highest;
  const rows = found.rows.filter((row) => inside(row.teacher) && inside(row.ai));
  const outside = found.rows.filter((row) => !rows.includes(row))
    .map(({ line }) => ({ line, text: found.texts.get(line), reason: "outside_scale" }));
  return { ...found, rows, problems: [...found.problems, ...outside].sort((a, b) => a.line - b.line) };
}

/**
 * The pasted text as rows, plus the lines that could not be read.
 * `columns` in the answer says which column was taken for what. Its `doubt` is what the visitor has to confirm: "names"
 * or "repeats" (a guess at the columns), "twice" (essays that seem pasted twice) or "unread" (many lines not read).
 * Pass columns ({id, teacher, ai, group}: places from 0, or null) to choose them; then nothing about them is a guess.
 */
export function parseRows(text, columns = null) {
  const separator = separatorOf(text);
  let table = linesOf(text, separator);
  const header = table.length && !table[0].cells.some((cell) => looksNumeric(cell, separator)) ? table[0].cells : null;
  if (header) table = table.slice(1);
  const width = header ? header.length : usualWidth(table);
  const found = findColumns(header, header ? used(header) : width);
  const chosen = columns ?? found.columns;

  const counts = countLabels(table);
  const rows = [];
  const problems = [];
  table.forEach((entry, position) => {
    const { line, raw, cells } = entry;
    // Half of a quoted cell that runs over two lines must not be read as marks.
    const cut = separator !== "\t" && raw.split('"').length % 2 === 0;
    const why = cut ? { reason: "quotes" }
      : isSummary(entry, position, table, chosen.id, counts) ? { reason: "summary" }
        : fault(cells, width, chosen, separator);
    if (why) problems.push({ line, text: raw, ...why });
    else {
      rows.push({
        line,
        id: cells[chosen.id] ?? "",
        teacher: number(cells[chosen.teacher], separator),
        ai: number(cells[chosen.ai], separator),
        group: cells[chosen.group] ?? "",
      });
    }
  });

  // Essay numbers that repeat usually aren't essay numbers: marks with decimal commas look like this, for one.
  let guess = null;
  if (!columns) {
    const lastIsNumbers = width === 4 && rows.some((row) => number(row.group, separator) !== null);
    if (!found.sure) guess = "names";
    else if (!header && repeats(rows, false)) guess = "repeats";
    else if (!header && lastIsNumbers) guess = "names"; // a second marker looks just like a numbered class
  }
  const twice = header !== null && repeats(rows, true);
  const doubt = guess ?? (twice ? "twice" : tooManyUnread({ rows, problems }) && "unread") ?? null;
  const names = Array.from({ length: width }, (_, i) => header?.[i] || null);
  return {
    rows,
    problems,
    columns: { ...Object.fromEntries(ROLES.map((role) => [role, chosen[role]])), names, doubt },
    twice,
    texts: new Map(table.map(({ line, raw }) => [line, raw])),
  };
}
