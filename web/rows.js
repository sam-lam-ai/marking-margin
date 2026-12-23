// Read the rows a school pastes from a spreadsheet: the teacher's mark, the AI's and, if given, an essay number and a
// group. A line that can't be read is named with a reason; only blank lines and the header are passed over.

const ROLES = ["id", "teacher", "ai", "group"];
// The words that name each column in a header: whole words in English, any part of the text in Chinese.
const NAMES = {
  teacher: [/\bteachers?\b/i, /老師|教師/],
  ai: [/\b(ai|machine)\b/i, /機器/],
  id: [/\b(id|essay|no)\b/i, /編號/],
  group: [/\b(group|class)\b/i, /組別|班別|班級/],
};
// A cell that is nothing but one of these names a line of totals or averages, not an essay.
const ENGLISH_LABEL = new RegExp("^(?:(?:class|overall|grand)\\s+)*(?:sub-?)?(?:totals?|sum|average|avg\\.?|mean|median|sd|"
  + "std\\.? ?dev\\.?|standard deviation|max(?:imum)?|min(?:imum)?|highest|lowest|full marks?|out of)"
  + "(?:\\s+(?:mark|score)s?)?$");
const CHINESE_LABEL = /^(?:全班|全級|本班|班|整體)?(?:總分|總計|合計|小計|平均分?|標準差|最高分?|最低分?|滿分)$/;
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

/** The summary label a cell consists of, in a plain form, or null. "Total 5A:" and "Average (30)" are labels too. */
function labelIn(cell) {
  const bare = cell
    .replace(/[(（][^)）]*[)）]/g, " ")
    .replace(/[A-Za-z0-9.\-]*\d[A-Za-z0-9.\-]*/g, " ") // words that hold a digit, such as a class
    .replace(/[:：]/g, " ")
    .replace(/\s+/g, " ")
    .trim()
    .toLowerCase();
  return ENGLISH_LABEL.test(bare) || CHINESE_LABEL.test(bare) ? bare : null;
}

/** For each label, the number of lines that hold it. */
function countLabels(table) {
  const counts = new Map();
  for (const { cells } of table) {
    for (const label of new Set(cells.map(labelIn))) counts.set(label, (counts.get(label) ?? 0) + 1);
  }
  return counts;
}

/**
 * Whether a line is labelled as a summary. With a number column, a line that has its own essay number is an essay.
 * Without one, a label on many lines is an ordinary value, such as a group called "Average".
 */
function isSummary({ cells }, position, table, idColumn, counts) {
  const id = idColumn === null ? "" : cells[idColumn] ?? "";
  if (id !== "" && labelIn(id) === null) return false;
  return cells.map(labelIn).some((label) => label !== null
    && (!ALSO_NAMES.includes(label) || position >= table.length - FOOT)
    && (idColumn !== null || counts.get(label) <= table.length * UNREAD_SHARE));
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

const inLineOrder = (problems) => problems.sort((a, b) => a.line - b.line);

/** The marks of some essays added up. */
const nothingAdded = () => ({ count: 0, teacher: 0, ai: 0 });

/** Whether both of a line's marks are the sums of at least `fewest` essays. A line of 0 and 0 is never a total. */
function isTotalOf(row, sums, fewest) {
  return sums.count >= fewest && Boolean(row.teacher || row.ai)
    && ["teacher", "ai"].every((key) => Math.abs(sums[key] - row[key]) < 1e-6);
}

function add(sums, row) {
  sums.count += 1;
  sums.teacher += row.teacher;
  sums.ai += row.ai;
}

/**
 * Totals without a label. A line is one when both its marks are the sums of all the essays above it (from the tenth line
 * on), or of at least ten essays since the last summary line, such as one class of a sheet with a subtotal under each.
 */
function withoutTotals(rows, problems, texts) {
  const essays = [];
  const found = [...problems];
  const labelled = problems.filter((problem) => problem.reason === "summary").map((problem) => problem.line);
  const all = nothingAdded();
  let section = nothingAdded();
  let passed = 0; // labelled summary lines above the line in hand
  for (const row of rows) {
    for (; passed < labelled.length && labelled[passed] < row.line; passed++) section = nothingAdded();
    if (isTotalOf(row, all, 9) || isTotalOf(row, section, 10)) {
      found.push({ line: row.line, text: texts.get(row.line), reason: "summary" });
      section = nothingAdded();
    } else {
      essays.push(row);
      add(all, row);
      add(section, row);
    }
  }
  return { rows: essays, problems: inLineOrder(found) };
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

/**
 * Leave out the lines with a mark outside the scale that the visitor typed: they are no essay's marks. An end that was
 * not typed is null and leaves nothing out.
 */
export function leaveOutsideScale(found, { lowest, highest }) {
  const inside = (mark) => (lowest === null || mark >= lowest) && (highest === null || mark <= highest);
  const rows = found.rows.filter((row) => inside(row.teacher) && inside(row.ai));
  const outside = found.rows.filter((row) => !rows.includes(row))
    .map(({ line }) => ({ line, text: found.texts.get(line), reason: "outside_scale" }));
  return { ...found, rows, problems: inLineOrder([...found.problems, ...outside]) };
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
  const read = [];
  const unread = [];
  table.forEach((entry, position) => {
    const { line, raw, cells } = entry;
    const why = isSummary(entry, position, table, chosen.id, counts)
      ? { reason: "summary" }
      : fault(cells, width, chosen, separator);
    if (why) unread.push({ line, text: raw, ...why });
    else {
      read.push({
        line,
        id: cells[chosen.id] ?? "",
        teacher: number(cells[chosen.teacher], separator),
        ai: number(cells[chosen.ai], separator),
        group: cells[chosen.group] ?? "",
      });
    }
  });
  const texts = new Map(table.map(({ line, raw }) => [line, raw]));
  const { rows, problems } = withoutTotals(read, unread, texts);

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
    texts,
  };
}
