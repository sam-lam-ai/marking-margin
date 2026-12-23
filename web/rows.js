// Read the rows a school pastes from a spreadsheet: the teacher's mark, the AI's and, if given, an essay number and a
// group. A line that can't be read is named with a reason; only blank lines and the header are passed over.

const ROLES = ["id", "teacher", "ai", "group"];
// The words that name each column in a header: whole words in English, any part of the text in Chinese.
const NAMES = {
  teacher: [/\bteachers?\b/i, /老師|教師/],
  ai: [/\b(ai|machine)\b/i, /機器/],
  id: [/\b(id|essay|no)\b/i, /編號/],
  group: [/\b(group|class)\b/i, /組別|班別/],
};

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

/** "85%" is 85; "7,5" is 7.5 where the comma can't be the separator. null for anything that isn't a plain number. */
function number(cell, separator) {
  let text = cell.replace(/\s*[%％]$/, "");
  if (separator !== ",") text = text.replace(/^([+-]?\d+),(\d+)$/, "$1.$2");
  if (!/^[+-]?(\d+(\.\d*)?|\.\d+)$/.test(text)) return null;
  const value = Number(text);
  return Number.isFinite(value) ? value : null;
}

/** How many cells a line has once the empty ones at its end are left off. */
const used = (cells) => cells.findLastIndex((cell) => cell !== "") + 1;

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

/** Why a line can't be read, or null. */
function fault(cells, width, columns, separator) {
  if (used(cells) > width) return "extra_cells";
  for (const role of ["teacher", "ai"]) {
    const cell = cells[columns[role]] ?? "";
    if (cell === "") return `no_${role}`;
    if (number(cell, separator) === null) return `${role}_not_number`;
  }
  return null;
}

/**
 * The pasted text as rows, plus the lines that could not be read.
 * `columns` in the answer says which column was taken for what; its `doubt` is "names" or "repeats" when that was a
 * guess the visitor has to confirm. Pass columns ({id, teacher, ai, group}: places from 0, or null) to choose them.
 */
export function parseRows(text, columns = null) {
  const separator = text.includes("\t") ? "\t" : text.includes(";") ? ";" : ",";
  const lines = text.replace(/^\uFEFF/, "").split(/\r\n|\r|\n/);
  let table = lines.map((raw, i) => ({ line: i + 1, raw, cells: split(raw, separator) }))
    .filter(({ cells }) => used(cells) > 0);
  const header = table.length && table[0].cells.every((cell) => number(cell, separator) === null)
    ? table[0].cells.slice(0, used(table[0].cells))
    : null;
  if (header) table = table.slice(1);
  const width = header ? header.length : usualWidth(table);
  const found = findColumns(header, width);
  const chosen = columns ?? found.columns;

  const rows = [];
  const problems = [];
  for (const { line, raw, cells } of table) {
    const reason = fault(cells, width, chosen, separator);
    if (reason) problems.push({ line, text: raw, reason });
    else {
      rows.push({
        line,
        id: cells[chosen.id] ?? "",
        teacher: number(cells[chosen.teacher], separator),
        ai: number(cells[chosen.ai], separator),
        group: cells[chosen.group] ?? "",
      });
    }
  }

  let doubt = null;
  if (!columns) {
    // Essay numbers that repeat usually aren't essay numbers: marks with decimal commas look like this, for one.
    const ids = rows.map((row) => row.id).filter((id) => id !== "");
    if (!found.sure) doubt = "names";
    else if (!header && new Set(ids).size < ids.length) doubt = "repeats";
  }
  const names = Array.from({ length: width }, (_, i) => header?.[i] ?? null);
  return { rows, problems, columns: { ...Object.fromEntries(ROLES.map((r) => [r, chosen[r]])), names, doubt } };
}
