// web/rows.js: rows pasted from a real spreadsheet are read, or the line that can't be read is named.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

import { leaveOutsideScale, parseRows, tooManyUnread } from "../../web/rows.js";
import { checkMarker } from "../../web/stats.js";

const marks = (text, columns) => parseRows(text, columns).rows.map((r) => [r.teacher, r.ai]);
const chosen = ({ id, teacher, ai, group }) => [id, teacher, ai, group];

test("tab, semicolon and comma", () => {
  for (const sep of ["\t", ";", ","]) {
    const found = parseRows(["1", "5", "4"].join(sep) + "\n" + ["2", "3", "3"].join(sep));
    assert.deepEqual(found.rows, [
      { line: 1, id: "1", teacher: 5, ai: 4, group: "" },
      { line: 2, id: "2", teacher: 3, ai: 3, group: "" },
    ], JSON.stringify(sep));
    assert.deepEqual(found.problems, []);
  }
});

test("without a header: two, three and four columns", () => {
  assert.deepEqual(chosen(parseRows("5\t4").columns), [null, 0, 1, null]);
  assert.deepEqual(chosen(parseRows("1\t5\t4").columns), [0, 1, 2, null]);
  const four = parseRows("1\t5\t4\tRed class");
  assert.deepEqual(chosen(four.columns), [0, 1, 2, 3]);
  assert.equal(four.rows[0].group, "Red class");
});

test("headers in English and Chinese, in any order", () => {
  const english = parseRows("Class\tAI score\tTeacher mark\tEssay no.\nA\t4\t5\t17");
  assert.deepEqual(english.rows, [{ line: 2, id: "17", teacher: 5, ai: 4, group: "A" }]);
  assert.equal(english.columns.doubt, null);
  assert.deepEqual(english.columns.names, ["Class", "AI score", "Teacher mark", "Essay no."]);
  for (const header of ["班別,機器評分,老師分數,編號", "組別,AI 評分,教師,編號"]) {
    const found = parseRows(`${header}\n甲,4,5,17`);
    assert.deepEqual(found.rows, [{ line: 2, id: "17", teacher: 5, ai: 4, group: "甲" }], header);
    assert.equal(found.columns.doubt, null);
  }
  assert.deepEqual(marks("machine;teacher\n4;5"), [[5, 4]]);
});

test("a header that doesn't name both marks is put to the visitor", () => {
  for (const header of ["Mr Chan\tGemini", "Student\tTeacher\tChatGPT", "Teacher 1\tTeacher 2\tAI"]) {
    assert.equal(parseRows(`${header}\n1\t2\t3`).columns.doubt, "names", header);
  }
});

test("the visitor's choice of columns wins", () => {
  const found = parseRows("1\t5\t4", { id: null, teacher: 2, ai: 1, group: 0 });
  assert.deepEqual(found.rows, [{ line: 1, id: "", teacher: 4, ai: 5, group: "1" }]);
  assert.equal(found.columns.doubt, null);
});

test("blank lines, Windows line ends and a byte-order mark keep the line numbers", () => {
  const found = parseRows("﻿teacher,ai\r\n\r\n5,4\r\n   \r\n,\r\n3,x\r\n");
  assert.deepEqual(found.rows, [{ line: 3, id: "", teacher: 5, ai: 4, group: "" }]);
  assert.deepEqual(found.problems, [{ line: 6, text: "3,x", reason: "ai_not_number" }]);
});

test("85% is 85, and 7,5 is 7.5 between tabs or semicolons", () => {
  assert.deepEqual(marks("85%\t70 %"), [[85, 70]]);
  assert.deepEqual(marks("7,5\t6"), [[7.5, 6]]);
  assert.deepEqual(marks("7,5;6,25"), [[7.5, 6.25]]);
  assert.deepEqual(marks("\" 5 \",\"4\""), [[5, 4]]);
});

test("only finite numbers are handed over", () => {
  for (const bad of ["B+", "7/10", "1e999", "0x1A", "Infinity", "NaN", "-", "1.2.3", "9".repeat(400)]) {
    const found = parseRows(`teacher\tai\n4\t4\n${bad}\t3`);
    assert.equal(found.rows.length, 1, bad);
    assert.deepEqual(found.problems, [{ line: 3, text: `${bad}\t3`, reason: "teacher_not_number" }]);
  }
});

test("a line without a mark is named, and the others are kept", () => {
  const found = parseRows("1\t5\t4\n2\t\t3\n3\t4\t\n4\n5\t2\t2");
  assert.deepEqual(found.rows.map((r) => r.line), [1, 5]);
  assert.deepEqual(found.problems.map((p) => [p.line, p.reason]), [[2, "no_teacher"], [3, "no_ai"], [4, "no_teacher"]]);
  assert.equal(found.problems[0].text, "2\t\t3");
});

test("a quoted comma does not move the columns", () => {
  const found = parseRows("id,name,teacher,ai\n1,\"Set 1, \"\"red\"\"\",5,4");
  assert.deepEqual(found.rows, [{ line: 2, id: "1", teacher: 5, ai: 4, group: "" }]);
});

test("decimal commas in comma text are never read without a word", () => {
  // Under a header the extra cells show.
  const headed = parseRows("teacher,ai\n7,5,6,5\n7,6");
  assert.deepEqual(headed.problems, [{ line: 2, text: "7,5,6,5", reason: "extra_cells" }]);
  // Without one, four cells look like number, teacher, AI and group: the repeating "numbers" give it away.
  assert.equal(parseRows("7,5,6,5\n7,5,7\n7,5,8,5").columns.doubt, "repeats");
  // Mostly whole numbers: the longer lines are named.
  assert.deepEqual(parseRows("7,6\n5,4\n7,5,6").problems.map((p) => p.line), [3]);
});

test("trailing empty cells are not extra cells", () => {
  assert.deepEqual(parseRows("teacher,ai\n5,4,,\n3,3").problems, []);
  assert.deepEqual(parseRows("1,5,4,\n2,3,3,B").rows.map((r) => r.group), ["", "B"]);
});

test("2,000 rows", () => {
  const text = Array.from({ length: 2000 }, (_, i) => `${i + 1}\t${1 + (i % 6)}\t${1 + ((i + 1) % 6)}`).join("\n");
  const found = parseRows(text);
  assert.equal(found.rows.length, 2000);
  assert.deepEqual(found.problems, []);
  assert.equal(found.columns.doubt, null);
});

test("nothing to read", () => {
  assert.deepEqual(parseRows("").rows, []);
  assert.deepEqual(parseRows("\n\n").problems, []);
  assert.deepEqual(parseRows("teacher\tai").rows, []);
});

test("a quoted cell doesn't swallow the empty cell before it", () => {
  const found = parseRows("id\tteacher\tai\tclass\n1\t\t\"4\"\t5");
  assert.deepEqual(found.rows, []);
  assert.deepEqual(found.problems.map((p) => p.reason), ["no_teacher"]);
});

// Fix round 1: summary lines, second markers, remarks and the rest of the review.

const why = (text) => parseRows(text).problems.map((p) => [p.line, p.reason]);
const essays = (n, line) => Array.from({ length: n }, (_, i) => line(i + 1)).join("\n");
const numbered = (n) => essays(n, (i) => `${i}\t${1 + (i % 6)}\t${1 + (i % 6)}`);

test("a line labelled as a total or average is not an essay", () => {
  const labels = ["Total", "Totals:", "Sum", "Average", "avg.", "Mean", "Median", "SD", "Max", "Min", "Highest",
    "Lowest mark", "Full marks", "Out of 6", "Class average", "Overall average", "Grand total", "Total (30)", "Total 5A",
    "5A average", "Average marks:", "總分", "合計", "小計", "平均", "平均分：", "標準差", "最高分", "最低分", "滿分",
    "5A 班平均", "全班平均分"];
  for (const label of labels) {
    for (const line of [`${label}\t90\t95`, `\t90\t95\t${label}`]) {
      const found = parseRows(`id\tteacher\tai\tremark\n${numbered(20)}\n${line}`);
      assert.equal(found.rows.length, 20, line);
      assert.deepEqual(found.problems.map((p) => p.reason), ["summary"], line);
    }
  }
});

test("a remark next to an essay number doesn't make it a summary", () => {
  for (const remark of ["Average", "Total", "Highest", "平均"]) {
    const found = parseRows(`id\tteacher\tai\tremark\n${numbered(20)}\n21\t4\t4\t${remark}`);
    assert.deepEqual([found.rows.length, found.problems], [21, []], remark);
  }
  for (const remark of ["Average work", "Total rewrite", "Highest praise", "Meaningful", "平均水平"]) {
    assert.deepEqual(parseRows(`teacher\tai\tremark\n4\t4\t${remark}\n5\t5\t`).problems, [], remark);
  }
});

test("without a number column, a common label is an ordinary value", () => {
  const text = `teacher\tai\tgroup\n${essays(20, (i) => `4\t4\t${i % 2 ? "Average" : "Top"}`)}`;
  assert.deepEqual([parseRows(text).rows.length, parseRows(text).problems], [20, []]);
});

test("Max, Min and Sum are names too, except near the end", () => {
  const text = `teacher\tai\tgroup\n4\t4\tMax\n${essays(20, () => "4\t4\tA")}\n90\t95\tSum`;
  assert.deepEqual(why(text), [[23, "summary"]]);
});

test("unlabelled sums are found from the tenth line on", () => {
  const nine = essays(9, () => "4\t3");
  assert.deepEqual(why(`teacher\tai\n${nine}\n36\t27`), [[11, "summary"]]);
  assert.deepEqual(why(`teacher\tai\n${essays(8, () => "4\t3")}\n32\t24`), []);
  assert.deepEqual(why(`teacher\tai\n${nine}\n36\t28`), []);
  assert.deepEqual(why(`teacher\tai\n${essays(12, () => "0\t0")}`), []);
});

test("a marker that marks too high gets the same verdict with and without its total", () => {
  const list = Array.from({ length: 100 }, (_, i) => [1 + (i % 6), 1 + (i % 6) + (i % 2)]);
  const body = `id\tteacher\tai\n${list.map(([t, a], i) => `${i + 1}\t${t}\t${a}`).join("\n")}`;
  const sum = (k) => list.reduce((total, pair) => total + pair[k], 0);
  const judge = (text) => checkMarker(parseRows(text).rows, { lowest: 1, highest: 7 }).verdict;
  assert.equal(judge(body), "dont");
  for (const label of ["Total", ""]) assert.equal(judge(`${body}\n${label}\t${sum(0)}\t${sum(1)}`), "dont", label);
});

test("a typed scale leaves out the lines outside it", () => {
  const found = parseRows("teacher\tai\n4\t4\n55\t4\n1\t0\n5\t6");
  const narrowed = leaveOutsideScale(found, { lowest: 1, highest: 6 });
  assert.deepEqual(narrowed.rows.map((r) => r.line), [2, 5]);
  assert.deepEqual(narrowed.problems, [
    { line: 3, text: "55\t4", reason: "outside_scale" }, { line: 4, text: "1\t0", reason: "outside_scale" }]);
  assert.deepEqual(leaveOutsideScale(found, { lowest: null, highest: 6 }).rows.map((r) => r.line), [2, 4, 5]);
  assert.deepEqual(leaveOutsideScale(found, { lowest: null, highest: null }).rows, found.rows);
});

test("four columns without a header, the last in numbers, are a question", () => {
  const two = essays(40, (i) => `${i}\t4\t4\t5`);
  assert.equal(parseRows(two).columns.doubt, "names");
  assert.equal(parseRows(essays(40, (i) => `${i}\t4\t4\tB`)).columns.doubt, null);
});

test("remarks in a column without a heading cost no line", () => {
  const found = parseRows("id\tteacher\tai\t\n1\t5\t2\tfar off\n2\t4\t4\t");
  assert.deepEqual([found.rows.length, found.problems, found.columns.doubt], [2, [], null]);
  assert.deepEqual(found.columns.names, ["id", "teacher", "ai", null]);
  // Empty cells after unnamed marks don't count as columns to guess among.
  assert.deepEqual(chosen(parseRows("Mr Chan\tGemini\t\n5\t4\t").columns), [null, 0, 1, null]);
});

test("the same essays twice under a header are a question", () => {
  const rows = essays(15, (i) => `${i}\t4\t4\tA`);
  assert.equal(parseRows(`id\tteacher\tai\tclass\n${rows}\n${rows}`).columns.doubt, "twice");
  assert.equal(parseRows(`id\tteacher\tai\tclass\n${rows}\n${rows.replaceAll("A", "B")}`).columns.doubt, null);
  assert.equal(parseRows(`id\tteacher\tai\tclass\n${rows}\n${rows}`, { id: 0, teacher: 1, ai: 2, group: 3 }).twice, true);
});

test("1,200 is not read as 1.2", () => {
  for (const sep of ["\t", ";"]) {
    const found = parseRows(`teacher${sep}ai\n1,200${sep}990\n7,5${sep}6,25`);
    assert.deepEqual(found.problems, [{ line: 2, text: `1,200${sep}990`, reason: "thousands", cell: "1,200" }]);
    assert.deepEqual([found.rows[0].teacher, found.rows[0].ai], [7.5, 6.25]);
  }
  // A first line of thousands is data, not a header.
  assert.deepEqual(why("1,200\t1,250\n5\t4"), [[1, "thousands"]]);
});

test("a line break inside a quoted cell keeps the row together", () => {
  const found = parseRows('id\tremark\t"Teacher\'s\nmark"\tAI\tgap\n1\tfine\t5\t4\t1\n2\t"weak\nvery weak"\t6\t2\t4\n3\tok\t3\t3\t0');
  assert.deepEqual(found.problems, []);
  assert.deepEqual(found.rows.map((r) => [r.line, r.id, r.teacher, r.ai]), [[3, "1", 5, 4], [4, "2", 6, 2], [6, "3", 3, 3]]);
});

test("a quote that never closes swallows nothing", () => {
  const found = parseRows('id\tteacher\tai\tremark\n1\t5\t4\t"stray\n2\t3\t3\tok\n3\t2\t2\t"end"');
  assert.deepEqual(found.rows.map((r) => r.line), [2, 3, 4]);
});

test("more than a tenth of the lines unread is a question", () => {
  const text = (good, bad) => `teacher\tai\n${essays(good, () => "4\t4")}\n${essays(bad, () => "4\terror")}`;
  assert.equal(parseRows(text(90, 10)).columns.doubt, null);
  assert.equal(parseRows(text(89, 11)).columns.doubt, "unread");
  assert.deepEqual(tooManyUnread(parseRows(text(60, 40))), { unread: 40, all: 100 });
  assert.equal(tooManyUnread(parseRows(`id\tteacher\tai\n${numbered(20)}\n\t9\t9\nTotal\t4\t4\nAverage\t4\t4`)), null);
});

test("a separator inside quotes doesn't pick the separator", () => {
  const found = parseRows('teacher,ai,class\n5,4,"A; set 1"\n3,3,"B; set 2"');
  assert.deepEqual(found.problems, []);
  assert.deepEqual(found.rows.map((r) => r.group), ["A; set 1", "B; set 2"]);
});

test("班級 names the group", () => {
  assert.equal(parseRows("老師\tAI\t班級\n5\t4\t甲").rows[0].group, "甲");
});

test("no findLastIndex, which older browsers lack", () => {
  assert.doesNotMatch(readFileSync(new URL("../../web/rows.js", import.meta.url), "utf8"), /findLast/);
});

// Two classes of a "too high" marker, a subtotal under each and a grand total at the end.
function twoClasses(labels = ["", "", ""]) {
  const marks = (first) => Array.from({ length: 30 }, (_, i) => [1 + ((first + i) % 6), 1 + ((first + i) % 6) + (i % 2)]);
  const classes = [marks(0), marks(3)];
  const line = (label, list) => `${label}\t${list.reduce((s, m) => s + m[0], 0)}\t${list.reduce((s, m) => s + m[1], 0)}`;
  const essaysOf = (list, first) => list.map(([t, a], i) => `${first + i}\t${t}\t${a}`);
  const plain = ["id\tteacher\tai", ...essaysOf(classes[0], 1), ...essaysOf(classes[1], 31)].join("\n");
  const totalled = ["id\tteacher\tai", ...essaysOf(classes[0], 1), line(labels[0], classes[0]),
    ...essaysOf(classes[1], 31), line(labels[1], classes[1]), line(labels[2], classes.flat())].join("\n");
  return { plain, totalled };
}

test("subtotals by class and a grand total don't change the verdict", () => {
  const judge = (text) => checkMarker(parseRows(text).rows, { lowest: 1, highest: 7 }).verdict;
  for (const labels of [["", "", ""], ["Total", "", ""], ["", "Total", "Grand total"]]) {
    const { plain, totalled } = twoClasses(labels);
    assert.equal(judge(plain), "dont");
    assert.equal(judge(totalled), "dont", labels.join("/"));
    assert.deepEqual(why(totalled), [[32, "summary"], [63, "summary"], [64, "summary"]], labels.join("/"));
  }
});

test("a subtotal needs ten essays since the last summary line", () => {
  const block = (n, mark) => essays(n, () => `${mark}\t${mark}`);
  const sheet = (n) => `teacher\tai\n${block(12, 4)}\nTotal\t48\t48\n${block(n, 3)}\n${3 * n}\t${3 * n}`;
  assert.deepEqual(why(sheet(10)), [[14, "summary"], [25, "summary"]]);
  assert.deepEqual(why(sheet(9)), [[14, "summary"]]);
});
