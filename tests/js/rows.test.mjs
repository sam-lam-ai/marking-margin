// web/rows.js: rows pasted from a real spreadsheet are read, or the line that can't be read is named.
import assert from "node:assert/strict";
import { test } from "node:test";

import { parseRows } from "../../web/rows.js";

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
