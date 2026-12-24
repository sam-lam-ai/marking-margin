// web/rows.js: rows pasted from a real spreadsheet are read, or the line that can't be read is named.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

import { essayLines, leaveOutsideScale, parseRows, tooManyUnread } from "../../web/rows.js";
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
  for (const remark of ["Average", "Highest", "平均"]) {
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

test("Max, Min and Sum count wherever they stand, like the other words that can also be a name", () => {
  const found = `teacher\tai\tremark\n80\t82\tMax\n35\t33\tMin\n99\t99\tSum\n${essays(30, () => "4\t4\t")}`;
  assert.deepEqual(why(found), [[2, "summary"], [3, "summary"], [4, "summary"]]);
});

test("a typed scale leaves out the lines outside it", () => {
  const found = parseRows("teacher\tai\n4\t4\n55\t4\n1\t0\n5\t6");
  const narrowed = leaveOutsideScale(found, { lowest: 1, highest: 6 });
  assert.deepEqual(narrowed.rows.map((r) => r.line), [2, 5]);
  assert.deepEqual(narrowed.problems, [
    { line: 3, text: "55\t4", reason: "outside_scale" }, { line: 4, text: "1\t0", reason: "outside_scale" }]);
});

test("a sum without a label is left out by the scale, and no line is judged by sums", () => {
  const text = `id\tteacher\tai\n${numbered(40)}\n\t136\t136`;
  assert.equal(parseRows(text).rows.length, 41);
  const found = leaveOutsideScale(parseRows(text), { lowest: 1, highest: 6 });
  assert.deepEqual([found.rows.length, found.problems], [40, [{ line: 42, text: "\t136\t136", reason: "outside_scale" }]]);
  // Yes/no marks add up to each other all the time.
  const yesNo = `teacher\tai\n${essays(12, () => "0\t1")}\n${essays(12, () => "1\t1")}\n${essays(12, () => "1\t1")}`;
  assert.deepEqual([parseRows(yesNo).rows.length, parseRows(yesNo).problems], [36, []]);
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

// Fix round 3: the lines taken for essays are held against the visitor's own count.

test("lines taken for essays: the lines read and the unread ones, without summaries and lines outside the scale", () => {
  const text = `id\tteacher\tai\n${numbered(20)}\n21\tabsent\t4\n22\t\t\n\t55\t55\nTotal\t4\t4`;
  const found = leaveOutsideScale(parseRows(text), { lowest: 1, highest: 6 });
  assert.deepEqual(found.problems.map((p) => p.reason), ["teacher_not_number",
    "no_teacher", "outside_scale", "summary"]);
  assert.equal(essayLines(found), 22);
});

test("marks pasted twice double the lines, and nothing else is asked", () => {
  const rows = essays(15, (i) => `${i}\t4\t4\tA`);
  const found = parseRows(`id\tteacher\tai\tclass\n${rows}\n${rows}`);
  assert.deepEqual([found.columns.doubt, essayLines(found)], [null, 30]);
});

test("lines outside the scale count towards the tenth of unread lines, and keep their place in the list", () => {
  const text = `teacher\tai\n${essays(8, () => "4\t4")}\n44\t4\n4\terror\n44\t4`;
  const found = leaveOutsideScale(parseRows(text), { lowest: 1, highest: 6 });
  assert.deepEqual(tooManyUnread(found), { unread: 3, all: 11 });
  assert.deepEqual(found.problems.map((p) => p.line), [10, 11, 12]);
});

test("a word that can also be a name is a summary on a tenth of the lines, and on no more", () => {
  const text = (plain, labelled) => `teacher\tai\tremark\n${essays(plain, () => "4\t4\t")}\n${essays(labelled, () => "4\t4\tAverage")}`;
  assert.equal(parseRows(text(20, 2)).rows.length, 20); // 2 of 22
  assert.equal(parseRows(text(18, 3)).rows.length, 21); // 3 of 21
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
  assert.equal(tooManyUnread(parseRows(text(90, 10))), null);
  assert.deepEqual(tooManyUnread(parseRows(text(89, 11))), { unread: 11, all: 100 });
  assert.equal(parseRows(text(89, 11)).columns.doubt, null); // it is no doubt about the columns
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

// Fix round 2: two kinds of labels.

test("a word that can only be a summary names one, on any line and on any number of lines", () => {
  const labels = ["Total", "Subtotal", "Sub-total", "Sub total", "Grand total", "Median", "SD", "S.D.", "S. D.", "Std. Dev.",
    "Standard deviation", "Full marks", "Full mark", "Out of 6", "Pass rate", "Passes", "Number of students",
    "No. of students", "Count", "總分", "總計", "合計", "小計", "中位數", "標準差", "滿分", "及格率", "及格人數", "人數", "學生人數",
    "全班總分", "本班及格人數", "Class total", "Total score"];
  for (const label of labels) {
    // With its own number in the number column, and on far more than a tenth of the lines.
    const text = `id\tteacher\tai\tremark\n${numbered(20)}\n${essays(10, (i) => `${20 + i}\t4\t4\t${label}`)}`;
    assert.deepEqual(why(text), Array.from({ length: 10 }, (_, i) => [22 + i, "summary"]), label);
  }
  const blocks = essays(15, (b) => `${essays(8, (i) => `P${b}-${i}\t4\t4`)}\nTotal\t32\t32`);
  assert.equal(parseRows(`Student\tTeacher\tAI\n${blocks}`).rows.length, 120);
});

test("a word that can be a level or a name counts only when it is rare and the line has no number", () => {
  const groups = (id) => `No.\tTeacher\tAI\tAbility\n${essays(120, (i) => `${id(i)}\t4\t4\t${i % 3 ? "Top" : "Average"}`)}`;
  // A number column that is there but empty, or filled, costs no line.
  for (const id of [() => "", (i) => i]) assert.deepEqual(parseRows(groups(id)).problems, []);
  for (const label of ["Average", "avg", "Mean", "Highest", "Lowest", "平均", "平均分", "最高", "最高分", "最低", "最低分"]) {
    // Rare and without a number: a summary, whether or not there is a number column.
    for (const text of [`id\tteacher\tai\n${numbered(20)}\n\t4\t4\t${label}`,
      `teacher\tai\tremark\n${essays(20, () => "4\t4\t")}\n4\t4\t${label}`]) {
      assert.deepEqual(why(text).map(([, reason]) => reason), ["summary"], label);
    }
  }
});

test("a label may have a class letter, dots, or both languages", () => {
  const labels = ["Class A total", "Class A average", "A class total", "甲班總分", "甲班平均", "A 班總分", "A班平均分", "Max.", "Min.",
    "Total 總分", "總分 Total", "總分Total", "Total/總分", "總分 / Total", "5A Total 總分", "平均分 Average", "Average 平均",
    "Class total 全班總分"];
  for (const label of labels) {
    assert.deepEqual(why(`id\tteacher\tai\n${numbered(20)}\n${label}\t4\t4`), [[22, "summary"]], label);
  }
  for (const word of ["Total rewrite 總分", "Plan B", "甲班"]) {
    assert.deepEqual(why(`id\tteacher\tai\n${numbered(20)}\n${word}\t4\t4`), [], word);
  }
});

test("summary lines don't count towards the tenth of unread lines", () => {
  const text = `id\tteacher\tai\n${numbered(20)}\n${essays(5, () => "Total\t4\t4")}`;
  assert.equal(tooManyUnread(parseRows(text)), null);
});

test("an odd number of quotes in comma or semicolon text leaves the line unread", () => {
  for (const sep of [",", ";"]) {
    const found = parseRows(['No.', 'Remark', 'Teacher', 'AI'].join(sep) + "\n" + ["1", "ok", "5", "5"].join(sep) + "\n"
      + ["2", '"too harsh'].join(sep) + "\n" + ['see page 2"', "6", "2", "4"].join(sep));
    assert.deepEqual(found.rows.map((r) => r.line), [2], sep);
    assert.deepEqual(found.problems.map((p) => [p.line, p.reason]), [[3, "quotes"], [4, "quotes"]]);
    assert.equal(essayLines(found), 3, sep); // both halves count, so the total shows that a cell was cut
  }
  // In tab text a lone quote is an ordinary character.
  assert.equal(parseRows('teacher\tai\tremark\n5\t4\t5" ruler').rows.length, 1);
});

test("more names for the column of essay numbers", () => {
  for (const name of ["Student number", "Candidate number", "Script number", "Student no", "Candidate ID", "學號"]) {
    assert.equal(parseRows(`Teacher\tAI\t${name}\n5\t4\t17`).rows[0].id, "17", name);
  }
  assert.equal(parseRows("Teacher\tAI\tNumber of words\n5\t4\t17").columns.id, null);
});

test("more ways to write a standard deviation, a head count or an average", () => {
  const counted = ["students", "essays", "scripts", "papers", "candidates", "pupils", "entries"];
  const only = ["Stdev", "STDEV", "Std Dev", "St Dev", "St. dev.", "Std. deviation", "St. Deviation", "Standard dev", "Variance",
    ...counted.map((word) => `Number of ${word}`), ...counted.map((word) => `No. of ${word}`), "應考人數", "考生人數", "篇數"];
  for (const label of only) {
    // A label that can only be a summary counts even next to an essay number.
    assert.deepEqual(why(`id\tteacher\tai\tremark\n${numbered(20)}\n21\t4\t4\t${label}`), [[22, "summary"]], label);
  }
  const front = ["Year", "Form", "Grade", "School", "Group", "Set"].flatMap((word) => [`${word} average`, `${word} total`]);
  const maybe = ["Ave", "Ave.", "平均數", "平均分數", "最高分數", "最低分數", "Group B total", "全校平均", "全組平均", "本組平均", "各班平均"];
  for (const label of [...front, ...maybe]) {
    assert.deepEqual(why(`id\tteacher\tai\n${numbered(20)}\n${label}\t4\t4`), [[22, "summary"]], label);
  }
  for (const label of ["Ave", "平均數", "平均分數", "最高分數", "最低分數"]) {
    assert.deepEqual(why(`id\tteacher\tai\tremark\n${numbered(20)}\n21\t4\t4\t${label}`), [], label);
  }
});

test("a group called after its year or form is not a summary", () => {
  for (const group of ["Grade 8", "Form 3", "Year 10", "Set B", "School", "全校"]) {
    const found = parseRows(`teacher\tai\tgroup\n4\t4\t${group}\n${essays(20, () => "4\t4\tA")}`);
    assert.deepEqual([found.rows.length, found.problems, found.rows[0].group], [21, [], group], group);
  }
});

// Fix round 4: more names for the column of groups.

test("Form, Set, Gender, Sex, 班 and 性別 name the group, as whole words", () => {
  for (const name of ["Form", "Set", "Gender", "Sex", "班", "性別"]) {
    assert.equal(parseRows(`Teacher\tAI\t${name}\n5\t4\tA`).rows[0].group, "A", name);
  }
  // 班號 is a pupil's number in the class, and 班主任 the class teacher.
  for (const name of ["Performance", "Dataset", "Essex", "班號", "班主任"]) {
    assert.equal(parseRows(`Teacher\tAI\t${name}\n5\t4\tA`).columns.group, null, name);
  }
});
