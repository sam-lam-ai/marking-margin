// The charts' geometry: points, intervals and lines land where the scale says.
import assert from "node:assert/strict";
import { test } from "node:test";

import { forestChart, lineChart, scale, show } from "../../web/charts.js";

/** Every node of a chart's tree with this class. */
function find(node, name) {
  const own = (node.attrs.class ?? "").split(" ").includes(name) ? [node] : [];
  return own.concat((node.children ?? []).flatMap((child) => typeof child === "string" ? [] : find(child, name)));
}
const close = (actual, wanted) => assert.ok(Math.abs(actual - wanted) < 0.01, `${actual} is not ${wanted}`);

test("a scale is a straight line between its ends", () => {
  const at = scale([0.5, 0.7], [200, 0]);
  close(at(0.5), 200);
  close(at(0.6), 100);
  close(at(0.7), 0);
});

test("a line chart puts each point and interval at its value", () => {
  const chart = lineChart({
    labels: ["20", "50", "100"], domain: [0.5, 0.7], ticks: [0.5, 0.6, 0.7], format: String, xTitle: "x",
    series: [
      { name: "a", values: [0.5, 0.6, 0.7], low: [0.5, 0.55, 0.65], high: [0.55, 0.65, 0.7] },
      { name: "b", values: [0.6, 0.6, 0.6] },
    ],
  });
  const lines = find(chart, "tick-line").map((line) => Number(line.attrs.y1));
  const points = find(chart, "dot").filter((node) => node.tag === "circle");
  assert.equal(points.length, 3);
  close(Number(points[0].attrs.cy), lines[0]);   // 0.5 on the 0.5 line
  close(Number(points[1].attrs.cy), lines[1]);
  close(Number(points[2].attrs.cy), lines[2]);
  close(Number(points[1].attrs.cx) - Number(points[0].attrs.cx), Number(points[2].attrs.cx) - Number(points[1].attrs.cx));
  const whiskers = find(chart, "whisker");
  assert.equal(whiskers.length, 3);              // only the series that has intervals
  close(Number(whiskers[1].attrs.y1), lines[0] + (lines[1] - lines[0]) * 0.5);    // 0.55
  close(Number(whiskers[1].attrs.y2), lines[0] + (lines[1] - lines[0]) * 1.5);    // 0.65
  assert.equal(find(chart, "dot").filter((node) => node.tag === "rect").length, 3); // another shape, not colour alone
  assert.deepEqual(find(chart, "name").map((node) => node.children[0]), ["a", "b"]);
});

test("a group chart draws the limits and marks the groups beyond them", () => {
  const chart = forestChart({
    limit: 0.1, format: (value) => value.toFixed(2), over: "over",
    rows: [{ header: "Gender" }, { label: "A", value: 0.05, low: 0, high: 0.1, over: false },
      { label: "B", value: -0.15, low: -0.2, high: -0.1, over: true }],
  });
  const zero = Number(find(chart, "zero")[0].attrs.x1);
  const [left, right] = [...new Set(find(chart, "limit").map((line) => Number(line.attrs.x1)))].sort((a, b) => a - b);
  close(zero - left, right - zero);
  const perUnit = (right - zero) / 0.1;
  const [a, b] = find(chart, "point");
  close(Number(a.attrs["data-x"]), zero + 0.05 * perUnit);
  close(Number(b.attrs["data-x"]), zero - 0.15 * perUnit);
  const [first, second] = find(chart, "whisker");
  close(Number(first.attrs.x1), zero);
  close(Number(first.attrs.x2), right);
  close(Number(second.attrs.x1), zero - 0.2 * perUnit);
  assert.ok(left > zero - 0.2 * perUnit && Number(second.attrs.x1) >= 0, "the widest interval is inside");
  assert.equal(a.tag, "circle");
  assert.equal(b.tag, "path");                   // over the limit: another shape
  // The figure comes first and the limit that it breaks is named, so that neither passes for the other.
  assert.equal(find(chart, "value")[1].children[0], "-0.15 ✕ over 0.10");
  // The lines of zero and the limits stand beside the intervals, never across the line that holds a group's name.
  const names = find(chart, "name").map((name) => Number(name.attrs.y));
  for (const line of [...find(chart, "limit"), ...find(chart, "zero")]) {
    for (const y of names) assert.ok(Number(line.attrs.y1) >= y + 3 || Number(line.attrs.y2) <= y - 10, `across ${y}`);
  }
});

test("a figure never looks as if it meets a bar that it misses", () => {
  assert.equal(show(0.1046, 2, { bar: 0.1, met: false, atMost: true }), "0.105");
  assert.equal(show(0.6961, 2, { bar: 0.7, met: false }), "0.696");
  assert.equal(show(0.1, 2, { bar: 0.1, met: true, atMost: true }), "0.10");
  assert.equal(show(0.8133, 2, { bar: 0.78, met: true }), "0.81");
  assert.equal(show(-0.000249, 2, { bar: 0.01, met: true, atMost: true }), "-0.0002");
  assert.equal(show(0, 2), "0.00");
  assert.equal(show(-0.000001, 2), "0.0000");
});
