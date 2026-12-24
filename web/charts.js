// The charts of the results page, and how its figures are written. A chart is built as a plain tree
// {tag, attrs, children}, so that Node can test where things land; draw() turns the tree into SVG. Colours come from the
// style sheet through the class names.

/**
 * The figure to `places` decimals, with more of them when rounding would hide what it says: a small figure that would
 * read as zero, or a missed bar that would look met. As eval/report.py.
 */
export function show(value, places, { bar, met, atMost = false } = {}) {
  const rounded = () => Number(value.toFixed(places));
  while (places < 4 && value && !rounded()) places += 1;
  if (bar !== undefined) {
    const looksMet = () => (atMost ? Math.abs(rounded()) <= bar : rounded() >= bar);
    while (places < 6 && looksMet() !== met) places += 1;
  }
  const text = value.toFixed(places);
  return Number(text) === 0 ? text.replace("-", "") : text;
}

/** A straight line that takes the values from..to to the positions start..end. */
export const scale = ([from, to], [start, end]) => (value) => start + (value - from) / (to - from) * (end - start);

const node = (tag, attrs = {}, children = []) => ({ tag, attrs, children: [children].flat() });
const line = (x1, y1, x2, y2, name) => node("line", { x1, y1, x2, y2, class: name });
const text = (x, y, name, content, anchor = "start") => node("text", { x, y, class: name, "text-anchor": anchor }, content);
const WIDTH = 340; // about the width of a phone's screen, so that the letters keep their size there

/** A circle for the first series and a square for the second, so that colour isn't the only difference. */
function marker(series, x, y, title, kind = "dot") {
  const attrs = { class: `${kind} s${series + 1}` };
  const shape = series === 0 ? node("circle", { ...attrs, cx: x, cy: y, r: 5 })
    : node("rect", { ...attrs, x: x - 4.5, y: y - 4.5, width: 9, height: 9 });
  shape.children = [node("title", {}, title)];
  return shape;
}

/**
 * Lines over evenly spaced places. series: [{name, values, low?, high?}]; labels name the places, domain gives the ends
 * of the value axis and ticks the values that get a grid line. Two series get a legend.
 */
export function lineChart({ labels, series, domain, ticks, format, xTitle }) {
  const top = series.length > 1 ? 28 : 10;
  const [left, right, height] = [44, WIDTH - 16, 170];
  const y = scale(domain, [top + height, top]);
  const x = scale([0, labels.length - 1], [left + 12, right - 12]);
  const parts = [];
  for (const tick of ticks) {
    parts.push(line(left, y(tick), right, y(tick), "tick-line"), text(left - 6, y(tick) + 4, "tick", format(tick), "end"));
  }
  // Many places would run into each other, so then every other one is named.
  const step = labels.length > 8 ? 2 : 1;
  labels.forEach((label, i) => {
    if (i % step === 0) parts.push(text(x(i), top + height + 18, "tick", label, "middle"));
  });
  parts.push(text((left + right) / 2, top + height + 36, "tick", xTitle, "middle"));
  series.forEach(({ name, values, low, high }, s) => {
    const aside = series.length > 1 ? (s - (series.length - 1) / 2) * 8 : 0; // so that intervals don't hide each other
    const places = values.map((value, i) => [x(i) + aside, y(value)]);
    parts.push(node("polyline", { class: `series s${s + 1}`, points: places.map((p) => p.join(",")).join(" ") }));
    if (low) low.forEach((end, i) => parts.push(line(places[i][0], y(end), places[i][0], y(high[i]), `whisker s${s + 1}`)));
    places.forEach(([px, py], i) => parts.push(marker(s, px, py, `${name}, ${labels[i]}: ${format(values[i])}`)));
    if (series.length > 1) {
      const at = left + s * 150;
      parts.push(marker(s, at, 10, name, "key"), text(at + 10, 14, "name", name));
    }
  });
  return node("svg", { viewBox: `0 0 ${WIDTH} ${top + height + 44}`, role: "img", class: "chart" }, parts);
}

/**
 * One row for each group: its difference with the interval, the two limits and zero. rows: {header} or
 * {label, value, low, high, over}. A group beyond a limit gets a diamond, and after its figure the word given as `over`
 * and the limit.
 */
export function forestChart({ rows, limit, format, over }) {
  const widest = Math.max(limit, ...rows.filter((row) => !row.header).flatMap((row) => [-row.low, row.high]));
  const end = Math.ceil(widest * 20 - 1e-9) / 20; // out to the next 0.05
  const x = scale([-end, end], [24, WIDTH - 24]);
  const parts = [];
  let y = 0;
  const limits = [["zero", 0], ["limit", -limit], ["limit", limit]];
  for (const row of rows) {
    if (row.header) {
      parts.push(text(2, y + 16, "header", row.header));
      y += 22;
      continue;
    }
    const title = `${row.label}: ${format(row.value)} (${format(row.low)} … ${format(row.high)})`;
    parts.push(text(2, y + 12, "name", row.label),
      text(WIDTH, y + 12, row.over ? "value over" : "value", `${format(row.value)}${row.over ? ` ✕ ${over} ${format(limit)}` : ""}`,
        "end"),
      // Beside the interval only: a line down the whole chart would run through the names.
      ...limits.map(([name, at]) => line(x(at), y + 15, x(at), y + 30, name)),
      line(x(row.low), y + 22, x(row.high), y + 22, "whisker"));
    const at = x(row.value);
    const attrs = { class: row.over ? "point over" : "point", "data-x": at };
    parts.push(row.over ? node("path", { ...attrs, d: `M${at} ${y + 16}l6 6l-6 6l-6-6z` }, node("title", {}, title))
      : node("circle", { ...attrs, cx: at, cy: y + 22, r: 4.5 }, node("title", {}, title)));
    y += 34;
  }
  for (const [, at] of limits) parts.push(text(x(at), y + 14, "tick", format(at), "middle"));
  return node("svg", { viewBox: `0 0 ${WIDTH} ${y + 20}`, role: "img", class: "chart" }, parts);
}

/** The SVG element for a chart's tree. */
export function draw({ tag, attrs, children }) {
  const element = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [name, value] of Object.entries(attrs)) element.setAttribute(name, value);
  element.append(...children.map((child) => (typeof child === "object" ? draw(child) : String(child))));
  return element;
}
