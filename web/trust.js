// Page 2: what the marker scored when it was tested, met or missed. Every figure comes from a results file while the
// page is drawn; the texts in strings.json hold none of them.
import { el, fill, startPage } from "./app.js";
import { draw as svg, forestChart, lineChart, show } from "./charts.js";

const FILES = ["targets", "new_topics", "overall", "comparison", "fairness", "language", "school", "bad_inputs",
  "joined_essays", "browser_speed", "final.lock"];
const AT_MOST = ["5", "7a", "7b"];  // the targets whose bar is an upper limit; as eval/report.py
const ORDER = ["3", "4", "6a", "6b", "1", "5", "2", "7a", "7b"];  // new topics first
const SECTIONS = ["targets", "new", "known", "compare", "sure", "groups", "skills", "chinese", "bad", "limits", "credits"];
const TOPICS = {
  "Driverless cars": "cars", "Facial action coding system": "faces", "Exploring Venus": "venus",
  "The Face on Mars": "mars", '"A Cowboy Who Rode the Waves"': "cowboy",
};
// The group labels of the results files, and the keys of their names.
const GROUPS = {
  english_learner: { Yes: "el_yes", No: "el_no" },
  low_income: { "Economically disadvantaged": "poor_yes", "Not economically disadvantaged": "poor_no" },
  disability: { "Identified as having disability": "dis_yes", "Not identified as having disability": "dis_no" },
  gender: { F: "female", M: "male", Female: "female", Male: "male" },
  ethnicity: {
    "Asian/Pacific Islander": "asian", "Black/African American": "black", "Hispanic/Latino": "hispanic",
    "Two or more races/Other": "mixed", White: "white", "American Indian/Alaskan Native": "native",
  },
};
const CREDITS = [
  ["cr.asap", "https://github.com/scrosseye/ASAP_2.0"],
  ["cr.persuade", "https://github.com/scrosseye/persuade_corpus_2.0"],
  ["cr.ellipse", "https://github.com/scrosseye/ELLIPSE-Corpus"],
  ["cr.csee", "https://huggingface.co/datasets/Xiaochr/Chinese-Student-English-Essay"],
  ["cr.ettin", "https://huggingface.co/jhu-clsp/ettin-encoder-68m"],
];
const CC_BY = "https://creativecommons.org/licenses/by/4.0/";  // asked for by the three sets under this licence
const LIMITS = ["us", "beijing", "schools", "raters", "trained", "public", "right"];

let found;  // the results, or null if they couldn't be loaded
let strings, language;

const t = (key, values) => fill(strings[key], values);
const count = (n) => n.toLocaleString("en-GB");
const agreement = (value) => show(value, 2);
const percent = (share) => `${show(share * 100, 0)}%`;
const interval = (low, high, text = agreement) => t("tr.interval", { low: text(low), high: text(high) });
/** A figure and its interval; Chinese brackets need no space before them. */
const bracketed = (value, ends) => `${value}${language === "zh" ? "" : " "}${ends}`;
const figure = (one, text = agreement) => bracketed(text(one.value), interval(one.low, one.high, text));
const list = (items) => items.join(language === "zh" ? "、" : "; ");
const para = (text, name) => el("p", name ? { class: name } : {}, text);
const link = (href, text) => el("a", { href }, text);
const target = (id) => found.targets.find((row) => row.id === id);
const topicName = (topic) => t(`topic.${TOPICS[topic]}`);
/** The average gap from the human mark for the shortest and for the longest fifth of the essays. */
function lengthGaps(fifths) {
  const [short, long] = [fifths[0], fifths[fifths.length - 1]].map((fifth) => agreement(fifth.average_error));
  return { short, long };
}
const groupKey = (row) => GROUPS[row.group][row.value];
/** The groups of the site's model that are large enough to judge, and those of them beyond the limit. */
function groupsJudged(limit) {
  const judged = found.fairness.overall.site_model.filter((one) => !one.too_small);
  return { judged, over: judged.filter((one) => Math.abs(one.smd) > limit) };
}
/** A difference next to the limit on it: never written so that a breach looks like none. */
const difference = (value, limit) => show(value, 2, { bar: limit, met: Math.abs(value) <= limit, atMost: true });

function table(headings, rows) {
  return el("div", { class: "table-scroll" }, [el("table", {}, [
    el("thead", {}, [el("tr", {}, headings.map((heading) => el("th", { scope: "col" }, heading)))]),
    el("tbody", {}, rows.map((cells) => el("tr", {}, cells.map((cell) => el("td", {}, String(cell)))))),
  ])]);
}

const numbers = (...content) => el("details", { class: "numbers" }, [el("summary", {}, t("tr.show")), ...content]);

/** A chart under its title, with the same numbers in a table behind a switch. */
function chart(title, tree, note, headings, rows) {
  const drawing = svg(tree);
  drawing.setAttribute("aria-label", title);
  return el("figure", {}, [
    el("figcaption", {}, title), drawing, ...(note ? [para(note, "note")] : []), numbers(table(headings, rows)),
  ]);
}

/* The nine targets */

/** The result and the bar of one target, written by the rules of eval/report.py. */
function written(row) {
  const { id, value, bar, met } = row;
  const atMost = AT_MOST.includes(id);
  const exact = (places) => show(value, places, { bar, met, atMost });
  if (id === "6a" || id === "6b") {
    const key = id === "6a" ? "tg.percent" : "tg.points";
    const n = show(value * 100, 0, { bar: bar * 100, met });
    return {
      value: t(key, { n }), interval: interval(row.low, row.high, id === "6a" ? percent : (end) => show(end * 100, 0)),
      bar: t("tg.bar_atleast", { bar: t(key, { n: show(bar * 100, 0) }) }),
    };
  }
  if (id === "7b") {
    return {
      value: t("tg.seconds", { n: show(value, 1, { bar, met, atMost }) }), interval: "",
      bar: t("tg.bar_atmost", { bar: t("tg.seconds", { n: show(bar, 1) }) }),
    };
  }
  const sign = (id === "2" || id === "4") && value > 0 ? "+" : "";
  const wanted = { 2: ["tg.bar_atleast", "0"], 4: ["tg.bar_above", "0"], 5: ["tg.bar_either", show(bar, 2)],
    "7a": ["tg.bar_within", show(bar, 2)] }[id] ?? ["tg.bar_atleast", show(bar, 2)];
  return { value: sign + exact(2), interval: interval(row.low, row.high), bar: t(wanted[0], { bar: wanted[1] }) };
}

/** The five topics' figures beside a total, those below the bar marked, and what a plain mean of them would say. */
function byTopic(topics, pick, bar, text) {
  const values = Object.entries(topics).map(([name, one]) => [name, pick(one)]);
  const mean = values.reduce((sum, [, value]) => sum + value, 0) / values.length;
  return [
    el("p", { class: "sub" }, t("tg.by_topic")),
    el("ul", { class: "topics" }, values.map(([name, value]) => el("li", value < bar ? { class: "under" } : {}, [
      el("span", {}, topicName(name)),
      el("span", {}, `${text(value)}${value < bar ? ` ${t("tg.under", { bar: text(bar) })}` : ""}`),
    ]))),
    ...(mean < bar ? [para(t("tg.mean_below", { mean: text(mean) }), "note")] : []),
  ];
}

/** What a target measured, the sentence for a teacher, and anything that stands beside it. */
function about(row) {
  const { overall, new_topics: fresh, comparison, browser_speed: speed } = found;
  const marks = (one) => ({ same: percent(one.same), within: percent(one.within_one) });
  const held = (value) => `${show(value * 100, 0, { bar: target("6a").bar * 100, met: value >= target("6a").bar })}%`;
  const id = row.id;
  if (id === "1") {
    return [t("tg.measure_1", { n: count(overall.n) }), t("tg.mean_1", marks(overall)),
      byTopic(overall.by_topic, (one) => one.qwk.value, row.bar,
        (value) => show(value, 2, { bar: row.bar, met: value >= row.bar }))];
  }
  if (id === "2") {
    return [t("tg.measure_2", { skill: t(`skill.${row.of}`) }), t("tg.mean_2"), []];
  }
  if (id === "3") {
    return [t("tg.measure_3", { words: agreement(row.word_count) }), t("tg.mean_3", marks(fresh)),
      byTopic(fresh.by_topic, (one) => one.qwk.value, row.bar,
        (value) => show(value, 2, { bar: row.bar, met: value >= row.bar }))];
  }
  if (id === "4") {
    const same = comparison.on_the_same_essays;
    return [t("tg.measure_4", { n: comparison.essays }), t("tg.mean_4", {
      words: agreement(same.word_count_new_topics.value), theirs: agreement(same[comparison.better].value),
    }), []];
  }
  if (id === "5") {
    const { judged, over } = groupsJudged(row.bar);
    const smd = (key) => difference(judged.find((one) => groupKey(one) === key).smd, row.bar);
    const [group, value] = row.of.split(": ");
    return [t("tg.measure_5", { group: t(`grp.long_${GROUPS[group][value]}`) }), t("tg.mean_5", {
      over: over.length, judged: judged.length, limit: show(row.bar, 2),
      names: list(over.map((one) => t(`grp.long_${groupKey(one)}`))), overall: difference(overall.smd.value, row.bar),
      learners: smd("el_yes"), disability: smd("dis_yes"),
    }), []];
  }
  if (id === "6a") {
    return [t("tg.measure_6a"), t("tg.mean_6a", { width: show(fresh.range_width, 2) }),
      byTopic(fresh.by_topic, (one) => one.ranges_held, row.bar, held)];
  }
  if (id === "6b") {
    const [all, kept] = [fresh.handover_curve[0], fresh.handover_curve.find((point) => point.share === 0.3)];
    return [t("tg.measure_6b"),
      t("tg.mean_6b", { before: percent(all.same), after: percent(kept.same), differ: percent(1 - kept.same) }), []];
  }
  if (id === "7a") {
    return [t("tg.measure_7a"),
      t("tg.mean_7a", { n: count(overall.full_model.essays_with_another_mark), total: count(overall.n) }), []];
  }
  const run = speed.trained.find((one) => one.headed && one.median_s === row.value);
  return [t("tg.measure_7b"), t("tg.mean_7b", { tokens: run.tokens }), []];
}

function targetCard(row) {
  const shown = written(row);
  const [measure, meaning, beside] = about(row);
  return el("li", { class: `target ${row.met ? "met" : "missed"}`, "data-id": row.id }, [
    el("h3", {}, [el("span", {}, `${row.id}. ${t(`tg.name_${row.id}`)}`),
      el("strong", { class: "badge" }, t(row.met ? "tg.met" : "tg.missed"))]),
    el("p", { class: "result" }, t("tg.line", shown)),
    para(measure, "note"),
    para(meaning),
    ...beside,
  ]);
}

/* The sections */

/** What a visitor who reads only the first screen must know. */
function opening() {
  const rows = found.targets;
  const date = new Date(found["final.lock"].date).toLocaleDateString(language === "zh" ? "zh-Hant-HK" : "en-GB",
    { day: "numeric", month: "long", year: "numeric", timeZone: "Europe/London" })
    .replace(/(\d+)(?=[年月日])/g, "$1 ").replace(/([年月])(?=\d)/g, "$1 ");
  const fresh = target("3");
  const each = Object.values(found.new_topics.by_topic).map((one) => one.qwk.value);
  const { judged, over } = groupsJudged(target("5").bar);
  return [
    para(t("tr.summary", { met: rows.filter((row) => row.met).length, all: rows.length }), "headline"),
    ...rows.filter((row) => !row.met).map((row) => {
      const shown = written(row);
      return para(t("tr.missed", { id: row.id, name: t(`tg.name_${row.id}`), value: shown.value, bar: shown.bar }),
        "headline missed");
    }),
    // What the miss means: not in red, so that the page doesn't shout.
    ...(target("5").met ? [] : [para(t("tr.missed_groups", { over: over.length, judged: judged.length }), "missed-groups")]),
    para(t("tr.new_counts", {
      value: agreement(fresh.value), low: agreement(Math.min(...each)), high: agreement(Math.max(...each)),
      words: agreement(fresh.word_count),
    }), "new-counts"),
    para(t("lim.schools"), "schools"),
    para(t("tr.qwk"), "note"),
    para(t("tr.date", { date }), "note"),
    el("nav", { class: "contents", "aria-label": t("tr.contents") },
      SECTIONS.map((name) => link(`#${name}`, t(`tr.h_${name}`)))),
  ];
}

const sections = {
  targets: () => [
    para(t("tg.order"), "note"),
    el("ul", { class: "targets" }, ORDER.map((id) => targetCard(target(id)))),
  ],

  new() {
    const fresh = found.new_topics;
    const topics = Object.entries(fresh.by_topic);
    const [first, second] = [...topics].sort((a, b) => a[1].smd.value - b[1].smd.value);
    return [
      para(t("new.how")),
      para(t("new.low", {
        smd: agreement(fresh.smd.value), first: topicName(first[0]), a: agreement(first[1].smd.value),
        second: topicName(second[0]), b: agreement(second[1].smd.value),
      })),
      para(t("new.length", lengthGaps(fresh.by_length))),
      table([t("new.topic"), t("new.difference"), t("new.same")], topics.map(([name, one]) =>
        [topicName(name), agreement(one.smd.value), percent(one.same)])),
      para(t("new.advice")),
    ];
  },

  known() {
    const { overall, quoted } = found;
    const { published_larger_models: published, competition_winner: winner } = quoted;
    const millions = published.parameters_millions_at_least;
    return [
      para(t("known.published", {
        // Chinese counts in hundreds of millions.
        params: language === "zh" ? millions / 100 : millions, low: published.qwk_low, high: published.qwk_high,
        test: count(published.test_essays), source: published.source, ours: show(overall.qwk.value, 3), n: count(overall.n),
      })),
      para(t("known.winner", {
        year: winner.year, qwk: winner.qwk, share: percent(winner.share_of_test_essays), source: winner.source,
      })),
      para(t("known.length", lengthGaps(overall.by_length))),
      para(t("known.teacher")),
    ];
  },

  compare() {
    const { comparison } = found;
    const same = comparison.on_the_same_essays;
    const gain = comparison.differences.new_topics_minus_word_count_new_topics;
    const rows = [["cmp.ours_new", "new_topics"], ["cmp.llm_adjusted", "llm_adjusted"],
      ["cmp.llm_written", "llm_written"], ["cmp.words_new", "word_count_new_topics"], ["cmp.ours", "site"],
      ["cmp.words", "word_count_known_topics"]];
    return [
      para(t("cmp.intro", { n: comparison.essays })),
      table([t("cmp.marker"), t("cmp.agreement")], rows.map(([key, name]) => [t(key), figure(same[name])])),
      para(t("cmp.words_note", {
        n: count(found.new_topics.n), words: agreement(comparison.word_count_on_new_topics.value),
        ours: agreement(found.new_topics.qwk.value), some: comparison.essays, diff: figure(gain),
      })),
      para(t("cmp.raters", { older: comparison.quoted_raters.older, newer: comparison.quoted_raters.newer }), "note"),
      el("p", { class: "note" }, [link(found.quoted.rater_agreement.url, t("cmp.raters_source"))]),
    ];
  },

  sure() {
    const fresh = found.new_topics;
    const curve = fresh.handover_curve;
    const lowest = curve.reduce((low, point) => (point.qwk < low.qwk ? point : low));
    const values = curve.map((point) => point.same);
    const domain = [Math.floor(Math.min(...values) * 20) / 20, Math.ceil(Math.max(...values) * 20) / 20];
    const ticks = Array.from({ length: Math.round((domain[1] - domain[0]) * 20) + 1 }, (_, i) => domain[0] + i / 20);
    const tree = lineChart({
      labels: curve.map((point) => percent(point.share)), series: [{ name: t("sure.series"), values }], domain, ticks,
      format: percent, xTitle: t("sure.x"),
    });
    return [
      para(t("sure.intro")),
      chart(t("sure.chart"), tree, "", [t("sure.share"), t("sure.left"), t("sure.same"), t("sure.within"), t("sure.agreement")],
        curve.map((point) => [percent(point.share), count(point.essays), percent(point.same), percent(point.within_one),
          agreement(point.qwk)])),
      para(t("sure.live", { live: percent(fresh.share_below_live_line) })),
      para(t("sure.qwk", { share: percent(lowest.share), low: agreement(lowest.qwk), all: agreement(curve[0].qwk) })),
      para(t("sure.teacher")),
    ];
  },

  groups() {
    const { site_model: rows, new_topic_marks: onNew } = found.fairness.overall;
    const limit = target("5").bar;
    const { judged } = groupsJudged(limit);
    const small = rows.filter((row) => row.too_small);
    const text = (value) => difference(value, limit);
    const categories = Object.keys(GROUPS).filter((category) => judged.some((row) => row.group === category));
    const tree = forestChart({
      limit, format: text, over: t("grp.over"),
      rows: categories.flatMap((category) => [{ header: t(`grp.cat_${category}`) },
        ...judged.filter((row) => row.group === category).map((row) => ({
          label: t(`grp.${groupKey(row)}`), value: row.smd, low: row.smd_low, high: row.smd_high,
          over: Math.abs(row.smd) > limit,
        }))]),
    });
    const named = (row) => t(`grp.long_${groupKey(row)}`);
    const smd = (key) => text(judged.find((row) => groupKey(row) === key).smd);
    const handed = (key) => percent(onNew.find((row) => groupKey(row) === key).handed_over);
    const lowNew = onNew.filter((row) => !row.too_small).map((row) => row.smd);
    const inOrder = categories.flatMap((category) => judged.filter((row) => row.group === category));  // as the chart
    return [
      para(t("grp.intro", { limit: show(limit, 2) })),
      chart(t("grp.chart"), tree, "", [t("grp.group"), t("grp.essays"), t("grp.difference"), t("grp.agreement")],
        inOrder.map((row) => [named(row), count(row.n), bracketed(text(row.smd), interval(row.smd_low, row.smd_high, text)),
          agreement(row.qwk)])),
      para(t("grp.lower", { a: smd("el_yes"), b: smd("el_no"), c: smd("dis_yes"), d: smd("dis_no"), e: smd("poor_yes"), f: smd("poor_no") })),
      para(t("grp.small", { list: list(small.map((row) => t("grp.count", { name: named(row), n: row.n }))) })),
      para(t("grp.new_handed", { a: handed("dis_yes"), b: handed("dis_no"), c: handed("el_yes"), d: handed("el_no") })),
      el("details", { class: "numbers" }, [
        el("summary", {}, t("grp.new_title")),
        para(t("grp.new_note", {
          judged: lowNew.length, limit: show(limit, 2),
          least: agreement(Math.max(...lowNew)), most: agreement(Math.min(...lowNew)),
        }), "note"),
        table([t("grp.group"), t("grp.essays"), t("grp.held"), t("grp.handed")], onNew.filter((row) => !row.too_small)
          .map((row) => [named(row), count(row.n), percent(row.ranges_held), percent(row.handed_over)])),
      ]),
    ];
  },

  skills() {
    const { skills, counts } = found.language;
    const limit = target("5").bar;
    const results = Object.entries(found.fairness.language).flatMap(([skill, rows]) => rows
      .filter((row) => !row.too_small).map((row) => ({ ...row, skill })));
    const beyond = results.filter((row) => Math.abs(row.smd) > limit).map((row) => t("sk.item", {
      skill: t(`skill.${row.skill}`), group: t(`grp.long_${groupKey(row)}`), value: difference(row.smd, limit),
    }));
    return [
      para(t("sk.intro", { n: count(counts.with_two_ratings) })),
      numbers(table([t("sk.skill"), t("sk.model"), t("sk.raters"), t("sk.margin")], Object.entries(skills).map(([name, one]) =>
        [t(`skill.${name}`), agreement(one.with_single_raters.value), agreement(one.raters.value), figure(one.margin)]))),
      ...(beyond.length ? [para(t("sk.groups", { n: beyond.length, all: results.length, limit: show(limit, 2) })),
        el("ul", {}, beyond.map((item) => el("li", {}, item)))] : []),
      para(t("sk.teacher")),
    ];
  },

  chinese() {
    const { curve, counts, rank_correlation: rank } = found.school;
    const usable = curve.filter((row) => !row.too_small);
    const both = usable.filter((row) => row.topic === "all");
    const most = Math.max(...both.map((row) => row.n));
    const at = (topic) => usable.find((row) => row.topic === topic && row.n === most);
    // The topic on which the model does better against counting words, then the other.
    const [b, a] = ["1", "2"].map(at).sort((x, y) => (y.qwk - y.words_qwk) - (x.qwk - x.words_qwk));
    const ends = usable.filter((row) => row.topic === "all").flatMap((row) =>
      [row.qwk_low, row.qwk_high, row.words_qwk_low, row.words_qwk_high]);
    const domain = [Math.floor(Math.min(...ends) * 20) / 20, Math.ceil(Math.max(...ends) * 20) / 20];
    const ticks = Array.from({ length: Math.round((domain[1] - domain[0]) * 20) + 1 }, (_, i) => domain[0] + i / 20);
    const series = [["cn.ours", ""], ["cn.words", "words_"]].map(([key, front]) => ({
      name: t(key), values: both.map((row) => row[`${front}qwk`]),
      low: both.map((row) => row[`${front}qwk_low`]), high: both.map((row) => row[`${front}qwk_high`]),
    }));
    const tree = lineChart({
      labels: both.map((row) => String(row.n)), series, domain, ticks, format: agreement, xTitle: t("cn.x"),
    });
    const topic = (row) => (row.topic === "all" ? t("cn.both") : t("cn.topic", { n: row.topic }));
    const spread = (row, key) => bracketed(agreement(row[key]), interval(row[`${key}_low`], row[`${key}_high`]));
    return [
      para(t("cn.intro", { n: count(counts.scored) })),
      chart(t("cn.chart"), tree, t("cn.chart_note"),
        [t("cn.t_topic"), t("cn.t_first"), t("cn.ours"), t("cn.words"), t("cn.t_held"), t("cn.t_width")],
        usable.map((row) => [topic(row), row.n, spread(row, "qwk"), spread(row, "words_qwk"), percent(row.held),
          show(row.range_half_width, 1)])),
      para(t("cn.finding", {
        ours_a: agreement(a.qwk), words_a: agreement(a.words_qwk), ours_b: agreement(b.qwk),
        words_b: agreement(b.words_qwk), n: most, a: a.topic, b: b.topic,
      })),
      para(t("cn.rank", { one: agreement(rank["1"].value), two: agreement(rank["2"].value) })),
      para(t("cn.ranges", {
        n: most, held: percent(both.at(-1).held), width: show(both.at(-1).range_half_width, 1),
      })),
      el("p", {}, [el("strong", {}, t("cn.school")), " ", link(`check.html?lang=${language}`, t("nav.check"))]),
      para(t("cn.licence"), "note"),
    ];
  },

  bad() {
    const bad = found.bad_inputs;
    const kinds = bad.kinds_with_a_plain_mark.map((kind) =>
      t("bad.kind_count", { kind: t(`bad.kind_${kind}`), n: bad.kinds[kind].plain_mark }));
    const [known, learners, chinese] = [found.overall, found.language, found.school].map((one) => one.counts);
    const joined = found.joined_essays;
    return [
      para(t("bad.intro", { n: bad.texts, refused: bad.refused, handed: bad.handed_over, plain: bad.plain_mark })),
      para(t("bad.plain", { list: list(kinds) })),
      para(t("bad.note", { plain: bad.plain_mark }), "note"),
      para(t("bad.gets")),
      el("ul", {}, bad.known_to_get_through.map((_, i) => el("li", {}, t(`bad.gets_${i}`)))),
      para(t("bad.real", {
        a: count(known.would_be_refused), an: count(known.scored), b: count(learners.would_be_refused),
        bn: count(learners.scored), c: count(chinese.would_be_refused), cn: count(chinese.scored),
      })),
      para(t("bad.length", { compared: joined.higher + joined.same + joined.lower, higher: joined.higher })),
      para(t("bad.teacher")),
    ];
  },

  limits: () => [el("ul", {}, LIMITS.map((name) => el("li", {}, t(`lim.${name}`))))],

  credits: () => [
    el("ul", {}, CREDITS.map(([key, href]) => el("li", {}, [link(href, t(key))]))),
    el("p", {}, [link(CC_BY, t("cr.ccby"))]),
    para(t("cr.files"), "note"),
  ],
};

function render() {
  const report = document.getElementById("report");
  if (!found) {
    report.replaceChildren(para(t("tr.missing"), "error"));
    return;
  }
  report.replaceChildren(...opening(), ...SECTIONS.map((name) =>
    el("section", { id: name }, [el("h2", {}, t(`tr.h_${name}`)), ...sections[name]()])));
}

async function json(path) {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`${response.status} for ${path}`);
  return response.json();
}

async function start() {
  try {
    const all = await Promise.all([...FILES.map((name) => json(`results/${name}.json`)), json("quoted.json")]);
    found = { ...Object.fromEntries(FILES.map((name, i) => [name, all[i]])), quoted: all.at(-1) };
  } catch (error) {
    console.warn(error.message);
  }
  await startPage((texts, lang) => {
    strings = texts;
    language = lang;
    document.title = `${t("nav.trust")} · ${t("site.name")}`;
    render();
  });
  // The parts are drawn after the browser looked for the one in the address.
  document.getElementById(location.hash.slice(1))?.scrollIntoView();
}

start();
