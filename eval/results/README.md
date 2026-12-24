# Results files

The final run writes seven results files and a lock file. The other files were made before it: `eight_bit.json`,
`parity.json`, `bad_inputs.json`, `browser_speed.json` and `raters_train.json`. `joined_essays.json` was made after
it, on dev essays.
`verdict_sim.json` belongs to the check page, not to the test of our marker. `eight_bit.json` holds figures on 1,000 dev
essays, not on test essays, with cut-offs tuned on the same essays.

The results files hold unrounded numbers. A "figure" is `{"value", "low", "high"}`: the number and its 95%
interval (bootstrap over essays, 2,000 resamples, seed 7). `value` is null when it could not be worked out.

Words used in the keys:

- `qwk`: quadratic weighted kappa (1 is perfect agreement, 0 is chance).
- `smd`: the marker's mean mark minus the human mean, divided by the standard deviation of all human marks in the test
  set. Below 0 means the marker is harder than the raters.
- `same`, `within_one`: shares of essays with identical marks, and with marks at most one apart.
- `site` or "site's model": the 8-bit file that runs in the browser. `new_topics`: each essay marked by a model that
  never saw its topic.
- An essay that was cut for length or has odd word order goes to the teacher whatever the model says: it is always
  handed over and counts as the least sure.
- `counts`: `essays` in the file, left out (`no_text`, `no_mark`, `near_copies` of a training essay), `scored`, and among
  the scored ones `would_be_refused`, `cut`, `odd_order`. For the two test sets also `without_label`: the number of
  essays without each group label, counted before near-copies are left out. Essays that the page would refuse are scored
  like any other.

## overall.json (site's model, ASAP 2.0 test)

`counts` (also `would_be_refused_english_learners`), `n`, `qwk` and `smd` (figures), `same`, `within_one`, `by_topic`
(the same keys for each topic), `by_length` (fifths, shortest first: `n`, `shortest` and `longest` in words,
`average_error`, the mean absolute difference from the human mark), `full_model` (`qwk` of the full-precision model, `eight_bit_minus_full` figure,
`essays_with_another_mark`).

## new_topics.json (new-topic marks, ASAP 2.0 test)

The keys of `overall.json` without `full_model`, and:

- `ranges_held` (figure) and `range_width` (average number of marks in a range), also inside each of `by_topic`.
- `handed_over`: share handed over with each topic's own line. `share_below_live_line`: share that the live page's line
  would hand over.
- `same_gain` (figure): how much more common identical marks are without the least sure 30%.
- `handover_curve`: for `share` 0 to 0.5 handed over, `essays` kept and their `same`, `within_one` and `qwk`.

## language.json (six language scores, ELLIPSE test)

`counts` (also `with_two_ratings`, `without_two_ratings`, and `topic_in_no_fold`: essays whose topic no training essay
had, marked by the first new-topic model) and `skills`. For each skill: `with_rater_1`, `with_rater_2`,
and as figures `with_single_raters` (their mean), `raters` (the two with each other), `margin` (the first minus the
second), `with_average_score`, `left_out_with_single_raters` and `left_out_with_average_score`. The figures with single
raters use only essays with two complete ratings.

## fairness.json

`overall.site_model` and `overall.new_topic_marks` are lists with one row for each group: `group`, `value`, `n`, and
`smd` and `qwk` with `_low` and `_high`. A group under 200 essays has `too_small` instead. **Target 5 is judged on
`site_model` only.** On new topics whole topics are marked too low, and with them nearly every group, so the
`new_topic_marks` rows are not comparable with target 5; they also have `ranges_held` and `handed_over`. `language`
holds the same rows for each of the six skills, by group, for the site's model.

The interval of a group's `smd` divides by the spread of all human marks, worked out again in each resample. The other
`smd` figures keep that spread fixed, which makes little difference.

## comparison.json

- `essays`: the number that the 8B model marked, drawn within topic and mark. `on_the_same_essays`: `qwk` figures on
  them for `llm_written`, `llm_adjusted`, `new_topics`, `site`, `word_count_new_topics` and `word_count_known_topics`.
- `better`: the 8B model's version with the higher `qwk`. `difference_from_better`: new-topic marks minus that version.
- `differences`: paired differences in `qwk`. `site_minus_word_count_known_topics` is over all scored essays.
- `word_count_on_new_topics`, `word_count_on_known_topics`: over all scored essays. `quoted_raters`: published agreement
  of two human raters on the older and newer ASAP 2.0 essays.
- `llm_without_mark`: answers without a mark, which count as the dev mean.

A small advantage to the 8B model: its cut-offs come from dev essays on all five topics, while each new-topic model's
come from the other four.

## school.json (Chinese students' exam essays, teachers' scale 0 to 20; totals only)

`counts`; `rank_correlation` for each exam topic (Spearman, with `n`); `curve`, one row for each topic and number of
marked essays `n`, and one with `topic` "all" (the mean over topics within each of 200 repeats). Each row has the median
`qwk`, `held` (share of the other essays inside their range) and `range_half_width` in points, each with `_low` and
`_high` (5% and 95% of the repeats), and the same with `words_` in front for the word-count yardstick. A topic with too
few essays for `n` has `too_small`.

The marker's average mark is turned into the teachers' scale by a line that gives it the mean and the spread of the
teachers' marks on the `n` marked essays, as for the six language scores; word count likewise. A least-squares line would
draw the marks together, so that agreement came out lower than the ranking deserves. The price: the ranges are a little
wider than with a least-squares line. For the ranges, half of the `n` essays give the line and the other half the width.

## targets.json

The nine targets: `id`, `name`, `bar`, `value`, `low`, `high`, `met`. Bars are compared unrounded. Target 2 shows the
skill with the smallest margin (named in `of`) and needs all six at 0 or more. Target 5 shows the group furthest from
the raters (named in `of`). Target 3 carries `word_count`, the word-count marker's figure on the same essays: show the
two together.

## verdict_sim.json (the check page's verdict, on invented schools; `node eval/verdict_sim.mjs`)

`schools` invented for each marker and size, `seed`, `calibration_essays`, `shares_of_marks` (of the marks 1 to 6).
`markers`: `good`, `borderline`, `weak` and `too_high`, each with its `noise` and `shift`, the true `qwk` and `smd`
(measured on the calibration essays), and `sizes`: for 30, 50, 100 and 200 essays, the share of schools given each
verdict (`few`, `dont`, `second`, `unclear`). The verdicts come from the page's own `checkMarker` in `web/stats.js`.

The teacher's mark comes from a hidden quality without noise, the AI's from the same quality plus noise, and both are cut
so that the marks come in the same shares. Real teachers disagree with each other, and real markers can err in other
ways, so the shares show how the rules behave and promise nothing about one school.

## joined_essays.json (does length raise the mark? `python -m eval.joined_essays`)

`model`, `seed`, `pairs_drawn`: pairs of dev essays on one topic, no essay twice, joined with a blank line. `left_out`:
pairs whose joined text is `cut`, and pairs with a text, alone or joined, that the page would refuse (`refused`). The
other pairs are compared: `higher`, `same` and `lower` count the joined text's mark against the higher of the two marks
that the essays get alone, and `higher_second_opinion_only` the higher ones that the page would not have sent to the
teacher. Counts only.
