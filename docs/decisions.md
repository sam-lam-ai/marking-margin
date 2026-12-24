# Decisions

A record of the choices made while building Marking Margin, with the reason for each and, where something was tried,
what was measured.

## Copied files

From the `uk-pension-agent` repository at commit `d2e4cb0`:

- `LICENSE`, unchanged.
- `tests/test_repo_hygiene.py`, without the pattern for that project's own settings.
- `.github/workflows/tests.yml` and `pages.yml`, with `npm ci`, and with the model and tokenizer downloaded from a release
  and checked by their SHA-256.

## ONNX export

Decision: export with `torch.onnx.export` in its default mode (`dynamo=True`), opset 18, with the model's own attention
setting. Both inputs have a free length (`torch.export.Dim.AUTO`).

Reason: it worked on ModernBERT at the first attempt, with `torch` 2.14.1, `transformers` 5.27.1, `onnx` 1.24.0,
`onnxscript` 0.7.2 and `onnxruntime` 1.32.0, so none of the fallbacks (`dynamo=False`, eager attention, an older
package pair) was needed. Naming the length with `torch.export.Dim("length")` on both inputs also exported, but gave a
warning about the repeated name.

Evidence, on a tiny random ModernBERT (2 layers, 32 wide, full vocabulary, `initializer_range` 0.5), so these are not
figures for the real model:

- Largest difference in mark probabilities between the full ONNX file and PyTorch, at lengths 1, 2, 256, 257, 513,
  1,024 and 1,536 tokens: 0.000000089.
- File size: 6,556,374 bytes in full precision, 1,864,133 bytes with 8-bit weights (28%).

Decision: after the export, remove the notes the exporter attaches to every node.
Reason: they hold the paths of the source files on the computer that ran the export, the 8-bit step keeps them, and
visitors download the file.

## 8-bit weights

Decision: the file stores the large weight tables as signed 8-bit numbers and computes in full precision. A standard
`DequantizeLinear` node (no zero point, range -127 to 127) turns each table back into full-precision numbers when the
file runs. A weight used in a multiplication (`MatMul`, `Gemm`) has one scale for each output column; the embedding
table has one for each word. Biases, norms and small constants stay as they are.

A `MatMul` table is stored turned round (one output column in each stored row), followed by a `Transpose`.
Reason: stored the plain way, ONNX Runtime's optimiser merges `DequantizeLinear` and `MatMul` into one low-precision
step (`MatMulNBits`). On the tiny test network that moved a mark probability by 0.0016 and a language value by 0.010
between optimiser on and off.
The session setting `session.disable_quant_qdq` also stops the merge, but every program that loads the file would have
to set it, so the file is written in a way that needs no setting. A test compares the file with the optimiser on and off.

The method tried first was `quantize_dynamic` (signed 8-bit, per channel, `MatMul` and `Gather`), which also does the
sums in 8 bits. It was dropped because the results of one file depended on where it ran, so published results would not
have held for what a visitor sees. On the 400-word sample essay, with untrained output layers, so the figures show
differences between ways of running and say nothing about accuracy:

| Largest difference in a mark probability / a language value | `quantize_dynamic` | Stored in 8 bits |
|---|---|---|
| 17M, against PyTorch | 0.041 / 0.32 | 0.0040 / 0.028 |
| 32M, against PyTorch | 0.078 / 0.58 | 0.0078 / 0.040 |
| 68M, against PyTorch | 0.029 / 0.51 | 0.0030 / 0.072 |
| 68M, Chrome against Python | 0.017 / 0.26 | 0.0000001 / 0.000002 |
| 68M, optimiser on against off | 0.0098 / 0.060 | under 0.000001 / 0.000001 |

With the stored 8-bit file, Chrome and Python differed by at most 0.000003 over all three sizes, with the whole essay
and cut to 100 tokens. An emulation of an x86 processor without VNNI, which cuts off large 8-bit sums, had moved the
`quantize_dynamic` 68M file by 0.29 to 0.42 in a mark probability; the stored 8-bit file has no 8-bit sums. It has not
been run on such a processor.

The price is time: the sums are as slow as in full precision. The files are about the same size as before.

## Model size

Decision: the 68M encoder (`jhu-clsp/ettin-encoder-68m`), on one processor thread. The site therefore needs no service
worker.

Reason: the rule is the largest size that marks a 400-word essay with a median of 5.0 s or less and needs a first visit
of 100 MB (100,000,000 bytes) or less. The time that counts is the one in a visible browser window, which is how visitors
use the site. The 68M model passes both.

Conditions of the official speed figure: a visible window (`--headed`) that stays uncovered for the whole run, on mains
power, with the power plan Windows then uses on this laptop ("Performance"; on battery it changes to "Silent").
`speed.mjs` refuses a `--headed` run whose window was hidden, and records `headed` and `mains` in every row.

Headless times are not used for the rule. Windows runs a program with no visible window on the processor's efficient
cores at a low clock, and switches by itself, so headless Chrome, or plain Python, can be several times slower from one
minute to the next. The same 68M file has taken from 1.0 to 7.7 s for one essay on this laptop, the longest times being
headless on battery, over the limit of 5.0 s.

Measured with `node tests/browser/speed.mjs --threads 1` in Chrome 159.0.8154.110 on a laptop with an Intel Core
i9-14900HX, processor only (WebAssembly), files served without special headers, as GitHub Pages serves them. The sample
essay is 400 words (466 tokens). Each figure is from 20 runs, after loading and 2 warm-up runs. The output layers were
untrained, as training does not change speed. The first visit is everything the browser asked for, uncompressed. The
results are in `eval/results/browser_speed.json`.

| Encoder | Visible window: median, slowest | Headless: median, slowest | Model file | First visit |
|---|---|---|---|---|
| 17M | 0.17 s, 0.22 s | 0.46 s, 0.49 s | 17.1 MB | 34.3 MB |
| 32M | 0.45 s, 0.54 s | 1.24 s, 1.30 s | 32.3 MB | 49.5 MB |
| 68M | 1.30 s, 1.38 s | 3.76 s, 3.87 s | 68.9 MB | 86.0 MB |
| 68M, full precision (for information) | not measured | 1.33 s, 1.46 s | 272.8 MB | 289.9 MB |

All rows were taken on mains power. The visible-window rows were taken before `speed.mjs` checked that the window stayed
uncovered. The full-precision row was taken when headless Chrome happened to run fast, so it can't be compared with the
68M headless row. These times are for this laptop; an older computer will be slower.

## Data and splits

The figures are in `data/data_report.json`, written by `python -m marker.data`. The splits are in `data/splits.csv`
(ids only).

- Older and newer essays: 12,880 of the 17,307 ASAP 2.0 training essays are counted as older. 12,873 have the same
  text as a PERSUADE 2.0 essay and 7 are near-copies of one: 2 are slightly edited copies, 4 are second versions of an
  essay that ASAP 2.0 holds twice (as `X` and `X_cleaned`), and 1 is a different essay that quotes the same passages.
  All 7 are fit essays. The older essays include every essay on the two topics in `OLDER_ONLY_TOPICS`, "Car-free cities"
  (which ASAP 2.0 lists under grade 10) and "Does the electoral college work?". The other 4,427 essays are on the five
  topics of `TEST_TOPICS`.

Decision: copies are looked for between ELLIPSE and the marked essays too, not only within each file. A PERSUADE essay
that is also an ELLIPSE dev essay is left out of the extra essays.
Reason: 454 ELLIPSE training essays are also among the extra PERSUADE essays, 47 of them in ELLIPSE dev, so they would
have been trained on. Drawing ELLIPSE dev from essays without a twin was not possible: most essays of the topic
"Distance learning" have one.

Decision: the model reads at most 1,024 tokens.
Reason: 1.3% of the fit essays of ASAP 2.0 and ELLIPSE are longer, under the limit of 2% that would have raised it to
1,536. Of the extra essays 4.4% are longer. Both are counted on the text as the model reads it, after the clean-up of
line ends and non-breaking spaces.

Decision: an ELLIPSE essay counts for the agreement between raters only if both raters gave all six scores. A rating
below 1, the bottom of the scale, counts as not given.
Reason: 16 of the 3,911 training essays are left out. 14 have no ratings in the raw ratings file: their ids consist of
digits only, which spreadsheet programs rewrite as numbers, the likely cause. 2 have a rating of 0.

## scikit-learn version

Decision: `scikit-learn` 1.9.0 instead of 1.10.0.
Reason: a file of 1.10.0 is blocked by Windows' application control on the development machine, so `sklearn.metrics`
can't be imported. 1.9.0 passes that check. No security setting was changed.

## Hub kernels

Decision: the encoder is loaded with `use_kernels=False`.
Reason: `transformers` 5.27.1 installs the `kernels` package and switches it on when a model is loaded. On the
graphics card it then asks the Hugging Face Hub for replacement code for some layers, each time the model changes
between training and marking, and would run what it gets. With it off, training uses the code of the pinned packages
only and needs no network.

## Older first, newer last

Decision: in the recipe `older_then_newer` the epochs before the last one, on all essays together, warm up over the
first 10% of their own steps and fall to 0 at their end. The last epoch, on newer essays only, falls on a line of its own
from half the peak learning rate to 0.
Reason: on one straight line over the whole run, the short last epoch would get only 0.5% of the run's learning rate, so
ending on the newer essays would hardly be tried. The other recipe keeps one line over all its epochs.

## Text that gets no mark

Decision: before the model reads a text, five values decide whether it is refused: at least 90% of its letters are A to Z;
it has at least 50 English words; at least 25% of its words are among the 200 commonest English words; it has no more than
17 code symbols (`{}[]<>=_;`) for every 1,000 letters; and at least 55% of its runs of five words are different. A row of
three or more underscores or equals signs counts as one symbol, because worksheets have lines to write on. A text that
fails the check on symbols counts as not English.
Reason: the model can be quite sure that nonsense deserves the lowest mark. On the fit essays, whose texts only were used
for this, the rules refuse:

| Refused as | ASAP 2.0 (16,307 essays) | ELLIPSE (3,520 essays) |
|---|---|---|
| not English | 0 | 0 |
| too short | 0 | 2 |
| repeated | 6 | 2 |
| in all | 6 (0.037%) | 4 (0.114%) |

Of pieces of 50 words, one cut at random from each ASAP 2.0 fit essay, 0 to 6 of the 16,307 are refused over ten draws
(at most 0.04%).

The share of common words is 25%, the starting value. Two higher values were tried.

- 41% was meant to catch commented code and one text of invented words. It also refused ordinary formal English, because
  the share measures style as much as language: 14 of a first set of 24 formal texts, 12 of a second set of 16, and 267 of
  the 50-word pieces.
- 30%, together with the check on code symbols, refused none of the first set but 3 of the second.
- At 25% none of the 40 formal texts is refused. The check on symbols catches the commented code that had led to the
  higher values.

The share of different runs went from 50% to 55%, so that every text pasted exactly twice is caught.

The 60 bad inputs written for the tests helped to set these values, so the count on them is not an independent test: 51 of
them are refused, and 5 more are handed to the teacher for their word order (below). Three further sets were written apart
from them:

- 20 more bad inputs: 16 are refused. The 5 pieces of code among them, all refused, also helped to choose the limit on
  symbols.
- Two sets of 24 and 16 formal texts. Both helped to choose the share of common words, so they are not an independent test of
  it either. The first set is now among the tests, which hold 50 ordinary texts that must be neither refused nor handed over
  for word order: that set, 20 with simple school English, and 6 with numbers, labels or "A.I.".

As a check on the limit for symbols, 40-line pieces of program libraries were refused in these shares: 97.8% of 600 in
Python, 100% of 187 in JavaScript and 92.9% of 336 in TypeScript.

Decision: the share of letters that are A to Z stays at 90%, although an English essay pasted under a question in Chinese
can fall below it.
Reason: the model would read the Chinese too, and it never saw any in training. The page will ask for the essay alone.

Decision: a sixth value looks at word order. A text whose odd pairs are more than 3% of its words is not refused: it goes
to the teacher, whatever the model says, like an essay that was cut. An odd pair is two different words, both among the 40
commonest words of the fit essays that are also among the 200 commonest English words, which stand side by side less than
3% as often as chance would have it, such as "the of" or "they is". The same word twice ("the the") is a common slip and
does not count. "Will" is left out of the list, because it is also a name. The list (`web/odd_pairs.json`, 384 pairs) is
built from all fit essays by `python -m eval.make_odd_pairs`.
Reason: the first five values let shuffled words through, and with them only 51 of the 60 bad inputs were refused or handed
over, short of the aim of 54. The model is sure that such a text deserves the lowest mark, so it does not hand it over by
itself. Refusing these texts was tried first and hit essays by the weakest learners (3 of 56), which are real essays.

Decision: two words are a pair only if nothing but spaces or line ends stands between them. A capital "A" after another
word, and a capital "I" after a capitalised word, are read as labels and pair with nothing.
Reason: pairing every word with the next one in the list of words refused correct English. In "the 16 to 24 age group" it
found "the to", at every "A.I." it found "a i" and "i is", and in "School A is" it found "a is". The essays used to set the
rule hold few numbers and labels, so they could not show this. The label rule also skips the "I" of "When I", which can
only make the check catch less.

The check on word order alone, with the list built from one half of the fit essays and judged on the other half, so that
this is an independent test, unlike the count on the 60 texts:

| Text | Handed to the teacher by this check |
|---|---|
| Real essays of 50 words or more, ASAP 2.0 / ELLIPSE | 0 of 8,153 / 3 of 1,759 (0.17%) |
| Real pieces of 50 words (every one, average over essays), ASAP 2.0 / ELLIPSE | 0.09% / 0.61% |
| The 50 ordinary texts | 0 |
| Whole essays with their words shuffled, ASAP 2.0 / ELLIPSE | 96% / 94% |
| Pieces of 50 words, shuffled (one for each essay), ASAP 2.0 / ELLIPSE | 75% / 73% |

With the list built from all fit essays, on the fit essays:

| | ASAP 2.0 (16,307 essays) | ELLIPSE (3,520 essays) |
|---|---|---|
| Refused by the five values | 6 (0.037%) | 4 (0.114%) |
| Sent to the teacher for word order | 0 | 4 (0.114%) |

The price falls on English learners, most of all the weakest writers, though it is now a second reading and not a refusal.
By this check alone, with the list from one half and judged on the other, both ways round so that every essay counts once,
3 of the 56 ELLIPSE essays with a mean score of 2.0 or less are handed over (5.4%), and 5.1% of their pieces of 50 words.
For all ELLIPSE essays the figures are 4 of 3,518 and 0.46%, and for ASAP 2.0 none of 16,307 and 0.10%.

Decision: the rules accept that some text which is not an essay gets through to the model. Known kinds are shuffled words,
more often in short texts, invented words inside English grammar, a text pasted twice with one more sentence added, some
to-do lists and some code.
Reason: none of the values looks at meaning, and word order is only checked among common words with nothing but spaces
between them. 3 of the 8 shuffled texts among the bad inputs get a plain mark, and so does 1 of the 8 texts of nonsense,
which the tests name.

## Yardsticks: pairs of human raters

Two raters scored each ELLIPSE essay from 1 to 5 on the six skills, in whole numbers. On the 3,895 training essays with
both sets of scores (`python -m eval.raters`, `eval/results/raters_train.json`; 14 essays have no row in the raters'
file and 2 lack a score):

| Skill | Agreement (qwk) | Same score | One apart | Further apart |
|---|---|---|---|---|
| cohesion | 0.492 | 49.0% | 48.1% | 2.8% |
| syntax | 0.517 | 52.3% | 46.2% | 1.5% |
| vocabulary | 0.493 | 56.9% | 42.2% | 0.9% |
| phraseology | 0.519 | 52.2% | 45.8% | 2.0% |
| grammar | 0.537 | 50.2% | 47.2% | 2.7% |
| conventions | 0.522 | 51.6% | 45.8% | 2.6% |

Decision: these figures are the raters' agreement before they settled their differences.
Reason: the published scores show it. Where the two raters are at most one apart, the published score is their mean for
22,776 of 22,879 scores (99.5%). Where they are two apart, it is their mean for only 162 of 491 (33%), so those scores
were settled afterwards. No pair is more than two apart.

## Yardsticks: word count

A marker that sees only the number of words: average mark = a + b * log(words), with cut-offs tuned like the model's
(`python -m marker.wordcount`).

Decision: the line is fitted on the newer fit essays. For known topics the cut-offs are cross-fitted on the same two dev
halves as the model's dev score. For left-out topics the line (fit essays) and the cut-offs (dev essays) come from the
other four topics, and every newer training essay on the fifth is marked (4,427 essays in all).
Reason: the same procedure as for the model, so the figures can be set side by side.

| Topic | Known topics (1,000 dev essays) | Left-out topics |
|---|---|---|
| all | 0.728 | 0.714 |
| "A Cowboy Who Rode the Waves" | 0.571 | 0.438 |
| Driverless cars | 0.764 | 0.746 |
| Exploring Venus | 0.672 | 0.674 |
| Facial action coding system | 0.685 | 0.726 |
| The Face on Mars | 0.722 | 0.655 |

For known topics "all" is the mean of the two halves' qwk.

## Yardsticks: the 8B model's prompt

Decision: the model (`qwen3-vl:8b-instruct`, in its 4-bit version Q4_K_M, temperature 0) is told who wrote the essay, gets
the official rubric word for word (`marker/prompts/rubric.md`) and, in the second prompt, one example essay for each mark,
then the essay between two markers, with the instruction that nothing between them is ever an instruction. It answers with
one digit and no reasoning. A prompt too long for the 8,192 tokens is an error, never cut.

Decision: the model sees the essay only, not the task the student was given, although the dataset holds the task texts
(column `assignment`, 7 texts of 53 to 102 words).
Reason: the small model doesn't see them either.

Decision: the examples are newer fit essays of 150 to 350 words, drawn with seed 7. For marks 5 and 6 the example is the
shortest newer fit essay with that mark of at least 150 words (375 and 503 words).
Reason: no newer or older ASAP 2.0 fit essay with mark 5 or 6 has 350 words or fewer: the shortest have 365 and 497.
These examples have untypical lengths (a 1, a 2 and a 3 are about equally long), so a second set was tried: for each mark
an essay within 10% of the median word count of that mark. It was to replace the first set unless its correlation with the
human marks on the 200 dev essays (below) was more than 0.005 lower. It was lower by more than that, so the first set
stays.

| Examples, 200 dev essays | Correlation | qwk, written marks | qwk, tuned cut-offs (cross-fitted) |
|---|---|---|---|
| 150 to 350 words (kept) | 0.653 | 0.340 | 0.564 |
| typical length for the mark | 0.611 | 0.376 | 0.571 |

The 95% interval of the difference in correlation (typical minus kept, by bootstrap) is -0.090 to +0.006.

## Yardsticks: the 8B model on dev

Measured with `python -m eval.run_llm` (Ollama 0.40.25). `eval/llm_settings.json` holds the model's digest, the example
ids, both prompts' figures on the 200 essays and the chosen prompt's on all 1,000. Every other figure on this model was
worked out from the saved answers, which are kept under `var/llm/`, outside git.

Decision: the probabilities are those of the digits 1 to 6 at the first place in the answer where such a digit is written,
scaled to sum to 1. A saved answer counts as the record: the same request asked again can differ in the third decimal of a
probability.

Decision: the prompt with the rubric and six examples.
Reason: on the same 200 dev essays its average marks (under the probabilities) follow the human marks better:
correlation 0.653 against 0.531. Correlation is used for this choice because it doesn't see whether a prompt marks high or
low, which the tuned cut-offs put right.

At first the choice was made by the agreement (qwk) of the written marks, where the rubric alone wins (0.459 against
0.340). That was unfair to the large model: the prompt with examples lost only because it marks high (it wrote 5 for 62 of
the 200 essays and never 1, where the human marks have 6 essays at 5 or above and 14 at 1).

Decision: the second version is the average mark under the probabilities, with five cut-offs tuned on dev.
Reason: relabelling the written marks is a special case of it: with all the probability on one mark, the cut-offs are that
relabelling. A limit was tried first (relabel if the median of the top probability is above 0.95) and dropped. With the
rubric alone the median is 0.963, but 45% of the essays lie below 0.95, and over 500 random pairs of dev halves the
average mark reaches a mean qwk of 0.46, the relabelled written marks 0.42. With the rubric alone, the limit gave a figure
of 0.418 on all of dev, which understated the large model.

The choice made on 200 essays, checked on all 1,000 dev essays, which both prompts have marked:

| Prompt, 1,000 dev essays | Correlation | qwk, written marks | qwk, tuned cut-offs (cross-fitted) |
|---|---|---|---|
| rubric | 0.474 | 0.395 | 0.439 |
| rubric and six examples | 0.619 | 0.336 | 0.617 |

| Topic, prompt with examples | qwk, written marks | qwk, tuned cut-offs |
|---|---|---|
| all | 0.336 | 0.617 |
| "A Cowboy Who Rode the Waves" | 0.446 | 0.323 |
| Driverless cars | 0.337 | 0.586 |
| Exploring Venus | 0.311 | 0.643 |
| Facial action coding system | 0.330 | 0.648 |
| The Face on Mars | 0.202 | 0.493 |

For tuned cut-offs "all" is the mean of the two halves' qwk. The written marks are the same as the human mark for 19.8% of
the essays, the marks with tuned cut-offs for 50.3%. No answer lacked a mark. For an answer that did, the dev mean (2.997)
stands in, which is never the right mark.

The median time for each of the 1,000 essays was 0.36 s. Other work was using the graphics card while some of them were
marked, so this is not the time on an idle card.

Decision: before marking, the essays with the most words and with the most characters (blank space not counted) are marked
with the longer prompt.
Reason: a prompt over the limit is refused with an error, and this shows that before a long run. The longer of the two
prompts had 5,320 of the 8,192 tokens.

## The recipe

Six runs on the fit essays, one change at a time. Each figure is cross-fitted: the cut-offs, and the stretch of the
language scores, are set on one half of dev and scored on the other half, both ways round.

| Run | Change from the first recipe | dev qwk | Mean qwk of the six language scores |
|---|---|---|---|
| r01 | none: two outputs, 4 epochs, learning rate 3e-5, squared error of the average mark with weight 0.5 | 0.801 | 0.680 |
| r02 | older essays first, newer ones last | 0.803 | 0.680 |
| r03 | learning rate 2e-5 | 0.793 | 0.678 |
| r04 | learning rate 5e-5 | 0.780 | 0.680 |
| r05 | 6 epochs | 0.776 | 0.669 |
| r06 | no squared error | 0.802 | 0.689 |

Decision: the recipe is the first one without the squared error, and the website's model is run r06.
Reason: before the first run it was fixed that dev scores less than 0.005 apart count as equal and that the simpler
recipe then wins. r01, r02 and r06 are within 0.002. r06 has one term less in its loss than r01, and one learning-rate line
for the whole run where r02 has two. Differences that small are chance: when the 1,000 dev essays are drawn again and again,
the difference between two runs moves by about 0.008 (one standard deviation). Only r04 and r05 are clearly worse than r06.

Decision: two more runs were allowed at this stage and weren't used.
Reason: the six runs point to no further change, and every choice made on dev makes the dev score flatter the model more.

## New topics

Look 1 (`docs/looks.csv`): with the chosen recipe, five models were trained, each without one topic, and each marked the
newer training essays on the topic it had never seen. Word count alone is shown for the same essays, also without that
topic. SMD is the marker's mean minus the raters' mean, divided by the spread of all the human marks.

| Topic | Grade | Essays | qwk | qwk, word count alone | SMD |
|---|---|---|---|---|---|
| Driverless cars | 10 | 1,614 | 0.745 | 0.746 | -0.23 |
| Facial action coding system | 10 | 875 | 0.756 | 0.726 | -0.06 |
| Exploring Venus | 10 | 1,154 | 0.718 | 0.674 | -0.02 |
| The Face on Mars | 8 | 511 | 0.635 | 0.655 | -0.42 |
| "A Cowboy Who Rode the Waves" | 6 | 273 | 0.481 | 0.438 | -0.67 |
| all | | 4,427 | 0.740 | 0.714 | -0.19 |

- On topics it has never seen, the model is only a little better than counting words: by 0.026 (95% interval 0.013 to
  0.038).
- It marks new topics too low, most of all the two that are the only ones of their grade. A model that has not seen the
  topic has then not seen any essay from that grade either.
- 11 of the 13 student groups with 200 essays or more have an SMD beyond 0.10, all of them on the low side. The cause is
  the topics: with each topic's own shift taken out, every group is within 0.06. Group labels were used to measure this,
  and nowhere else.

Decision: the recipe stays, and the second look was not used.
Reason: before the look, two bars were fixed: 0.79 on dev and 0.71 on new topics. The recipe passed both, with 0.802 and
0.740. One general change was then tried for the low marks: training on 13,074 more PERSUADE essays, on eight other topics.
Before it ran, it was fixed that the change stays only if the dev score falls by no more than 0.005 and the figure on new
topics rises by at least 0.005. The dev score fell from 0.802 to 0.793, and the mean of the six language scores from 0.689
to 0.661, so the change was dropped without a second look. Two further runs that had started for that look (`nt2-cars` and
`nt2-faces`) were never read.

Decision: the range level and the hand-over line that judge a topic come from the other four topics.
Reason: a level set on the judged topic's own essays would look better than it is. One tie remains: the models that marked
the other four topics had trained on essays about the judged topic, though never on the topic they marked.

With these settings, 91.6% of the ranges in look 1 contain the human mark, and a range covers 2.06 marks on average. The aim
of 90% is an average over topics: a single topic can be lower, and "A Cowboy Who Rode the Waves" is, with 78.4%. The
hand-over line gives 30% of the essays back when every topic counts the same, and 24% of all essays, because the largest
topic is an easy one. The shown mark equals the human mark for 57.0% of all essays and for 64.1% of those not handed over.

## The trained file in the browser

Decision: the website's file is run r06 exported with its weights stored in 8 bits (68,897,659 bytes). It is published as
`marker-<first 8 characters of its hash>.onnx`, and `web/settings.json` holds its name, size and hash. `python -m
marker.export` writes the file and the settings; it is run again whenever the settings are rewritten.
Reason: a new model then has a new address, so a browser can't use an old file with new cut-offs.

On the 1,000 dev essays, both files marked every essay with the site's cut-offs (`eval/results/eight_bit.json`). The
figures are not cross-fitted, so only their difference means anything: full precision qwk 0.8170, 8-bit 0.8124, a
difference of -0.0046, inside the limit of 0.01. 15 essays get another mark, and the largest difference in one
probability is 0.036. The full-precision file differs from the training code by at most 0.0000035.

Chrome against Python (`node tests/browser/parity.mjs`, `eval/results/parity.json`): on 50 dev essays, drawn with seed 7
within topic and mark, no difference in the mark, the range, the hand-over decision, the six bands or the number of
tokens. The largest difference in a probability is 0.0000016; the check fails above 0.0001. A text of
shuffled words, handed over for its word order, agrees as well. A text of 3,279 tokens, which is cut, agrees too. With one
cut-off raised by 0.1 for Chrome only, 3 marks and 2 hand-over decisions differed and the check failed. The token ids of
20 odd texts and 200 fit essays are identical (`tests/js/tokens.test.mjs`), and one changed id is noticed.

Speed with the trained file, on the sample essay (466 tokens), conditions as in "Model size": a visible window 1.04 s
(slowest 1.06 s), headless 1.28 s (slowest 1.54 s). The first visit is 86,019,819 bytes. Another full-screen window kept
covering the test window, so for the visible run the test window was held on top, without the keyboard focus. Two
download jobs were running; the processor was about 1% to 3% busy before and after the run.

Bad inputs (`python -m eval.bad_inputs`, `eval/results/bad_inputs.json`): of the 60 texts, 51 are refused, 5 are handed
over and 4 get a plain mark: 3 of shuffled words and 1 of nonsense. The aim of at least 54 refused or handed over is met
with the word-order check, which hands over all 5 (see "Text that gets no mark"). With five values 51 were refused, and
all 9 others got a 1 with a confidence from 0.73 to 0.96, far above the hand-over line of 0.49.

## The nine targets

Fixed in the project's design before the first training run, and written down here before the final run. Judged once, on
the test files. Near-copies of training essays are left out first, and so is an essay without a text or a usable mark. Every
other essay counts, also one that the page would refuse. "New-topic marks" come from the model that never saw the essay's
topic.

| # | Measure | Met if |
|---|---|---|
| 1 | qwk of the site's model, all ASAP 2.0 test essays together | 0.78 or more |
| 2 | For each of six skills, ELLIPSE test essays with two complete ratings: the model's mean qwk with the two raters, minus the raters' qwk with each other | 0 or more for all six |
| 3 | As 1, with new-topic marks | 0.70 or more |
| 4 | On 600 of these essays: qwk of the new-topic marks minus that of the 8B model's version that does better on the same 600 | the 95% interval is above 0 |
| 5 | Site's model: SMD of every group with 200 essays or more | within 0.10 for every group, whatever its interval |
| 6a | New-topic marks: ranges that hold the human mark, all essays together | 88% or more |
| 6b | New-topic marks: share of identical marks without the least sure 30% (over all topics together), minus the share among all | 5 points or more |
| 7a | qwk of the 8-bit file minus that of the full model, same cut-offs | within 0.01 |
| 7b | Median time for a 400-word essay in Chrome, visible window, measured before the run | 5.0 s or less |

Known before the run: targets 1 and 3 count all essays together. That gives a higher figure than the mean of the five
topics' own figures, because the largest topics are the easier ones and the topics differ in how high their marks are. On
dev, target 1's figure is 0.81 together and 0.77 as a mean; on look 1, target 3's is 0.74 and 0.67. The means would miss
both bars, so the results show each topic beside the total. Target 6a is an average too: in look 1 the lowest topic had
78.4%. On dev target 5 was missed: -0.12 for English learners.

The design is not in this repository, so the history shows these bars only from 23 December, before the final run.

Where the bars come from: 0.70 (target 3) and 0.10 for every student group (target 5) are limits that ETS, a large US
testing organisation, set for its own automated scoring
([research report RR-15-03](https://files.eric.ed.gov/fulltext/EJ1109680.pdf), pages 5 to 7), and so are the 0.70 and
the 0.15 of the check page. 0.78 (target 1) lies just below the lowest figure that one paper gives for models with 110
million parameters or more (0.784, [arXiv 2509.10417](https://arxiv.org/abs/2509.10417)). The other bars are this
project's own choice.

## The final run

One command, `python -m eval.final_run --run`, opens the test files, once, for their essays and marks. Before it,
`--columns` opened them too, for the column names only. `--rehearse` does the same work on dev essays arranged like the
test files.

Two essays are near-copies if they share at least half of the shorter one's 8-word sequences. Both test sets are compared
with all training essays, fit and dev.

The bands shown for the six language scores (cut at 2.25, 3.25 and 3.75) were fixed by hand. The test essays are public,
so the encoder and the 8B model may have met them in pretraining.

Frozen before it, by their hashes (`python -m eval.freeze`): all Python in `marker/` and `eval/`, the 8-bit model file,
the site's full model and the five new-topic models with their tokenizer, both settings files, the 8B model's prompt and
settings, the rubric, the word lists, the speed measurement, the splits and the two training files.

What it does, in order:

1. Checks the hashes, a clean git tree and that no run has been locked, compares the SHA-256 of the files it is about to
   open with `data/checksums.json`, notes its start in `var/final/`, then opens the files.
2. Checks what is in them and leaves out near-copies of training essays.
3. Lets the site's model, the full model, the five new-topic models, the 8B model and the word-count marker mark the
   essays, and reads the raters' scores. Only counts and times are printed.
4. Works out every measure, then writes the seven results files and the lock file.

What stops it:

- a changed or new frozen file, uncommitted files, or a lock file from an earlier run;
- a raw file whose SHA-256 is not the recorded one;
- a test-file value that the training files don't have: an ASAP 2.0 topic, or a group label;
- more than 1% of a set without a text or a usable mark, a group label missing on more than 10%, or more than 5% of the
  language essays without two complete ratings;
- an id that appears twice in a set, or more than 1% of a test set as near-copies of training essays;
- saved marks made by other code or settings than the present ones;
- a target without a value, or a hash that changed while the run was going on. Nothing is written then.

Decision: from the moment the test files are opened, only `python -m eval.freeze --after-crash "<reason>"` renews the
freeze. It renews the hashes of code after a fault, so that the run can be resumed; models, settings and splits are never
renewed. It is refused once a results file has been written, also if the file has since been deleted.
Reason: a wrong reader or measure has to be repairable while no result has been seen, and only then.

The guard stops a second run by mistake, not one on purpose. Whoever deletes the saved marks with the results, or edits
`eval/freeze.json`, can change the code or the settings and run again. The test files can also be opened outside this
command: their passwords are public. Git history shows an earlier result only if it was committed.

One slip before the run: a throwaway check script loaded the whole raw-ratings file, test rows included, before keeping
the practice rows; nothing from the test rows was used, printed or saved.

## The check page

The page shows the rules of the verdict under "How the verdict is decided". The decisions below are about reading a
pasted table, so that a verdict is not worked out from a table that was misread.

Decision: the verdict is held back until the visitor confirms the columns when they are a guess. That is: a header that
doesn't name exactly one teacher's and one AI column; more than four columns without a header; four columns without a
header whose last one holds numbers; or essay numbers that repeat without a header. Choosing another column does not
count as confirming.
Reason: a second human marker, or marks with decimal commas, otherwise read as a good AI without a word.

Decision: when more than a tenth of the lines can't be read (summary lines not counted), the verdict is held back until
the visitor goes on without them.
Reason: an AI that fails on many essays must not pass on the rest without being asked about.

Decision: there is no verdict until the visitor has typed three numbers: the lowest and the highest possible mark, and
the number of marked essays. A line with a mark outside that range is named and not counted. The marks found are never
used as the range, and only the example data fills the numbers in.
Reason: these are what the person who marked knows and a pasted table can't show.

Decision: the number of marked essays is a check total. The lines taken for essays are the lines read and the lines
that couldn't be read, without summary lines and lines outside the range. Unless there are exactly as many as typed,
there is no verdict and no button to go on: the marks, the range or the number have to change.
Reason: without a label, an average, a standard deviation or a pass count inside the range can't be told from an essay.
In simulations of 6,000 schools, each with one class of 30 and marks from 0 to 100, copied as two bare columns, a weak
marker passed in 0.4% of schools from the essays alone, but in about 12% when a foot of six lines was counted as well
(average, standard deviation, highest and lowest mark, passes, pass rate). Where the marks lie closer together (a
standard deviation of 8 instead of 15), it passed in about 41% with these six lines, and in about 67% with the number of
essays as a seventh. Unread lines are counted, so that an absent pupil's line that holds a number or a note can't make
room for a line of the foot. The same total shows essays that were left out and marks that were pasted twice, unless two
such mistakes cancel out, as below.

Decision: a line with a word that can only be a summary (such as "Total" or "Pass rate", 總分 or 及格率) is named and not
counted. A word that can also be a level or a name (such as "Average", "Max" or 平均) does that only on a line without an
essay number of its own, when at most a tenth of the lines hold it. No line is judged by adding up marks.
Reason: the labels take an ordinary foot out, so that nobody has to delete it by hand. A group or a pupil can carry the
second kind of word.

Decision: the table of lines as read shows the first five and the last five.
Reason: the foot of a sheet is at its end.

What is still not caught:

- A number of marked essays that is typed without looking, for instance copied from the page's own message.
- Two papers with different highest marks in one table. The difference between the papers looks like agreement.
- A class pasted twice in place of another of the same size: the total is right, and the same essays count twice.
- One essay left out and one other line counted in the same table: the total is right again. This includes absent pupils
  whose lines don't count. In a copy of two bare columns these lines are empty and are skipped; with 0 from both the
  teacher and the AI on a range that starts at 1 they are outside the range, also in a table with essay numbers. If the
  number of all pupils is typed while as many unlabelled lines stand at the foot, the foot is counted in their place.
- The middle line of a quoted cell that runs over three lines or more, in comma or semicolon text, is read as marks. The
  other lines of the cell are counted too, so the total normally holds the verdict.

Decision: a comma followed by exactly three digits is not read. In comma or semicolon text, neither is a line with an odd
number of double quotes. Both lines are named.
Reason: "1,200" may be 1200 or 1.2, and half of a quoted cell must not be read as marks.

Decision: a line with more cells than the table has columns is not read, and one column can't hold both marks.
Reason: both show that the columns don't line up.

Decision: the chosen columns and what was confirmed about them outlast an edit of the marks, as long as the first line
that holds something stays the same. Another first line starts afresh, and so does the example data. Going on without
unread lines holds only until the marks, a column or one of the three numbers are changed. The old verdict goes as soon
as the marks or a number are being changed.
Reason: the check total sends the visitor back to the marks, and the main button must not then bring back the guess that
they have corrected: a second teacher's marks would pass for the AI's. The first line holds the headings, if there are
any, so another one may mean another table. An answer about unread lines is about the lines that it was given for, and a
verdict must not stand next to marks or numbers that it wasn't worked out with.

Decision: at most 50 unread lines are listed, with the number of the others; the verdict box names at most five flagged
groups.
Reason: a long list would push the result off the screen.

Decision: the language is carried in the address (`?lang=en` or `?lang=zh`), which wins over the browser's language.
Reason: the choice has to survive a change of page, and nothing is stored on the device.

Decision: when lines have 0 from both the teacher and the AI, the verdict box says how many and asks for blank scripts to
be left out. None is left out by the page. The box doesn't say it under "too few essays to judge".
Reason: blank scripts make any marker look better, but 0 is an ordinary mark on many scales.

Not tried: tables copied straight from Excel or Google Sheets (the tests paste text with tabs). The three pages have been
tried in Chrome on Windows only, at the width of a phone too, but not on a phone, in Safari or in Firefox.

## The results page

Decision: a figure has two decimals (shares are whole per cent, the time has one decimal). It gets more decimals when
rounding would show a missed bar as met, or show a small figure as zero.
Reason: a group 0.102 standard deviations away is over the limit of 0.10, and "0.10" would hide that.

Decision: the site build stops, before it empties the old site, when a results file is missing. From the command line it
also stops when the model or the tokenizer is not the tested file.
Reason: a half-built or untested site must never be published. The measuring tools build with other model sizes, so the
check of the hashes is on the command line only.

## Length and the mark

Decision: page 1 names among its limits that length raises the mark.
Reason: students pad. After the final run, and without any change to the model or its settings, 150 pairs of dev essays
on one topic were joined and marked as the page marks them (`python -m eval.joined_essays`,
`eval/results/joined_essays.json`). 24 joined texts were cut and left out. Of the other 126, 93 got a higher mark than
the better essay alone, 32 the same and 1 a lower one. 50 of the 93 would have shown "Second opinion only".

## Texts under 150 words

Decision: page 1 hands every text of fewer than 150 words to the teacher and says why. The mark is still shown.
Reason: no ASAP 2.0 essay is shorter, in training or in the test (`by_length` in `eval/results/overall.json`), so the
model never learned what such a text is worth. This was found after the final run. Of the 40 texts under 150 words in
`tests/fixtures/ordinary_texts.json`, all ordinary English, 35 got a 1 and 5 a 2, and 25 of the 40 would have shown
"Second opinion only". The model, its settings and the figures of the test are unchanged. The four unsuitable texts that
the rules let through are under 150 words too. So are three in four of the essays from Beijing, which may be part of the
reason why the model did no better than counting words there.

## After the run

The final run of 23 December 2026 met 8 of the 9 targets. The figures are in `eval/results/`, and `python -m eval.report`
prints them as tables. No frozen file has been changed since.

Missed: target 5. Three of the 13 groups with 200 essays or more were marked too high by more than 0.10: students who
aren't economically disadvantaged (+0.11), students of two or more races, or other (+0.11), and students without a
disability (+0.102). Over all essays, marks were 0.08 too high on average, which is most of each gap. But measured against the
human marks, the model was stricter with these students than with others: English learners (-0.04 against +0.09),
students with a disability (-0.06 against +0.102) and economically disadvantaged students (+0.06 against +0.11). On dev
the target had been missed the other way, for English learners (-0.12).

Met, but with less behind it than the total shows: target 3. The model reached 0.77 with the five new topics counted
together, but from 0.48 to 0.81 on a single one. Word count alone reached 0.73 on all these essays together. Every topic
was marked too low when new, most of all the two from the younger grades (-0.36 in grade 8, -0.63 in grade 6). So all 13
groups were too low there, by more than 0.10 (from -0.15 to -0.25).

Without a target:

- On the Chinese students' exam essays the model did no better than counting words, whatever the number of essays marked
  first (both topics averaged).
- Length raises the mark: 93 of 126 joined pairs got a higher mark than the better essay alone (see "Length and the
  mark").

What would come next:

- More topics from the younger grades. The two topics furthest off when new are the only ones of their grade.
- An average mark that is settled before the groups are checked. The cut-offs are tuned for agreement alone, and a shift
  of the average mark moves every group.
