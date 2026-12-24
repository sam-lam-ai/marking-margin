# Model card: Marking Margin

A small model that gives an English essay a mark from 1 to 6 and scores for six language skills. It is a second opinion
beside a teacher, never the only marker. The [README](README.md) describes the project.

| | |
|---|---|
| File | `marker-3711b673.onnx` (68,897,659 bytes), in the [release `model-v1`](https://github.com/sam-lam-ai/marking-margin/releases/tag/model-v1) with its two tokenizer files |
| SHA-256 | `3711b67361b4b471a660d177af7877d6f038ec4b813cfe25f8d9aaecc3b007f0` |
| Base model | [Ettin encoder, 68 million parameters](https://huggingface.co/jhu-clsp/ettin-encoder-68m) (MIT licence) |
| Format | ONNX. The weights are stored in 8 bits, and the sums run in full precision |
| Input | One essay's text and nothing else, at most 1,024 tokens (a 400-word sample essay has 466) |
| Output | `probs`: a probability for each mark from 1 to 6. `language`: six raw values, for cohesion, syntax, vocabulary, phraseology, grammar and conventions |
| Licence | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) for the model, MIT for the code |

**Meant for:** a second opinion on English essays by secondary-school students, read by a teacher together with the range
and the advice; and research on marking.

**Not meant for:** a grade, an exam or any decision about a student; marking without a teacher; use by students alone;
other languages; stories and other writing that doesn't argue a point from given texts; text under 150 words. No essay
behind the overall mark is shorter: the site hands such texts to the teacher, and refuses those under 50 words. A school
should test it on its own students' marked essays first.

## How to use it

The file gives probabilities, not a mark. The borders between the marks, the range level and the hand-over line are in
`web/settings.json`, and the rules for text that should get no mark are in `marker/textrules.py`. Use them together, from
the project folder, with the packages in `requirements-train.txt` and the release's three files in `var/release/`:

```python
import json
from pathlib import Path

from marker.decode import Settings, decide
from marker.infer import OnnxMarker
from marker.textrules import count_words, odd_order, refusal

live = json.loads(Path("web/settings.json").read_text(encoding="utf-8"))
settings = Settings(*(live[key] for key in ("cuts", "level", "handover_line", "stretch", "bands")))
marker = OnnxMarker("var/release/marker-3711b673.onnx", "var/release")

text = Path("essay.txt").read_text(encoding="utf-8")
if reason := refusal(text, live["rules"]):
    print("no mark:", reason)
else:
    raw = marker.raw(text)
    ask = raw.cut or odd_order(text, live["rules"]) or count_words(text) < 150
    print(decide(raw.probs, settings, cut=ask))
    # for example Decision(mark=4, low=3, high=4, confidence=0.645..., hand_over=False)
```

## Training

- **The mark:** 16,307 essays of ASAP 2.0, by US students in grades 6, 8, 9 and 10, on seven topics, marked 1 to 6. Every
  essay argues a point from texts that the student was given. Older and newer essays were marked to different standards,
  so each kind had an output of its own. The file holds the newer one.
- **The language scores:** 3,520 essays of ELLIPSE, by English learners in US schools, scored 1 to 5 by two raters.
- **The settings** were tuned on 1,000 other ASAP 2.0 essays and 391 of ELLIPSE. The range level and the hand-over line
  come from 4,427 training essays, each marked by a model trained without its topic.
- **Never used for training:** the students' background, the task they were given, or the essays from Beijing below.

## Results

One run on test files that no choice was based on, 23 December 2026. Brackets are 95% intervals. "Agreement" is quadratic
weighted kappa: 1 is perfect, 0 is chance.

| Measure | This model | Beside it |
|---|---|---|
| Agreement with the human marks, topics it trained on (7,411 essays) | 0.81 (0.81 to 0.82) | Counting words alone: 0.73 |
| The same, new topics | 0.77 (0.76 to 0.78) | 0.48 to 0.81 on a single topic. Counting words alone: 0.73 |
| Ranges that hold the human mark, new topics | 92% | They cover 2.05 of the six marks on average. Lowest topic: 80% |
| Essays handed to the teacher, new topics | 27% | Without the least sure 30%, the same mark went from 57% to 64% |
| Six language scores, agreement with one rater (2,571 essays) | 0.56 to 0.61 | The two raters with each other: 0.47 to 0.52 |
| Exam essays by high-school students in Beijing (13,270), once teachers have marked 200 | 0.64 | Counting words alone: 0.66 |
| Time for a 400-word essay | 1.0 s | One laptop, Chrome 159, visible window, one thread, mains power, 23 December 2026 |

The model met 8 of its 9 targets, which the [README](README.md) lists, and missed the one on student groups (below). All
figures for this model come from the published file itself, except those for new topics.

### By topic

| Topic (US school grade) | Essays | Agreement, trained on | Agreement, new | Average difference, new | Ranges that held, new |
|---|---|---|---|---|---|
| Driverless cars (grade 10) | 2,670 | 0.80 | 0.76 | -0.16 | 93% |
| Facial action coding system (grade 10) | 1,840 | 0.82 | 0.81 | -0.06 | 95% |
| Exploring Venus (grade 10) | 1,457 | 0.79 | 0.76 | -0.09 | 91% |
| The Face on Mars (grade 8) | 918 | 0.71 | 0.61 | -0.36 | 87% |
| "A Cowboy Who Rode the Waves" (grade 6) | 526 | 0.69 | 0.48 | -0.63 | 80% |

"New" means marked by a model trained without the topic. The average difference is the model's mean mark minus the mean
mark that people gave, in standard deviations of all human marks. Counting words alone reached 0.73 on all new-topic
essays together; it was not worked out for each topic.

- **The totals flatter the model,** which does best on the largest topics. As plain means of the five topics, agreement is
  0.76 (target 0.78) and, on new topics, 0.69 (target 0.70).
- **New topics are marked too low,** by 0.18 on average. The training data has one topic from grade 6 and one from grade
  8, so the models tested on those two had learned no marks from that grade. Expect shifted marks on other tasks.
- **The ranges** are set to hold the human mark nine times in ten as an average over topics. A single topic can be lower.

### What the comparisons can't show

- **Qwen3-VL 8B** (`qwen3-vl:8b-instruct`, an open model in a 4-bit version) saw the marking guide, six marked examples
  and the essay, but not the task, and answered with one digit. It was used as it came, with no training on this dataset.
  On the same 600 new-topic essays its average mark with tuned borders reached 0.63 and the mark it wrote 0.34, against
  0.74 for this model. Counting words alone beat it too, with 0.69. That is one model in one set-up, not AI marking in
  general.
- **Two human raters** agreed with each other at 0.745 on older ASAP 2.0 essays and at 0.659 on newer ones
  ([paper on the dataset](https://zenodo.org/records/14781349)), before they settled their differences. This model is
  compared with the settled mark, so the two aren't like for like. On the language scores it is compared with single
  raters, and has an advantage: it learned from averaged scores, which are steadier.
- **Better results exist.** The winners of the 2024 Kaggle competition on these data reached 0.841 on about 70% of the
  same test essays
  ([private leaderboard](https://www.kaggle.com/competitions/learning-agency-lab-automated-essay-scoring-2/leaderboard)),
  against 0.813 here. Several large models combined reached 0.8878 on 1,731 other essays from the dataset
  ([arXiv 2510.22830](https://arxiv.org/abs/2510.22830)); that is not like for like.
- **Other published models,** of 110 million parameters or more, reached 0.784 to 0.798 on the same test file
  ([arXiv 2509.10417](https://arxiv.org/abs/2509.10417), Table 2; 7,421 essays, of which 10 near-copies of training essays
  are left out here). The paper doesn't say how its overall figure is worked out.
- **The essays from Beijing** are short letters and e-mails to a friend, on two exam topics. Most are shorter than any
  essay that the marks were learned from. They were a test only: none was used for training, only totals are published,
  and there was no target. With both topics averaged, counting words did slightly better at every number of essays
  marked first, from 20 to 200.

### How it was tested

- **New topics.** These figures come from five sister models, for measuring only. Each was trained without one topic and
  marked only that topic. The range level and the hand-over line that judge a topic come from the other four topics. The
  models that marked those four had trained on essays about the judged topic, though never on the topic they marked.
- **One run.** Every choice was made on practice essays. Then the Python code in `marker/` and `eval/`, the models, the
  settings, the word lists, the training files and the 8B model's prompt were frozen by their hashes, and one command
  opened the test files for their essays and marks, once. Before that, they had been opened for their column names only.
  Nothing was repaired between the freeze and the run.
- **What that can't show.** The guard stops a second run by mistake, not one on purpose: whoever deletes the results and
  the saved marks can change the settings and run it again. The test files' passwords are public. So are the essays, and
  the base model and the 8B model may have met them in their earlier training.
- **One slip.** Before the run, a check script loaded a file of raters' scores that also held those of the test essays.
  Nothing from them was used, printed or saved.
- **The same file in the browser.** On 50 practice essays, Python and Chrome gave the same mark, range, bands and advice.

## Student groups

The average difference is worked out as above, on topics the model trained on. Above 0 means marked higher than by people.
The target was within 0.10 for every group with 200 essays or more. **Three of the 13 groups missed it, all marked too
high.** Over all essays, marks were 0.08 too high on average, which is most of the gap. But measured against the human marks,
the model was stricter with these students than with others: English learners, students with a disability and
economically disadvantaged students.

| Group | Essays | Average difference | Agreement | |
|---|---|---|---|---|
| Students who aren't English learners | 6,184 | +0.09 (0.08 to 0.11) | 0.81 |  |
| English learners | 997 | -0.04 (-0.08 to 0.00) | 0.79 |  |
| Students who are economically disadvantaged | 4,474 | +0.06 (0.04 to 0.07) | 0.80 |  |
| Students who aren't economically disadvantaged | 2,927 | +0.11 (0.09 to 0.14) | 0.82 | **beyond 0.10** |
| Students with a disability | 1,052 | -0.06 (-0.10 to -0.03) | 0.78 |  |
| Students without a disability | 6,349 | +0.102 (0.09 to 0.12) | 0.81 | **beyond 0.10** |
| Female students | 3,469 | +0.09 (0.07 to 0.11) | 0.81 |  |
| Male students | 3,932 | +0.07 (0.05 to 0.09) | 0.82 |  |
| American Indian or Alaska Native students | 31 | too small to judge | | |
| Asian or Pacific Islander students | 425 | +0.04 (-0.02 to 0.10) | 0.88 |  |
| Black or African American students | 1,380 | +0.08 (0.04 to 0.11) | 0.78 |  |
| Hispanic or Latino students | 2,184 | +0.07 (0.04 to 0.09) | 0.81 |  |
| Students of two or more races, or other | 530 | +0.11 (0.05 to 0.16) | 0.78 | **beyond 0.10** |
| White students | 2,848 | +0.09 (0.06 to 0.11) | 0.81 |  |

**On new topics,** where groups had no target, every one of the 13 was marked too low by more than 0.10 (from -0.15 to
-0.25), because whole topics were. Essays by students with a disability (34% against 25%) and by English learners (31%
against 26%) were handed to the teacher more often than those of other students.

On the six language scores no target was set for groups either. Four of 36 results were beyond 0.10, all too high:
cohesion for Asian or Pacific Islander students (+0.17), female students (+0.12) and students who aren't economically
disadvantaged (+0.11), and phraseology for female students (+0.13).

## Limits

- It learned from US essays and a US marking guide. Stories and most other kinds of writing were not tested. It has not
  been tested in any UK or Hong Kong school.
- Length raises the mark. When two practice essays on the same topic were pasted together, 93 of 126 pairs got a higher
  mark than the better essay alone, 50 of them without a warning.
- It gives no reasons and doesn't check facts. The six language scores are rough, so the site shows them as four bands.
- Of 60 unsuitable texts, the rules refused 51, handed 5 to the teacher and gave a mark without a warning to 4, all 4
  under 150 words. These texts helped to set the rules, so this is not an independent test.
- The rules would refuse a few real essays: 1 of the 7,411 test essays, 5 of 2,571 by English learners and 196 of 13,270
  from Beijing. The results count them like any other essay.
- It was not made to detect copied or machine-written text.

## Credits

[ASAP 2.0](https://github.com/scrosseye/ASAP_2.0), [PERSUADE 2.0](https://github.com/scrosseye/persuade_corpus_2.0) and
[ELLIPSE](https://github.com/scrosseye/ELLIPSE-Corpus), by Scott Crossley and others, all
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Testing only:
[Chinese-Student-English-Essay](https://huggingface.co/datasets/Xiaochr/Chinese-Student-English-Essay), CC BY-NC 4.0. Base
model: the Ettin encoder by jhu-clsp, MIT licence. If you reuse the model, please credit Marking Margin and these sources.
