# Marking Margin

Marking Margin is a small language model that marks English essays inside your browser. It gives a mark out of 6 and a
likely range around it. When it isn't sure enough, it hands the essay to the teacher.

It is a second opinion, not a grade. It is for secondary-school English teachers, and for schools that want to check an AI
marker before relying on it. It has not been tested in any UK or Hong Kong school.

**Live demo:** https://sam-lam-ai.github.io/marking-margin/ (English and Traditional Chinese). It needs no account, and
the essay stays on your device. The first visit downloads about 86 MB.

## In short

The model learned from essays by US students, marked by people. It was tested once, on essays kept out of its training,
against nine targets set before training began. It met eight and missed one.

- **Topics it trained on: met.** Its agreement with the human marks was 0.81 on 7,411 test essays. The target was 0.78 (1
  is perfect, 0 is chance).
- **New topics: met, but a word counter gets nearly as far.** Agreement was 0.77 with all five topics counted together,
  and from 0.48 to 0.81 on a single topic. The target was 0.70. A marker that only counts words reached 0.73 on the same
  essays. Your essay is likely to be on a new topic, so this is the result that counts.
- **Student groups: missed.** On topics it trained on, every group's average mark had to be within 0.10 standard
  deviations (about a tenth of a mark) of the human average. Three of the 13 groups large enough to judge were marked too
  high by more than that. The furthest off, by 0.11, were students who aren't economically disadvantaged.
- **Chinese students' essays: no better than counting words.** This extra test, on 13,270 short letters and e-mails from
  English exams in Beijing, had no target. It shows why a school should test any AI marker on its own students first.

![The marking page with an example essay: mark 4 out of 6, likely range 3 to 4, human mark 3](docs/mark-page.png)

The site also shows the test results and checks any AI marker against a teacher's marks.

## Results

<!-- results:start -->
The test was run once, on 23 December 2026. The marker met 8 of the 9 targets that were set before training began. Agreement is quadratic weighted kappa: 1 is perfect, 0 is chance. Brackets are 95% intervals.

| # | Target | Bar | Result | |
|---|---|---|---|---|
| 1 | Agreement with the human marks, topics it trained on | 0.78 or more | 0.81 (0.81 to 0.82) | met |
| 2 | Six language scores: agreement with one rater, minus the two raters' with each other (lowest of six) | 0 or more | +0.05 (0.03 to 0.08); cohesion | met |
| 3 | Agreement with the human marks, new topics | 0.70 or more | 0.77 (0.76 to 0.78); counting words alone: 0.73 | met |
| 4 | Agreement minus the better version of the 8B model, same essays (interval above 0) | above 0 | +0.11 (0.06 to 0.16) | met |
| 5 | Average difference from the human marks, student group furthest off | 0.10 or less, either way | 0.11 (0.09 to 0.14); not economically disadvantaged | **missed** |
| 6a | Ranges that hold the human mark, new topics | 88% or more | 92% (91% to 92%) | met |
| 6b | Gain in identical marks without the least sure 30%, new topics | +5 points or more | +7 points (7 to 8) | met |
| 7a | Agreement of the browser file minus the full model | within 0.01 | -0.0002 (-0.002 to 0.001) | met |
| 7b | Time to mark a 400-word essay in Chrome | 5.0 s or less | 1.0 s | met |

Targets 1 and 3 count all essays together. As plain means of the five topics they would be 0.76 and 0.69, both below their bars. This was written down before the run.

| Compared with | Essays | Theirs | This marker |
|---|---|---|---|
| Counting words alone, new topics | 7,411 | 0.73 | 0.77 |
| Qwen3-VL 8B with the marking guide, six marked examples and tuned mark borders, new topics | 600 | 0.63 | 0.74 |
| Published models of 110 million parameters or more, topics trained on (arXiv 2509.10417, Table 2) | 7,421; here 7,411 | 0.784 to 0.798 | 0.813 |
| Winners of the 2024 Kaggle competition, topics trained on (private leaderboard) | about 70% of the 7,421 | 0.841 | 0.813 |

The paper does not say how its overall figure is worked out, so its line is not a like-for-like comparison.

On exam essays by high-school students in Beijing, with 200 essays marked by teachers first, this marker reached 0.64 and counting words alone 0.66.
<!-- results:end -->

What limits these figures:

- **New topics are marked too low,** most of all in the younger grades: by 0.36 standard deviations on the grade 8 topic
  and 0.63 on the grade 6 topic. All 13 student groups were too low there, by more than 0.10. A school with other tasks
  should expect shifted marks.
- **The ranges are wide.** On average they cover 2.05 of the six marks. On the grade 6 topic only 80% held the human mark.
- **Target 2** compares the model with single raters. It learned from averaged scores, which are steadier, so it has an
  advantage.
- **Qwen3-VL 8B** is an open model, used in a compressed version. It wasn't trained on this dataset, didn't see the task
  and answered with one digit. The table has its better result; the digits it wrote reached 0.34. Counting words beat it
  too: 0.69 on the same essays. It is one set-up, not AI marking in general.
- **The time** is from one laptop, with Chrome 159, on 23 December 2026.

The Python code, the models and the settings were frozen before the run, and nothing was repaired in between. The freeze
stops a second run by mistake, not one on purpose. The [model card](MODEL_CARD.md) has every topic and group, and what
each comparison can't show.

## How it works

1. **Check the text.** Plain rules refuse a text that is too short, doesn't look like English or largely repeats itself.
2. **Read the essay.** The model has 68 million parameters. It sees the essay and nothing else: no task, no name, no
   background.
3. **Give a mark.** The model gives each mark from 1 to 6 a probability. The average mark under these probabilities
   decides the mark shown.
4. **Give a range.** The range starts at the mark and takes in neighbours until their probabilities add up to a set level
   (conformal prediction).
5. **Decide who marks.** The page says "Ask the teacher" if the mark isn't probable enough, the essay is too long or too
   short, or the word order is odd. On new topics that is 27% of the test essays.

Six language skills get a band each. [How it works, in plain words](docs/how-it-works.md) explains every part and what
went wrong, including one slip before the test.

## What it can't do

- **Say why.** It gives no reasons and doesn't check facts.
- **Follow your mark scheme.** It learned from US students' essays in grades 6 to 10 (about ages 11 to 16), marked under a
  US guide.
- **Mark short texts or stories.** All those essays argue a point from given texts, in 150 words or more. The page hands
  shorter texts to the teacher. Stories and most other kinds were not tested.
- **Ignore length.** When two practice essays on the same topic were pasted together, 93 of 126 pairs got a higher mark
  than the better essay alone.
- **Spot every text that isn't an essay.** Of 60 unsuitable texts, 4 got a mark without a warning, although these texts
  had helped to set the rules.

## How to run it

You need Python 3.12 and Node 24. The marking page needs the three files of the
[release `model-v1`](https://github.com/sam-lam-ai/marking-margin/releases/tag/model-v1) in `var/release/`. Without them,
`python build_site.py` still builds the other two pages.

```bash
git clone https://github.com/sam-lam-ai/marking-margin
cd marking-margin
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
npm ci
python -m pytest      # several minutes
node --test "tests/js/*.test.mjs"
python build_site.py --model var/release/marker-3711b673.onnx --tokenizer var/release
python -m http.server 8000 --directory site      # http://localhost:8000
```

The tests skip what needs the model, the essays or a graphics card. Training and the final run need the essays (about 680
MB), an NVIDIA card, Ollama and `requirements-train.txt`. [docs/decisions.md](docs/decisions.md) has the reason for each
choice.

## Data and licences

The code is under the MIT licence ([LICENSE](LICENSE)), the model under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). They rest on the work of others, who have not checked or
endorsed this project:

- Three sets of essays by Scott Crossley and others, CC BY 4.0: [ASAP 2.0](https://github.com/scrosseye/ASAP_2.0)
  (training and testing the mark; the eight example essays),
  [PERSUADE 2.0](https://github.com/scrosseye/persuade_corpus_2.0) (telling older ASAP 2.0 essays from newer ones) and
  [ELLIPSE](https://github.com/scrosseye/ELLIPSE-Corpus) (the six language scores)
- [Chinese-Student-English-Essay](https://huggingface.co/datasets/Xiaochr/Chinese-Student-English-Essay), CC BY-NC 4.0:
  testing only, and only totals are published
- [Ettin encoder](https://huggingface.co/jhu-clsp/ettin-encoder-68m) by jhu-clsp, MIT: the base model
