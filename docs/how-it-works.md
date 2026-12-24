# How it works, in plain words

Marking Margin marks English essays in your browser, shows how far off its mark may be, and says when a teacher should
look. This page explains how, without technical terms. The main results come from one test, on 23 December 2026. The
[README](../README.md) and the [model card](../MODEL_CARD.md) have the tables.

## How the model learned to mark

The starting point was a language model made by others, the Ettin encoder. It had read a great deal of text, so it knew
how English usually goes, but nothing about marks.

It was then shown 16,307 essays by US students aged about 11 to 16, each with the mark from 1 to 6 that people had given
it. They all argue a point from texts that the students had been given; stories and most other kinds of writing were not
tested. For each essay the model made a guess and was told the mark, and after every 16 essays it was adjusted a little.
It went through the whole pile four times. A new teacher learns in a similar way, from scripts that a colleague has
already marked.

In the same way it learned six language skills, such as grammar and vocabulary, from 3,520 essays by English learners that
two people had scored.

It sees only the essay, not who wrote it or what the task was.

## From the essay to a mark

The model doesn't simply say "this is a 4". It spreads its belief over the six marks. For one sample essay it put 65% of
its belief on a 4, 19% on a 3, 15% on a 5 and almost nothing on the rest.

The page works out the average mark under these beliefs, here about 3.9, and looks between which borders it falls. The
borders were set on practice essays, so that the marks come as close as possible to the marks people gave. The sample
essay gets a 4.

For the six language skills the model only picks a band. The comments were written beforehand, one for each skill and
band, so they don't point to anything in the essay.

## Why there is a range

People don't always agree on a mark either. When two raters scored the same essays by English learners, they gave a skill
the same score only about half the time. So the page adds a range, such as "3 to 4".

The range starts at the mark. It takes in the neighbouring mark that the model finds likelier, then the next, until the
beliefs inside it add up to a set level, the range level.

That level comes from looking back at practice essays, marked by models that had not learned their topic. It is set so
that nine ranges in ten held the mark people had given, on average over the topics. A weather forecaster can set a range
in the same way, by looking back at old forecasts.

In the test, 92 of every 100 ranges on new topics held the human mark, but on one topic only 80 of every 100 did. The
ranges are also wide: on average they cover two of the six marks.

## When it asks for the teacher

The page says "Ask the teacher" in four cases:

- the model gives less than about half of its belief to the mark it shows (48.5%, the hand-over line);
- the essay is too long, so only the first part was read;
- the order of the words looks odd;
- the text has fewer than 150 words, fewer than any essay that taught it marks.

On new topics that is about one essay in four.

Handing over helps only so far. On new topics the model gave exactly the human mark to 57 of every 100 essays. Without the
30% it was least sure about, that rose to 64 of every 100. So more than a third of the essays it kept still got another
mark, nearly always one mark away.

## What it refuses to mark

A model can be very sure that nonsense deserves a 1. So plain rules look at the text first. A text gets no mark if it has
fewer than 50 English words, doesn't look like English or largely repeats itself.

To try this, 60 unsuitable texts were written, such as nonsense and computer code. The rules refused 51, handed 5 to the
teacher and let 4 through. The same texts had helped to set the rules, so this is not an independent test.

The rules also refuse a few real essays: 1 of the 7,411 test essays, 5 of 2,571 by English learners and 196 of 13,270 by
students in Beijing.

## Why new topics are the real test

A pupil who has practised the exact exam question will do well on it, which says little about other questions. Your essay
is probably on a new topic, so the model had to be tested that way too.

Five more models were trained for this, each without one of the five topics in the test. Each then marked only that topic.
The range level and the hand-over line that judge a topic come from the other four topics. The models that marked those
four had trained on essays about the judged topic, though never on the topic they marked.

On a scale from 0 (no better than chance) to 1 (always the mark that people gave), the model reached 0.81 on topics it had
learned from, 0.77 on all five new ones together and from 0.48 to 0.81 on a single new one. This isn't a share of right
marks: being two marks off costs four times as much as being one mark off. A marker that only counts words reached 0.73 on
the same scale and the same new-topic essays, because longer essays tend to get higher marks. So the model's lead on a new
topic is small.

New topics were also marked too low: a little for the three topics from grade 10, about a third of a mark for the grade 8
topic, and more than half a mark for the grade 6 topic. The two younger grades had only one topic each, so a model without
it had never learned how that grade is marked. A school with other tasks should expect shifted marks too.

## The other comparisons

**A much larger model.** Qwen3-VL 8B, an open model with more than 100 times as many parameters (the numbers a model
adjusts while it learns), got the official marking guide and six marked examples. On 600 essays on new topics it reached
0.63, counting words 0.69 and the small model 0.74, again on the scale where 1 is always the human mark. The 0.63 is the
large model's better result: its average mark, with borders set on practice essays. The digit it wrote reached 0.34 on
that scale. This was one compressed model in one set-up, not trained on this dataset, not shown the task and answering
with one digit. It says nothing about AI marking in general.

**Two people.** On all six language skills, the model agreed with a rater more closely than two raters did with each
other. That doesn't make it better than a person. It learned from the average of two people, and an average is steadier
than one person's score.

## What was checked about student groups

A marker can look good overall and still be too hard or too soft on one group. So the average marks were compared by
family income, disability, gender, race or ethnicity, and for English learners. The limit was fixed beforehand: the
model's average may be at most about a tenth of a mark away from the average that people gave.

Ten of the 13 groups were inside the limit. Three were marked too high, so this target was missed: students who aren't
economically disadvantaged, students of two or more races, or other, and students without a disability. Over all essays
the marks were a little too high on average, which is most of the gap. Measured against the human marks, the
model was stricter with English learners, students with a disability and economically disadvantaged students than with
others. One more group had only 31 essays, too few to judge.

These figures are for topics the model had learned from. On new topics all 13 groups were marked too low, each by more
than the limit, because whole topics were. And a small gap on average doesn't show that each student is treated fairly.

## Chinese students' essays

The model was also tried on 13,270 English exam essays by high-school students in Beijing. They are short letters and
e-mails to a friend, which teachers had marked from 0 to 20. None was used for training, and there was no target.

Teachers would have to mark some essays first, so that the model's marks can be read on their scale. This was tried with
20, 50, 100 and 200 essays. Each time, with the two exam topics averaged, counting words did slightly better than the
model. With 200 essays, counting words reached 0.66 and the model 0.64, on the scale where 1 is always the teachers' mark.
So a school should test any marker on its own students first. No UK or Hong Kong school has tested this one.

## The page for checking any AI marker

Schools can do this on the third page of the site. It compares the teachers' marks with an AI's and gives one of four
answers under fixed rules: too few essays to judge, don't rely on it yet, can serve as a second opinion, or not clear yet.
Passing never means that the AI can mark alone.

It also asks how many essays were marked, and gives no answer until the lines it has read add up to that number.

## One test, once

A test says little if you can practise on it. So every choice was made on other essays. Then the code for marking and
testing, the models, the settings and the training files were frozen. Each file got a fingerprint, and the test would not
start if one had changed. One command then opened the test files for their essays and marks, once, and nothing was
repaired in between.

This stops a second try by mistake, not one on purpose. Whoever deletes the results and the saved marks can change the
settings and run it again. The test essays are public, so the language model may have met some of them before this project
began.

## How it fits into a browser

The model's numbers are stored with 8 bits each instead of 32, which is like rounding every price on a long bill to the
nearest ten pence: the total hardly changes. In the test, 128 of 7,411 essays got another mark than from the full model.

The first visit downloads about 86 MB. After that the marking happens on your own device, so the essay isn't sent
anywhere. A 400-word essay took 1.0 seconds on one laptop, in Chrome, on 23 December 2026. Other devices can be slower.

## What went wrong

- **The target on student groups was missed.** It had been missed on the practice essays too, but the other way round:
  there, English learners were marked too low.
- **One rule of the test was broken.** Before the test, a small check script loaded the whole file of raters' scores, the
  test essays' scores included. Nothing from the test essays was used, printed or saved.
- **Length raises the mark.** This was measured after the test. When two practice essays on the same topic were pasted
  together, 93 of 126 pairs got a higher mark than the better essay alone.

[decisions.md](decisions.md) has the reason for each choice. Two things should come next: more topics from the younger
grades, and an average mark that is settled before the groups are checked.
