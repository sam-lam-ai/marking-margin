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
