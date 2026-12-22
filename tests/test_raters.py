from eval.raters import rater_agreement, rating_differences


def six(score):
    return (float(score),) * 6


def test_rater_agreement():
    second_differs = (1.0, 1.0, 1.0, 1.0, 1.0, 3.0)
    ratings = {"a": [six(1), six(1)], "b": [six(2), six(2)], "c": [six(3), (3.0, 3.0, 3.0, 3.0, 3.0, 1.0)]}
    agreement = rater_agreement(ratings)
    assert list(agreement) == ["cohesion", "syntax", "vocabulary", "phraseology", "grammar", "conventions"]
    assert agreement["cohesion"] == 1.0
    assert agreement["conventions"] < 0.5
    assert rating_differences({"a": [six(1), second_differs]})["conventions"] == {
        "same": 0.0, "one_apart": 0.0, "further": 1.0}
    assert rating_differences({"a": [six(1), second_differs]})["cohesion"] == {
        "same": 1.0, "one_apart": 0.0, "further": 0.0}
