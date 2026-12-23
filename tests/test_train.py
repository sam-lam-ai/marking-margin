import json
import math

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from marker import newtopics, runs, train  # noqa: E402
from marker.config import SKILLS, TEST_TOPICS  # noqa: E402
from marker.data import Essay, LanguageEssay  # noqa: E402
from marker.model import EssayMarker  # noqa: E402
from marker.runs import Recipe  # noqa: E402
from tests.tiny import WORDS, tiny_encoder, tiny_marker, tiny_tokenizer  # noqa: E402

GROUPS = {"gender": "F", "low_income": "yes"}
# A recipe that learns something from a handful of made-up essays.
QUICK = dict(epochs=3, batch=4, lr=3e-3, head_lr=1e-2)


def text(number: int, level: int) -> str:
    """A text of its own for every essay: its number in base 8, then words that give its mark away."""
    name = [WORDS[number // 64 % 8], WORDS[number // 8 % 8], WORDS[number % 8]]
    return " ".join(name + [WORDS[level]] * (3 + 3 * level))


def overall_essays() -> list[Essay]:
    essays, number = [], 0
    for kind, topics, split, count in (("newer", ("Venus", "Mars"), "fit", 8), ("newer", ("Venus", "Mars"), "dev", 4),
                                       ("older", ("Venus", "Cars"), "fit", 6),
                                       ("extra", ("venus ", "Phones", "Summer"), "fit", 4)):
        for topic in topics:
            for i in range(count):
                mark = 1 + i % 6
                essays.append(Essay(f"o{number}", text(number, mark), topic, kind, mark, GROUPS, split))
                number += 1
    return essays


def language_essays() -> list[LanguageEssay]:
    essays, number = [], 200
    for topic, fold in (("Phones", 1), ("Summer", 0), ("Distance", 2), ("Venus", 3)):
        for i in range(6):
            score = 1.0 + i % 5
            essays.append(LanguageEssay(f"l{number}", text(number, i % 5), topic, (score,) * len(SKILLS), GROUPS,
                                        "dev" if i >= 4 else "fit", fold))
            number += 1
    return essays


@pytest.fixture(autouse=True)
def stand_ins(monkeypatch, tmp_path):
    """Made-up essays, the tiny network, the processor and a temporary folder: no datasets and no graphics card."""
    monkeypatch.setattr(runs, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(runs, "RUNS_CSV", tmp_path / "runs.csv")
    monkeypatch.setattr(train, "load_overall",
                        lambda extra=False: [e for e in overall_essays() if extra or e.kind != "extra"])
    monkeypatch.setattr(train, "load_language", language_essays)
    monkeypatch.setattr(train, "load_encoder", lambda size: (tiny_encoder(), tiny_tokenizer()))
    monkeypatch.setattr(train, "_device", lambda: torch.device("cpu"))


@pytest.fixture
def seen(monkeypatch) -> list[str]:
    """The id of every essay that reaches the network while it is training."""
    tokenizer = tiny_tokenizer()
    names = {tuple(tokenizer(e.text)["input_ids"]): e.id for e in [*overall_essays(), *language_essays()]}
    reached, forward = [], EssayMarker.forward

    def recording(self, input_ids, attention_mask):
        if self.training:
            reached.extend(names[tuple(row[mask.bool()].tolist())] for row, mask in zip(input_ids, attention_mask))
        return forward(self, input_ids, attention_mask)

    monkeypatch.setattr(EssayMarker, "forward", recording)
    return reached


def log(name: str) -> list[dict]:
    return [json.loads(line) for line in (runs.RUNS / name / "log.jsonl").read_text(encoding="utf-8").splitlines()]


def weights(name: str) -> dict:
    return torch.load(runs.RUNS / name / "model.pt", weights_only=True)


def ids(essays, **wanted) -> set[str]:
    return {e.id for e in essays if all(getattr(e, key) == value for key, value in wanted.items())}


def test_loss_falls_on_a_tiny_set(monkeypatch):
    monkeypatch.setattr(train, "LOG_EVERY", 1)
    train.train("r01", Recipe(**{**QUICK, "epochs": 6}))
    losses = [sum(line["loss"].values()) for line in log("r01") if "loss" in line]
    assert np.mean(losses[-5:]) < 0.6 * np.mean(losses[:5])


def items(with_teacher: bool = False) -> list[train.Item]:
    tokenizer = tiny_tokenizer()
    teacher = [0.1, 0.1, 0.2, 0.3, 0.2, 0.1] if with_teacher else None
    overall = [train.Item(tokenizer(text(i, 1 + i % 5))["input_ids"], 1 + i % 6, i % 3, None, teacher)
               for i in range(8)]
    language = [train.Item(tokenizer(text(i + 20, i % 5))["input_ids"], None, None, (2.0, 3.0, 4.0, 1.0, 5.0, 2.5),
                           None) for i in range(3)]
    return overall + language


@pytest.mark.parametrize("with_teacher", [False, True])
def test_split_step_equals_a_whole_step(with_teacher):
    step = items(with_teacher)
    lengths = [len(item.ids) for item in step]
    assert len(train._parts(lengths, 10_000)) == 1 and len(train._parts(lengths, 48)) > 3

    def gradients(limit):
        model = tiny_marker().train()
        losses = train._backward(model, step, Recipe(), 0, limit, torch.device("cpu"))
        return losses, {name: value.grad for name, value in model.named_parameters() if value.grad is not None}

    (whole_loss, whole), (split_loss, split) = gradients(10_000), gradients(48)
    assert whole_loss == pytest.approx(split_loss, abs=1e-5)
    assert set(whole) == set(split) and "newer.weight" in whole and "language.weight" in whole
    for name in whole:
        assert torch.allclose(whole[name], split[name], rtol=0, atol=1e-5), name


def test_parts_stay_within_the_token_limit():
    lengths = [len(item.ids) for item in items()]
    parts = train._parts(lengths, 48)
    assert sorted(i for part in parts for i in part) == list(range(len(lengths)))  # each essay once
    assert all(len(part) * max(lengths[i] for i in part) <= 48 for part in parts)
    assert [train.part_limit(size) for size in ("68m", "32m", "17m", "base")] == [8192, 8192, 8192, 4096]


def test_batches_carry_no_group_labels():
    batch = train._batch(items(with_teacher=True), 0, torch.device("cpu"))
    assert set(batch) == {"input_ids", "attention_mask", "mark", "kind", "scores"}
    # The other kind of essay can't be mistaken for a value.
    assert batch["mark"][-3:].tolist() == [-1] * 3 and batch["kind"][-3:].tolist() == [-1] * 3
    assert torch.isnan(batch["scores"][:-3]).all() and not torch.isnan(batch["scores"][-3:]).any()


def test_soft_targets():
    assert train.SOFT_TARGETS[0].tolist() == pytest.approx([0.8, 0.2, 0, 0, 0, 0])
    assert train.SOFT_TARGETS[2].tolist() == pytest.approx([0, 0.1, 0.8, 0.1, 0, 0])
    assert train.SOFT_TARGETS[5].tolist() == pytest.approx([0, 0, 0, 0, 0.2, 0.8])


def test_the_order_depends_only_on_the_seed_and_the_epoch():
    step_items = items()
    overall, language = step_items[:8], step_items[8:]
    recipe = Recipe(batch=3)
    first = train._plan(overall, language, recipe, 1)
    assert first == train._plan(overall, language, recipe, 1)
    assert first != train._plan(overall, language, recipe, 2)
    assert [sum(i.mark is not None for i in step) for step in first].count(3) == 2  # 8 essays in threes
    assert all(sum(i.scores is not None for i in step) == 4 for step in first)


def test_resume_equals_an_unbroken_run(monkeypatch):
    train.train("unbroken", Recipe(**QUICK))
    save = train._save_checkpoint

    def stop_after_the_first_epoch(*args):
        save(*args)
        raise KeyboardInterrupt

    monkeypatch.setattr(train, "_save_checkpoint", stop_after_the_first_epoch)
    with pytest.raises(KeyboardInterrupt):
        train.train("stopped", Recipe(**QUICK))
    assert not (runs.RUNS / "stopped" / "model.pt").exists()
    monkeypatch.setattr(train, "_save_checkpoint", save)
    train.train("stopped", Recipe(**QUICK))

    unbroken, stopped = weights("unbroken"), weights("stopped")
    for name in unbroken:
        assert torch.allclose(unbroken[name], stopped[name], rtol=0, atol=1e-6), name
    assert [line["epoch"] for line in log("stopped") if "epoch" in line] == [1, 2, 3]
    assert not (runs.RUNS / "stopped" / "checkpoint.pt").exists()
    assert len(runs.RUNS_CSV.read_text(encoding="utf-8").splitlines()) == 3  # the header and two runs


def test_a_finished_run_is_not_trained_again(seen):
    folder = train.train("r01", Recipe(**QUICK))
    before = len(seen)
    assert train.train("r01", Recipe(**QUICK)) == folder
    assert len(seen) == before
    with pytest.raises(ValueError):
        train.train("r01", Recipe(**{**QUICK, "epochs": 2}))


def test_left_out_topic_never_reaches_training(seen):
    train.train("r01", Recipe(**QUICK, extra=True), leave_topic=" VENUS", leave_fold=1)
    essays, language = overall_essays(), language_essays()
    venus = {e.id for e in [*essays, *language] if e.topic.strip().lower() == "venus"}
    fold = ids(language, fold=1)  # topic "Phones", which the extra essays share
    phones_extra = ids(essays, kind="extra", topic="Phones")
    assert {e.kind for e in essays if e.id in venus} == {"newer", "older", "extra"}
    assert set(seen) == {e.id for e in [*essays, *language] if e.split == "fit"} - venus - fold - phones_extra
    dev = pd.read_csv(runs.RUNS / "r01" / "dev_overall.csv")
    assert set(dev.id) == ids(essays, split="dev")  # the left-out topic is still marked


@pytest.mark.parametrize("left_out", [dict(leave_topic="Vensu"), dict(leave_fold=9)])
def test_leaving_out_nothing_by_mistake_is_refused_before_it_counts(left_out):
    with pytest.raises(ValueError):
        train.train("r01", Recipe(**QUICK), **left_out)
    assert not runs.RUNS_CSV.exists()


def test_dev_essays_never_reach_training(seen):
    train.train("r01", Recipe(**QUICK, extra=True))
    essays = [*overall_essays(), *language_essays()]
    assert set(seen) == ids(essays, split="fit")
    assert not set(seen) & ids(essays, split="dev")


def test_older_then_newer_uses_one_output_and_ends_on_newer_essays(seen):
    train.train("r01", Recipe(**{**QUICK, "epochs": 2}, standards="older_then_newer"))
    essays = overall_essays()
    older, newer = ids(essays, kind="older"), ids(essays, kind="newer", split="fit")
    marked = [name for name in seen if name.startswith("o")]
    first, last = marked[:len(older) + len(newer)], marked[len(older) + len(newer):]
    assert set(first) == older | newer and sorted(last) == sorted(newer)
    torch.manual_seed(Recipe().seed)
    fresh = EssayMarker(tiny_encoder())
    assert not torch.equal(weights("r01")["newer.weight"], fresh.newer.weight)
    assert torch.equal(weights("r01")["older.weight"], fresh.older.weight)  # never trained


def test_dev_files_and_a_loadable_model():
    folder = train.train("r01", Recipe(**QUICK))
    overall = pd.read_csv(folder / "dev_overall.csv")
    assert list(overall) == ["id", "topic", "mark", "p1", "p2", "p3", "p4", "p5", "p6", "cut"]
    assert np.allclose(overall[[f"p{k}" for k in range(1, 7)]].sum(axis=1), 1)
    language = pd.read_csv(folder / "dev_language.csv")
    assert list(language) == ["id", "topic", *(f"raw_{s}" for s in SKILLS), *(f"human_{s}" for s in SKILLS)]
    assert set(language.id) == ids(language_essays(), split="dev")

    model = train.load_run("r01")
    assert not model.training
    row = overall.iloc[0]
    essay = next(e for e in overall_essays() if e.id == row.id)
    token_ids = torch.tensor([tiny_tokenizer()(essay.text)["input_ids"]])
    with torch.no_grad():
        p = model(token_ids, torch.ones_like(token_ids))["newer"].softmax(-1)[0]
    assert p.tolist() == pytest.approx([row[f"p{k}"] for k in range(1, 7)], abs=1e-5)
    assert json.loads((folder / "recipe.json").read_text(encoding="utf-8"))["epochs"] == 3
    epochs = [line for line in log("r01") if "epoch" in line]
    assert {"minutes", "peak_gb", "dev_qwk_plain", "dev_language_error"} <= set(epochs[-1])


def test_a_cut_essay_is_marked_as_cut(monkeypatch):
    monkeypatch.setattr(train, "MAX_TOKENS", 12)
    overall = pd.read_csv(train.train("r01", Recipe(**{**QUICK, "epochs": 1})) / "dev_overall.csv")
    tokenizer = tiny_tokenizer()
    longer = {e.id for e in overall_essays() if len(tokenizer(e.text)["input_ids"]) > 12}
    assert dict(zip(overall.id, overall.cut)) == {i: int(i in longer) for i in overall.id}


def test_a_teacher_takes_half_of_the_overall_loss(monkeypatch):
    monkeypatch.setattr(train, "LOG_EVERY", 1)
    train.train("teacher", Recipe(**QUICK))
    train.train("student", Recipe(**QUICK, teacher="teacher"))
    assert set(log("student")[0]["loss"]) == {"overall", "square", "teacher", "language"}
    # Same start and same first step: the two parts that are left weigh half as much.
    for part in ("overall", "square"):
        assert log("student")[0]["loss"][part] == pytest.approx(0.5 * log("teacher")[0]["loss"][part], rel=1e-4)


def test_an_unfinished_teacher_is_refused():
    with pytest.raises(ValueError):
        train.train("student", Recipe(**QUICK, teacher="nobody"))
    assert not runs.RUNS_CSV.exists()


def test_a_teacher_that_saw_the_left_out_topic_is_refused():
    train.train("teacher", Recipe(**{**QUICK, "epochs": 1}))
    with pytest.raises(ValueError):
        train.train("student", Recipe(**QUICK, teacher="teacher"), leave_topic="Venus")
    train.train("teacher-v", Recipe(**{**QUICK, "epochs": 1}), leave_topic="Venus")
    train.train("student", Recipe(**{**QUICK, "epochs": 1}, teacher="teacher-v"), leave_topic="venus")


def test_too_little_graphics_memory_stops_before_the_run_counts(monkeypatch):
    monkeypatch.setattr(train, "_device", lambda: torch.device("cuda"))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (int(5.0e9), int(8.6e9)))
    with pytest.raises(RuntimeError, match="5.5 GB"):
        train.train("r01", Recipe())
    assert not runs.RUNS_CSV.exists()


def test_command_line(monkeypatch, capsys):
    called = {}
    monkeypatch.setattr(train, "train", lambda *args: called.setdefault("train", args))
    monkeypatch.setattr(train, "dev_score", lambda name: runs.DevScore(0.5, {"Venus": 0.4}, {"syntax": 0.3}))
    train.main(["r09", "--set", "epochs=6", "lr=2e-5", "--set", "extra=true", "teacher=r02",
                "standards=older_then_newer", "--leave-topic", "Venus", "--leave-fold", "2"])
    recipe = Recipe(epochs=6, lr=2e-5, extra=True, teacher="r02", standards="older_then_newer")
    assert called["train"] == ("r09", recipe, "Venus", 2)
    assert "0.5" not in capsys.readouterr().out  # a score for a left-out topic would be a look at new-topic results
    train.main(["r09"])
    assert "0.5" in capsys.readouterr().out
    for wrong in ("colour=red", "extra=maybe"):
        with pytest.raises(SystemExit):
            train.main(["r10", "--set", wrong])


def test_memory_kept_back_by_an_earlier_run_is_given_up_before_the_check(monkeypatch):
    """Five runs may follow each other in one process, and torch keeps freed graphics memory for itself."""
    calls = []
    monkeypatch.setattr(train, "_device", lambda: torch.device("cuda"))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append("emptied"))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: calls.append("asked") or (int(5.0e9), int(8.6e9)))
    with pytest.raises(RuntimeError):
        train.train("r01", Recipe())
    assert calls == ["emptied", "asked"]


NEWER, OLDER = (0.5, 0.3, 0.1, 0.05, 0.03, 0.02), (0.02, 0.03, 0.05, 0.1, 0.3, 0.5)


@pytest.mark.parametrize("standards, used", [("two_outputs", (NEWER, OLDER, OLDER)),
                                             ("older_then_newer", (NEWER, NEWER, NEWER))])
def test_loss_by_hand(standards, used):
    """A newer essay with mark 1, an older one with 3, an extra one with 6 and an ELLIPSE essay."""
    marks, targets = (1, 3, 6), ((0.8, 0.2, 0, 0, 0, 0), (0, 0.1, 0.8, 0.1, 0, 0), (0, 0, 0, 0, 0.2, 0.8))
    wanted, none = (0.1, 0.2, 0.4, 0.2, 0.1, 0.0), (math.nan,) * 6
    out = {"newer": torch.tensor([NEWER] * 4).log(), "older": torch.tensor([OLDER] * 4).log(),
           "language": torch.full((4, 6), 3.0)}
    batch = {"mark": torch.tensor([*marks, -1]), "kind": torch.tensor([0, 1, 2, -1]),
             "scores": torch.tensor([none, none, none, (2.0, 3.0, 4.0, 3.0, 3.0, 3.5)])}
    entropy = sum(-t * math.log(q) for p, target in zip(used, targets) for t, q in zip(target, p)) / 3
    square = sum((sum(m * q for m, q in enumerate(p, 1)) - mark) ** 2 for p, mark in zip(used, marks)) / 3
    distance = sum(w * math.log(w / q) for p in used for w, q in zip(wanted, p) if w) / 3

    def losses(teacher, recipe):
        return {name: float(value) for name, value in train._losses(out, batch, teacher, recipe, 3, 1).items()}

    assert losses(None, Recipe(standards=standards)) == pytest.approx(
        {"overall": entropy, "square": 0.5 * square, "language": 2.25 / 6})
    taught = losses(torch.tensor([wanted] * 3 + [(0.0,) * 6]), Recipe(standards=standards, teacher="t"))
    assert taught == pytest.approx({"overall": 0.5 * entropy, "square": 0.25 * square, "teacher": 0.5 * distance,
                                    "language": 2.25 / 6})


UP_AND_DOWN = [1 / 2, 1] + [left / 19 for left in range(19, 0, -1)]  # 21 steps, the first 2 to warm up
TWO_FALLS = [1] + [left / 13 for left in range(13, 0, -1)] + [0.5, 0.375, 0.25, 0.125]  # 14 steps, then 4


@pytest.mark.parametrize("standards, expected", [("two_outputs", UP_AND_DOWN), ("older_then_newer", TWO_FALLS)])
def test_the_optimiser_gets_what_the_recipe_says(monkeypatch, standards, expected):
    made, clips = [], []
    optimiser, clip = torch.optim.AdamW, torch.nn.utils.clip_grad_norm_
    monkeypatch.setattr(torch.optim, "AdamW", lambda *a, **k: made.append(optimiser(*a, **k)) or made[-1])
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", lambda p, most, **k: clips.append(most) or clip(p, most, **k))
    monkeypatch.setattr(train, "LOG_EVERY", 1)
    train.train("r01", Recipe(**QUICK, standards=standards))
    assert [(g["initial_lr"], g["weight_decay"]) for g in made[0].param_groups] == [(3e-3, 0.01), (1e-2, 0.01)]
    assert [line["lr"] / 3e-3 for line in log("r01") if "lr" in line] == pytest.approx(expected)
    assert clips == [1.0] * len(expected)


def test_a_stop_while_saving_keeps_the_last_good_checkpoint(monkeypatch):
    save, calls = torch.save, []

    def stops_halfway(state, path):
        calls.append(path)
        if len(calls) == 2:  # the checkpoint of epoch 2
            path.write_bytes(b"half a file")
            raise KeyboardInterrupt
        save(state, path)

    monkeypatch.setattr(torch, "save", stops_halfway)
    with pytest.raises(KeyboardInterrupt):
        train.train("stopped", Recipe(**QUICK))
    train.train("stopped", Recipe(**QUICK))
    assert [line["epoch"] for line in log("stopped") if "epoch" in line] == [1, 2, 2, 3]


def test_the_teacher_speaks_about_the_same_essay_and_standard(monkeypatch):
    train.train("teacher", Recipe(**QUICK))
    teacher, backward, taught = train.load_run("teacher"), train._backward, {}

    def spy(model, step, *rest):
        taught.update({tuple(item.ids): item for item in step if item.mark is not None})
        return backward(model, step, *rest)

    monkeypatch.setattr(train, "_backward", spy)
    train.train("student", Recipe(**{**QUICK, "epochs": 1}, teacher="teacher"))
    assert len(taught) == 28
    for token_ids, item in taught.items():
        row = torch.tensor([token_ids])
        with torch.no_grad():
            p = teacher(row, torch.ones_like(row))["newer" if item.kind == 0 else "older"].softmax(-1)[0]
        assert item.teacher == pytest.approx(p.tolist(), abs=1e-5)


def test_a_teacher_that_saw_the_left_out_fold_is_refused():
    train.train("teacher", Recipe(**{**QUICK, "epochs": 1}))
    with pytest.raises(ValueError):
        train.train("student", Recipe(**QUICK, teacher="teacher"), leave_fold=0)


def test_halves_are_drawn_within_topic_and_mark():
    first = runs.halves([("Venus", 1)] * 4 + [("Venus", 2)] * 6 + [("Mars", 1)] * 3)
    assert (first[:4].sum(), first[4:10].sum()) == (2, 3) and first[10:].sum() in (1, 2)


def test_mark_essays_gives_a_finished_run_s_marks_for_any_essays():
    folder = train.train("r01", Recipe(**{**QUICK, "epochs": 1}), leave_topic="Venus")
    wanted = [e for e in overall_essays() if e.kind == "newer" and e.topic == "Venus"]  # fit and dev
    marks = train.mark_essays("r01", wanted)
    assert list(marks) == ["id", "topic", "mark", "p1", "p2", "p3", "p4", "p5", "p6", "cut"]
    assert list(marks.id) == [e.id for e in wanted] and list(marks.mark) == [e.mark for e in wanted]
    dev = pd.read_csv(folder / "dev_overall.csv").set_index("id")
    both = marks.set_index("id").loc[[i for i in marks.id if i in dev.index]]
    assert len(both)
    for column in ("p1", "p4", "p6"):
        assert both[column].tolist() == pytest.approx(dev.loc[both.index, column].tolist(), abs=1e-5)


def test_a_look_takes_runs_trained_from_the_command_line(monkeypatch, tmp_path, capsys):
    """`look` with the real training and marking: a run already finished under its name is used as it is."""
    essays = [Essay(f"t{k}-{i}", text(100 * k + i, 1 + i % 6), topic, "newer", 1 + i % 6, {}, "dev" if i < 6 else "fit")
              for k, topic in enumerate(TEST_TOPICS) for i in range(12)]
    language = [LanguageEssay(f"l{i}", text(i, i % 5), f"language topic {i % 5}", (1.0 + i % 5,) * len(SKILLS), {},
                              "dev" if i >= 5 else "fit", i % 5) for i in range(15)]
    monkeypatch.setattr(train, "load_overall", lambda extra=False: essays)
    monkeypatch.setattr(train, "load_language", lambda: language)
    monkeypatch.setattr(newtopics, "load_overall", lambda: essays)
    monkeypatch.setattr(newtopics, "MARKS_DIR", tmp_path / "newtopics")
    monkeypatch.setattr(newtopics, "LOOKS_CSV", tmp_path / "looks.csv")

    settings = ["square=0", "epochs=1", "batch=4"]
    train.main(["nt1-cars", "--set", *settings, "--leave-topic", TEST_TOPICS[0], "--leave-fold", "0"])
    before = (runs.RUNS / "nt1-cars" / "log.jsonl").read_bytes()
    capsys.readouterr()
    newtopics.main(["look", "1", "--set", *settings])

    assert set(json.loads(capsys.readouterr().out)["by_topic"]) == set(TEST_TOPICS)
    assert (runs.RUNS / "nt1-cars" / "log.jsonl").read_bytes() == before  # not trained again
    assert len(runs.RUNS_CSV.read_text(encoding="utf-8").splitlines()) == 6  # the header and five runs
    assert len(pd.read_csv(tmp_path / "newtopics" / "look1.csv")) == len(essays)
