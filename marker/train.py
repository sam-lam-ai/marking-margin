"""Training the essay marker.

    python -m marker.train r01 [--set epochs=6 lr=2e-5] [--leave-topic "Exploring Venus"] [--leave-fold 0]

A run keeps everything in var/runs/<name>/. It saves a checkpoint after every epoch, so the same command goes on
after a stop. The order of the essays depends only on the seed and the epoch.
"""
import argparse
import gc
import json
import math
import os
import sys
import time
from dataclasses import asdict, fields
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
import torch

from marker import runs
from marker.calibrate import PLAIN_CUTS
from marker.config import MARKS, MAX_TOKENS, SKILLS
from marker.data import Essay, LanguageEssay, load_language, load_overall, same_topic
from marker.decode import average_mark, shown_mark
from marker.model import EssayMarker, encode, load_encoder
from marker.runs import Recipe, dev_score
from marker.stats import qwk

LANGUAGE_BATCH = 4  # ELLIPSE essays in a step, beside the recipe's overall essays
BLOCK = 50  # batches that are sorted by length together, so that little padding is needed
WEIGHT_DECAY = 0.01
WARMUP = 0.1  # share of the steps over which the learning rate rises
CLIP = 1.0
LAST_RATE = 0.5  # where the learning rate starts again for the newer-only epoch
LOG_EVERY = 50  # steps
FREE_BYTES = 5.5e9  # graphics memory that must be free before a run starts
KINDS = ("newer", "older", "extra")

# The target for each human mark: 0.8 on it and 0.2 shared by its neighbours.
SOFT_TARGETS = torch.zeros(len(MARKS), len(MARKS))
for _mark in range(len(MARKS)):
    _near = [other for other in (_mark - 1, _mark + 1) if 0 <= other < len(MARKS)]
    SOFT_TARGETS[_mark, _mark] = 0.8
    SOFT_TARGETS[_mark, _near] = 0.2 / len(_near)


class Item(NamedTuple):
    """What training knows about one essay. No group labels: they never come near the network."""

    ids: list[int]
    mark: int | None  # None for a language essay
    kind: int | None  # position in KINDS; None for a language essay
    scores: tuple[float, ...] | None  # None for an overall essay
    teacher: list[float] | None  # the teacher's probabilities, if there is a teacher


def part_limit(size: str) -> int:
    """Tokens, padding included, that go through the network at once. More would not fit into 8 GB."""
    return 8192 if size in ("68m", "32m", "17m") else 4096


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _free_bytes() -> int:
    """Free graphics memory, once what an earlier run in this process left behind has been given back."""
    gc.collect()
    torch.cuda.empty_cache()
    return torch.cuda.mem_get_info()[0]


# Which essays, in what order.

def _training_essays(overall: list[Essay], language: list[LanguageEssay], leave_topic: str | None,
                     leave_fold: int | None) -> tuple[list[Essay], list[LanguageEssay]]:
    """The fit essays, without the left-out topic and the left-out ELLIPSE fold."""
    topic = None if leave_topic is None else same_topic(leave_topic)
    if topic is not None and not any(same_topic(e.topic) == topic for e in [*overall, *language]):
        raise ValueError(f"no essay has the topic {leave_topic!r}")
    fold_topics = {same_topic(e.topic) for e in language if e.fold == leave_fold}
    if leave_fold is not None and not fold_topics:
        raise ValueError(f"no essay is in fold {leave_fold!r}")
    # The extra essays on the fold's topics go too: otherwise those topics would not be unseen.
    fit = [e for e in overall if e.split == "fit" and same_topic(e.topic) != topic
           and not (e.kind == "extra" and same_topic(e.topic) in fold_topics)]
    fit_language = [e for e in language if e.split == "fit" and same_topic(e.topic) != topic and e.fold != leave_fold]
    return fit, fit_language


def _plan(overall: list[Item], language: list[Item], recipe: Recipe, epoch: int) -> list[list[Item]]:
    """The steps of one epoch: essays of similar length together, plus a few ELLIPSE essays in each step."""
    if recipe.standards == "older_then_newer" and epoch == recipe.epochs - 1:
        overall = [item for item in overall if item.kind == KINDS.index("newer")]
    rng = np.random.default_rng([recipe.seed, epoch])
    order = rng.permutation(len(overall))
    batches = []
    for start in range(0, len(order), recipe.batch * BLOCK):
        block = sorted(order[start:start + recipe.batch * BLOCK], key=lambda i: len(overall[i].ids))
        batches += [[overall[i] for i in block[s:s + recipe.batch]] for s in range(0, len(block), recipe.batch)]
    batches = [batches[i] for i in rng.permutation(len(batches))]

    stream, again = [], np.random.default_rng([recipe.seed, epoch, 1])
    while len(stream) < LANGUAGE_BATCH * len(batches):
        stream += [language[i] for i in again.permutation(len(language))]
    return [batch + stream[LANGUAGE_BATCH * n:LANGUAGE_BATCH * (n + 1)] for n, batch in enumerate(batches)]


def _parts(lengths: list[int], limit: int) -> list[list[int]]:
    """Essays in groups that stay within `limit` tokens once padded, shortest first. Gives their positions."""
    parts = [[]]
    for position in sorted(range(len(lengths)), key=lambda i: lengths[i]):
        if parts[-1] and (len(parts[-1]) + 1) * lengths[position] > limit:
            parts.append([])
        parts[-1].append(position)
    return parts


# One step.

def _padded(sequences: list[list[int]], pad: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    width = max(len(ids) for ids in sequences)
    input_ids = torch.tensor([ids + [pad] * (width - len(ids)) for ids in sequences], device=device)
    mask = torch.tensor([[1] * len(ids) + [0] * (width - len(ids)) for ids in sequences], device=device)
    return input_ids, mask


def _batch(items: list[Item], pad: int, device) -> dict[str, torch.Tensor]:
    """A part as tensors. -1 and NaN stand for "not this kind of essay"."""
    input_ids, mask = _padded([item.ids for item in items], pad, device)
    missing = (math.nan,) * len(SKILLS)
    return {"input_ids": input_ids, "attention_mask": mask,
            "mark": torch.tensor([-1 if item.mark is None else item.mark for item in items], device=device),
            "kind": torch.tensor([-1 if item.kind is None else item.kind for item in items], device=device),
            "scores": torch.tensor([item.scores or missing for item in items], device=device)}


def _losses(out: dict, batch: dict, teacher: torch.Tensor | None, recipe: Recipe, n_overall: int,
            n_language: int) -> dict[str, torch.Tensor]:
    """A part's share of the step's loss: each sum is divided by the number of essays in the whole step.

    So the parts' gradients add up to the gradient of the whole step.
    """
    losses = {}
    marked = batch["mark"] > 0
    if marked.any():
        marks = batch["mark"][marked]
        logits = out["newer"][marked]
        if recipe.standards == "two_outputs":
            newer = batch["kind"][marked] == KINDS.index("newer")
            logits = torch.where(newer[:, None], logits, out["older"][marked])
        log_p = logits.float().log_softmax(-1)
        average = log_p.exp() @ torch.tensor(MARKS, dtype=log_p.dtype, device=log_p.device)
        weight = 1.0 if teacher is None else 0.5  # with a teacher, its distance is the other half
        losses["overall"] = -weight * (SOFT_TARGETS.to(marks.device)[marks - 1] * log_p).sum() / n_overall
        losses["square"] = weight * recipe.square * ((average - marks) ** 2).sum() / n_overall
        if teacher is not None:
            wanted = teacher[marked]
            distance = (wanted * (wanted.clamp_min(1e-12).log() - log_p)).sum()  # KL divergence
            losses["teacher"] = 0.5 * distance / n_overall
    scored = batch["mark"] < 0
    if scored.any():
        error = (out["language"][scored].float() - batch["scores"][scored]) ** 2
        losses["language"] = error.mean(dim=1).sum() / n_language
    return losses


def _backward(model: EssayMarker, items: list[Item], recipe: Recipe, pad: int, limit: int,
              device) -> dict[str, float]:
    """Add up the gradients of one step, part by part, and say what the loss was."""
    n_overall = sum(item.mark is not None for item in items)
    total = {}
    for positions in _parts([len(item.ids) for item in items], limit):
        part = [items[i] for i in positions]
        batch = _batch(part, pad, device)
        teacher = None
        if recipe.teacher is not None:
            none = [0.0] * len(MARKS)  # a language essay has no overall mark, and its row is never read
            teacher = torch.tensor([item.teacher or none for item in part], device=device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = model(batch["input_ids"], batch["attention_mask"])
        losses = _losses(out, batch, teacher, recipe, n_overall, len(items) - n_overall)
        sum(losses.values()).backward()
        for name, value in losses.items():
            total[name] = total.get(name, 0.0) + float(value.detach())
    return total


# Marking without training, in full precision, as the exported file does.

@torch.no_grad()
def _predict(model: EssayMarker, sequences: list[list[int]], pad: int, limit: int, device) -> dict[str, np.ndarray]:
    """The three outputs for every essay, in the order given."""
    model.eval()
    out = {}
    for positions in _parts([len(ids) for ids in sequences], limit):
        input_ids, mask = _padded([sequences[i] for i in positions], pad, device)
        for name, values in model(input_ids, mask).items():
            out.setdefault(name, np.zeros((len(sequences), values.shape[1])))
            out[name][positions] = values.cpu().numpy()
    return out


def _softmax(logits: np.ndarray) -> np.ndarray:
    return torch.from_numpy(logits).softmax(-1).numpy()


def _overall_table(model, tokenizer, essays: list[Essay], limit: int, device) -> pd.DataFrame:
    """One row for each essay: the human mark, the probabilities on the newer standard, and whether it was cut."""
    encoded = [encode(tokenizer, e.text, MAX_TOKENS) for e in essays]
    p = _softmax(_predict(model, [e.ids for e in encoded], tokenizer.pad_token_id, limit, device)["newer"])
    return pd.DataFrame({"id": [e.id for e in essays], "topic": [e.topic for e in essays],
                         "mark": [e.mark for e in essays], **{f"p{m}": p[:, k] for k, m in enumerate(MARKS)},
                         "cut": [int(e.cut) for e in encoded]})


def _dev_tables(model, tokenizer, overall: list[Essay], language: list[LanguageEssay], limit: int,
                device) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The model's marks for all dev essays, the left-out ones included."""
    marks = _overall_table(model, tokenizer, [e for e in overall if e.split == "dev"], limit, device)
    language = [e for e in language if e.split == "dev"]
    sequences = [encode(tokenizer, e.text, MAX_TOKENS).ids for e in language]
    raw = _predict(model, sequences, tokenizer.pad_token_id, limit, device)["language"]
    scores = pd.DataFrame({"id": [e.id for e in language], "topic": [e.topic for e in language],
                           **{f"raw_{s}": raw[:, k] for k, s in enumerate(SKILLS)},
                           **{f"human_{s}": [e.scores[k] for e in language] for k, s in enumerate(SKILLS)}})
    return marks, scores


def _dev_figures(marks: pd.DataFrame, scores: pd.DataFrame) -> dict:
    """Rough figures for the log, to watch a run by. The saved model is always the last epoch's."""
    p = marks[[f"p{m}" for m in MARKS]].to_numpy()
    shown = [shown_mark(row, PLAIN_CUTS) for row in p]
    error = scores[[f"raw_{s}" for s in SKILLS]].to_numpy() - scores[[f"human_{s}" for s in SKILLS]].to_numpy()
    return {"dev_qwk_plain": qwk(marks["mark"], shown),
            "dev_average_error": float(np.mean(np.abs([average_mark(row) for row in p] - marks["mark"].to_numpy()))),
            "dev_language_error": float(np.abs(error).mean())}


# Files.

def _write(path: Path, write) -> None:
    """Write under another name first, so that a stop can't leave half a file."""
    partial = path.with_name(path.name + ".part")
    write(partial)
    os.replace(partial, path)


def _log(folder: Path, line: dict) -> None:
    with (folder / "log.jsonl").open("a", encoding="utf-8") as file:
        file.write(json.dumps(line) + "\n")


def _save_checkpoint(path: Path, model, optimiser, schedule, epochs_done: int) -> None:
    state = {"model": model.state_dict(), "optimiser": optimiser.state_dict(), "schedule": schedule.state_dict(),
             "epochs_done": epochs_done, "random": torch.get_rng_state(),
             "random_cuda": torch.cuda.get_rng_state() if next(model.parameters()).is_cuda else None}
    _write(path, lambda partial: torch.save(state, partial))


def _described(folder: Path) -> dict:
    return json.loads((folder / "recipe.json").read_text(encoding="utf-8"))


def _load(name: str) -> tuple[EssayMarker, object, dict]:
    folder = runs.RUNS / name
    described = _described(folder)
    encoder, tokenizer = load_encoder(described["size"])
    model = EssayMarker(encoder)
    model.load_state_dict(torch.load(folder / "model.pt", weights_only=True, map_location="cpu"))
    return model.eval(), tokenizer, described


def load_run(name: str) -> EssayMarker:
    """The model of a finished run."""
    return _load(name)[0]


def mark_essays(name: str, essays: list[Essay]) -> pd.DataFrame:
    """A finished run's marks for any overall essays, in full precision."""
    model, tokenizer, described = _load(name)
    device = _device()
    return _overall_table(model.to(device), tokenizer, essays, part_limit(described["size"]), device)


def mark_texts(name: str, texts: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A finished run's mark probabilities (newer standard), raw language values and cut flags, in full precision."""
    model, tokenizer, described = _load(name)
    device = _device()
    encoded = [encode(tokenizer, text, MAX_TOKENS) for text in texts]
    out = _predict(model.to(device), [e.ids for e in encoded], tokenizer.pad_token_id, part_limit(described["size"]),
                   device)
    del model  # the 8B model needs the card's memory later in the same process
    gc.collect()
    torch.cuda.empty_cache()
    return _softmax(out["newer"]), out["language"], np.array([e.cut for e in encoded])


# A teacher.

def _check_teacher(recipe: Recipe, leave_topic: str | None, leave_fold: int | None) -> None:
    if recipe.teacher is None:
        return
    folder = runs.RUNS / recipe.teacher
    if not (folder / "model.pt").exists():
        raise ValueError(f"the teacher {recipe.teacher!r} is not a finished run")
    teacher = _described(folder)
    # A teacher that trained on what this run leaves out would pass it on.
    saw_topic = leave_topic is not None and (teacher["leave_topic"] is None
                                             or same_topic(teacher["leave_topic"]) != same_topic(leave_topic))
    if saw_topic or (leave_fold is not None and teacher["leave_fold"] != leave_fold):
        raise ValueError(f"the teacher {recipe.teacher!r} did not leave out what this run leaves out")


def _teacher_probabilities(name: str, essays: list[Essay], device) -> list[list[float]]:
    """What the teacher says about each training essay, on the standard the essay was marked by."""
    model, tokenizer, described = _load(name)
    sequences = [encode(tokenizer, e.text, MAX_TOKENS).ids for e in essays]
    out = _predict(model.to(device), sequences, tokenizer.pad_token_id, part_limit(described["size"]), device)
    logits = out["newer"]
    if described["standards"] == "two_outputs":
        newer = np.array([e.kind == "newer" for e in essays])
        logits = np.where(newer[:, None], logits, out["older"])
    return _softmax(logits).tolist()


# A run.

def _rate(total: int, last: int):
    """The share of the learning rate at each step: up in a straight line, then down in a straight line to 0.

    The `last` steps, if any, get a fall of their own, from LAST_RATE to 0. On one line with the others, the newer
    essays at the end of "older_then_newer" would get only 0.5% of the run's learning rate.
    """
    first = total - last
    warm = max(1, round(WARMUP * first))

    def share(step: int) -> float:
        if step < warm:
            return (step + 1) / warm
        if step < first:
            return (first - step) / (first - warm)
        return LAST_RATE * (total - step) / max(1, last)

    return share


def train(name: str, recipe: Recipe, leave_topic: str | None = None, leave_fold: int | None = None) -> Path:
    """Start the run, or go on with it, and return its folder. A finished run is left as it is."""
    folder = runs.RUNS / name
    described = {**asdict(recipe), "leave_topic": leave_topic, "leave_fold": leave_fold}
    if (folder / "recipe.json").exists() and _described(folder) != described:
        raise ValueError(f"{folder.name} was started with another recipe: give this one a new name")
    if (folder / "model.pt").exists():
        return folder

    # Everything that can go wrong for a plain reason is tried before the run is counted.
    _check_teacher(recipe, leave_topic, leave_fold)
    device = _device()
    if device.type == "cuda" and _free_bytes() < FREE_BYTES:
        raise RuntimeError(f"less than {FREE_BYTES / 1e9} GB of graphics memory is free: something else is using it")
    overall, language = load_overall(recipe.extra), load_language()
    fit, fit_language = _training_essays(overall, language, leave_topic, leave_fold)
    torch.manual_seed(recipe.seed)
    encoder, tokenizer = load_encoder(recipe.size)
    model = EssayMarker(encoder)  # its output layers start from the seed

    runs.start_run(name, recipe, leave_topic, leave_fold)
    folder.mkdir(parents=True, exist_ok=True)
    _write(folder / "recipe.json", lambda p: p.write_text(json.dumps(described) + "\n", encoding="utf-8"))

    teacher = [None] * len(fit)
    if recipe.teacher is not None:
        teacher = _teacher_probabilities(recipe.teacher, fit, device)
    items = [Item(encode(tokenizer, e.text, MAX_TOKENS).ids, e.mark, KINDS.index(e.kind), None, t)
             for e, t in zip(fit, teacher)]
    language_items = [Item(encode(tokenizer, e.text, MAX_TOKENS).ids, None, None, e.scores, None)
                      for e in fit_language]
    plans = [_plan(items, language_items, recipe, epoch) for epoch in range(recipe.epochs)]

    model.to(device)
    heads = [value for key, value in model.named_parameters() if not key.startswith("encoder.")]
    optimiser = torch.optim.AdamW([{"params": list(model.encoder.parameters()), "lr": recipe.lr},
                                   {"params": heads, "lr": recipe.head_lr}], weight_decay=WEIGHT_DECAY)
    total = sum(len(plan) for plan in plans)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimiser, _rate(total, len(plans[-1]) if recipe.standards == "older_then_newer" else 0))

    start, checkpoint = 0, folder / "checkpoint.pt"
    if checkpoint.exists():
        state = torch.load(checkpoint, weights_only=True, map_location="cpu")
        model.load_state_dict(state["model"])
        optimiser.load_state_dict(state["optimiser"])
        schedule.load_state_dict(state["schedule"])
        torch.set_rng_state(state["random"])
        if state["random_cuda"] is not None and device.type == "cuda":
            torch.cuda.set_rng_state(state["random_cuda"])
        start = state["epochs_done"]

    step, limit = sum(len(plan) for plan in plans[:start]), part_limit(recipe.size)
    for epoch in range(start, recipe.epochs):
        model.train()
        began = since = time.monotonic()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        sums, count = {}, 0
        for step_items in plans[epoch]:
            optimiser.zero_grad()
            losses = _backward(model, step_items, recipe, tokenizer.pad_token_id, limit, device)
            torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP, error_if_nonfinite=True)
            rate = optimiser.param_groups[0]["lr"]
            optimiser.step()
            schedule.step()
            step, count = step + 1, count + 1
            for key, value in losses.items():
                sums[key] = sums.get(key, 0.0) + value
            if step % LOG_EVERY == 0:
                _log(folder, {"step": step, "loss": {key: value / count for key, value in sums.items()}, "lr": rate,
                              "seconds": round(time.monotonic() - since, 1)})
                sums, count, since = {}, 0, time.monotonic()
        line = {"epoch": epoch + 1, "steps": len(plans[epoch]),
                "minutes": round((time.monotonic() - began) / 60, 2),
                "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if device.type == "cuda" else None}
        _log(folder, {**line, **_dev_figures(*_dev_tables(model, tokenizer, overall, language, limit, device))})
        # After the log line: a stop in between then repeats a line in the log, and never loses one.
        _save_checkpoint(checkpoint, model, optimiser, schedule, epoch + 1)

    marks, scores = _dev_tables(model, tokenizer, overall, language, limit, device)
    for file, table in (("dev_overall.csv", marks), ("dev_language.csv", scores)):
        _write(folder / file, lambda p: table.to_csv(p, index=False, encoding="utf-8", lineterminator="\n"))
    weights = {key: value.cpu() for key, value in model.state_dict().items()}
    _write(folder / "model.pt", lambda p: torch.save(weights, p))  # last: it says that the run is finished
    checkpoint.unlink(missing_ok=True)  # it is three times the size of the model and has done its work
    return folder


def read_settings(pairs: list[str]) -> dict:
    """--set field=value, each value read as the kind of the field's default."""
    defaults = {field.name: field.default for field in fields(Recipe)}
    settings = {}
    for pair in pairs:
        key, _, value = pair.partition("=")
        if key not in defaults or not value:
            raise ValueError(f"not a setting of the recipe: {pair!r}")
        if isinstance(defaults[key], bool):
            if value.lower() not in ("true", "false"):
                raise ValueError(f"{key} is true or false, not {value!r}")
            settings[key] = value.lower() == "true"
        else:
            kind = str if defaults[key] is None else type(defaults[key])
            settings[key] = kind(value)
    return settings


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Start or resume a training run.")
    parser.add_argument("name")
    parser.add_argument("--set", nargs="+", action="extend", default=[], metavar="FIELD=VALUE")
    parser.add_argument("--leave-topic")
    parser.add_argument("--leave-fold", type=int)
    args = parser.parse_args(argv)
    try:
        recipe = Recipe(**read_settings(args.set))
    except ValueError as error:
        parser.error(str(error))
    train(args.name, recipe, args.leave_topic, args.leave_fold)
    if args.leave_topic is None and args.leave_fold is None:
        print(json.dumps(asdict(dev_score(args.name)), indent=2, ensure_ascii=False))
    else:
        print("Done. No score is shown: one for a left-out topic would be a look at new-topic results.")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
