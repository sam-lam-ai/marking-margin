"""Freeze what the final run uses, and guard the one run.

    python -m eval.freeze                                 # writes eval/freeze.json: path -> sha256
    python -m eval.freeze --after-crash "what was fixed"  # renews the hashes of code files only

"code" may be fixed after a crash, as long as no results file has been written. "fixed" (models, settings, cut-offs,
rules, the splits and the training files) never changes.
"""
import argparse
import hashlib
import json
import subprocess
from datetime import datetime
from pathlib import Path

from marker.config import ROOT

FREEZE = ROOT / "eval" / "freeze.json"
RESULT_FILES = ("overall.json", "new_topics.json", "language.json", "fairness.json", "comparison.json", "school.json",
                "targets.json")
LOCK = "final.lock.json"
STAGES = "var/final"  # where the real run keeps its marks
STARTED = "started.json"  # written there before a test file is opened
WRITTEN = "results_written"  # written there just before the first results file
_CODE = ("marker/*.py", "eval/*.py")
_TOKENIZER = ("config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")


class StopRun(Exception):
    """A reason not to go on. Its message holds no essay and no mark, so it can be shown."""


def fixed_files() -> list[str]:
    topics = json.loads((ROOT / "eval" / "newtopic_settings.json").read_text(encoding="utf-8"))
    runs = [topics["site_run"], *(topic["run"] for topic in topics["topics"].values())]
    return ["web/settings.json", "web/common_words.json", "web/odd_pairs.json", "eval/newtopic_settings.json",
            "eval/llm_settings.json", "eval/results/browser_speed.json", "marker/prompts/rubric.md",
            "data/splits.csv", "data/raw/asap/train.zip", "data/raw/ellipse/train.csv", "var/export/marker.int8.onnx",
            *(f"var/runs/{run}/{name}" for run in runs for name in ("model.pt", "recipe.json")),
            *(f"var/models/ettin-68m/{name}" for name in _TOKENIZER)]


def sha256(name: str) -> str:
    path = ROOT / name
    if not path.is_file():
        raise StopRun(f"missing file: {name}")
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def hashes() -> dict[str, dict[str, str]]:
    fixed = fixed_files()
    code = sorted(p.relative_to(ROOT).as_posix() for pattern in _CODE for p in ROOT.glob(pattern))
    return {"code": {name: sha256(name) for name in code}, "fixed": {name: sha256(name) for name in fixed}}


def _changed(frozen: dict, now: dict) -> list[str]:
    return sorted(name for name in frozen.keys() | now.keys() if frozen.get(name) != now.get(name))


def _frozen() -> dict:
    if not FREEZE.is_file():
        raise StopRun("nothing is frozen: run python -m eval.freeze and commit eval/freeze.json")
    return json.loads(FREEZE.read_text(encoding="utf-8"))


def _write(content: dict) -> None:
    FREEZE.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8", newline="\n")


def _results_present() -> list[str]:
    return [name for name in (*RESULT_FILES, LOCK) if (ROOT / "eval" / "results" / name).exists()]


def _run_folders() -> list[Path]:
    """The real run's folder, and any that was moved aside under a name that still starts the same way."""
    return list((ROOT / "var").glob("final*"))


def check_tree() -> None:
    """Everything committed, so that the lock file's commit says what ran. The results themselves don't count: a stop
    while they were being written must not block the resume.
    """
    status = subprocess.run(["git", "status", "--porcelain", "--untracked-files=all"], cwd=ROOT, capture_output=True,
                            text=True, encoding="utf-8", check=True).stdout
    outputs = {f"eval/results/{name}{end}" for name in RESULT_FILES for end in ("", ".part")}
    dirty = [line[3:] for line in status.splitlines() if line[3:] not in outputs]
    if dirty:
        raise StopRun(f"uncommitted files: {', '.join(dirty)}")


def guard() -> None:
    """What must be true before the locked files are opened."""
    if (ROOT / "eval" / "results" / LOCK).exists():
        raise StopRun("the final run has already been made. It runs once.")
    check_frozen()
    check_tree()


def check_frozen() -> None:
    frozen, now = _frozen(), hashes()
    changed = _changed(frozen["code"], now["code"]) + _changed(frozen["fixed"], now["fixed"])
    if changed:
        raise StopRun(f"changed since the freeze: {', '.join(changed)}")


def freeze() -> None:
    if _results_present() or _run_folders():
        raise StopRun('the final run has started: only python -m eval.freeze --after-crash "reason" may follow')
    _write({**hashes(), "date": datetime.now().astimezone().isoformat(timespec="minutes"), "after_crash": []})


def after_crash(reason: str) -> None:
    present = _results_present()
    if present:
        raise StopRun(f"results exist ({', '.join(present)}): nothing may change now")
    if any((folder / WRITTEN).exists() for folder in _run_folders()):
        raise StopRun("results have been written once: nothing may change now, also without the results files")
    if not reason.strip():
        raise StopRun("say what was fixed")
    frozen, now = _frozen(), hashes()
    changed = _changed(frozen["fixed"], now["fixed"])
    if changed:
        raise StopRun(f"models and settings never change after the freeze, but these did: {', '.join(changed)}")
    files = _changed(frozen["code"], now["code"])
    date = datetime.now().astimezone().isoformat(timespec="minutes")
    log = [*frozen["after_crash"], {"date": date, "reason": reason, "files": files}]
    _write({**frozen, "code": now["code"], "after_crash": log})
    with (ROOT / "docs" / "decisions.md").open("a", encoding="utf-8", newline="\n") as file:
        file.write(f"\n## A fault in the final run, {date[:10]}\n\n"
                   "Decision: fix the fault and resume the run; no results file existed. "
                   f"Changed: {', '.join(files)}.\n"
                   f"Reason: {reason.strip()}\n")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Freeze what the final run uses.")
    parser.add_argument("--after-crash", metavar="REASON")
    args = parser.parse_args(argv)
    try:
        freeze() if args.after_crash is None else after_crash(args.after_crash)
    except StopRun as stopped:
        raise SystemExit(str(stopped))
    print(f"written: {FREEZE.name}. Commit it before the run.")


if __name__ == "__main__":
    # The run catches StopRun from the module "eval.freeze", so this file must not be a second copy of it.
    from eval.freeze import main as frozen_main

    frozen_main()
