"""The one run that opens the locked test files and works out every published result.

    python -m eval.final_run --columns    # the column names of the test files, nothing else
    python -m eval.final_run --rehearse   # dev essays arranged like the test files; writes to var/rehearsal/
    python -m eval.final_run --run        # once, after python -m eval.freeze

The stages are in eval/stages.py, the measures in eval/measures.py. A run that stops goes on where it was. This is the
only code that names the test files.
"""
import argparse
import ctypes
import json
import os
import subprocess
import sys
import traceback
from contextlib import contextmanager
from datetime import datetime
from importlib import metadata
from pathlib import Path

import pandas as pd

os.environ["HF_HUB_OFFLINE"] = "1"  # nothing in the run needs the internet
# The stages print counts and times only, so the model loader keeps its report and progress bar to itself.
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
os.environ["TQDM_DISABLE"] = "1"

from eval import freeze, measures, stages
from eval.freeze import StopRun
from marker.config import RESULTS, ROOT, SEED, VAR
from marker.data import ASAP_GROUPS, language_table, marked_table, read_splits, zip_csv, ratings_for
from marker.download import FILES
from marker import llm
from marker.llm import OllamaError

# The test files: key, password (printed in each dataset's README).
ASAP_TEST = ("asap/test.zip", b"asap2_test")
ELLIPSE_TEST = ("ellipse/test.zip", b"ellipse_test")
REHEARSAL = VAR / "rehearsal"
NEEDED = ("asap/train.zip", "ellipse/train.csv", "ellipse/raw_ratings.zip", "csee/data.csv")
LLM_REHEARSAL, EXAM_REHEARSAL = 30, 500
PACKAGES = ("numpy", "pandas", "torch", "transformers", "onnxruntime")


# Where the essays come from. Both readings go through the same three parsers.

def _asap_table(raw: pd.DataFrame) -> pd.DataFrame:
    return marked_table(raw, "essay_id", "score", "grade_level", ASAP_GROUPS)


def _exam_table(raw: pd.DataFrame) -> pd.DataFrame:
    """CSEE. The row number is the id: nothing says that the file's own ids are unique across its exam topics."""
    return pd.DataFrame({"id": [f"c{n}" for n in range(len(raw))], "text": raw["essay"],
                         "topic": raw["prompt_id"].astype(str),
                         "teacher": pd.to_numeric(raw["overall_score"], errors="coerce")})


def test_tables() -> dict:
    key, password = ASAP_TEST
    asap = zip_csv(key, password, dtype={"essay_id": str})
    key, password = ELLIPSE_TEST
    language = zip_csv(key, password, dtype={"text_id_kaggle": str})
    exam = pd.read_csv(ROOT / FILES["csee/data.csv"].target, encoding="utf-8")
    return {"asap": _asap_table(asap), "language": language_table(language), "csee": _exam_table(exam)}


def rehearsal_tables() -> dict:
    """Dev essays in the columns of the test files. For CSEE: dev essays with their marks stretched to 0-20, so that no
    real exam result is seen early.
    """
    dev = {source: [i for i, (kind, split, _) in read_splits(source).items() if split == "dev" and kind != "older"]
           for source in ("asap", "ellipse")}
    asap = zip_csv("asap/train.zip", dtype={"essay_id": str})
    asap = asap[asap["essay_id"].isin(dev["asap"])]
    language = pd.read_csv(ROOT / FILES["ellipse/train.csv"].target, dtype={"text_id_kaggle": str}, encoding="utf-8")
    some = asap.sample(min(EXAM_REHEARSAL, len(asap)), random_state=SEED)
    exam = pd.DataFrame({"essay_id": some["essay_id"], "prompt_id": pd.factorize(some["prompt_name"], sort=True)[0],
                         "essay": some["full_text"], "overall_score": (some["score"] - 1) * 4})
    language = language[language["text_id_kaggle"].isin(dev["ellipse"])]
    return {"asap": _asap_table(asap), "language": language_table(language), "csee": _exam_table(exam)}


def final_source() -> stages.Source:
    return stages.Source(test_tables, ratings_for, learned_from=("fit", "dev"))


def rehearsal_source() -> stages.Source:
    # The dev essays play the test essays, so they are not among those learned from.
    return stages.Source(rehearsal_tables, ratings_for, learned_from=("fit",), llm_size=LLM_REHEARSAL)


# What must be in order before a long run.

def _on_battery() -> bool:
    command = ("Add-Type -AssemblyName System.Windows.Forms; "
               "[System.Windows.Forms.SystemInformation]::PowerStatus.PowerLineStatus")
    answer = subprocess.run(["powershell", "-NoProfile", "-Command", command], capture_output=True, text=True)
    return answer.stdout.strip() == "Offline"


def preflight(files: tuple[str, ...]) -> dict[str, str]:
    """Fail for a plain reason now, and not hours later. Returns the files' SHA-256, checked before one is opened."""
    paths = {key: ROOT / FILES[key].target for key in files}
    missing = [key for key, path in paths.items()
               if not path.is_file() or FILES[key].size not in (None, path.stat().st_size)]
    if missing:
        raise StopRun(f"not downloaded or incomplete: {', '.join(missing)} (python -m marker.download)")
    recorded = json.loads((ROOT / "data" / "checksums.json").read_text(encoding="utf-8"))
    checked = {key: freeze.sha256(FILES[key].target) for key in files}
    other = [key for key in files if checked[key] != recorded[key]]
    if other:
        raise StopRun(f"not the file that data/checksums.json records: {', '.join(other)} "
                      "(delete it, then python -m marker.download)")
    if os.name == "nt" and _on_battery():
        raise StopRun("the laptop runs on battery: plug it in, then run the same command again")
    if freeze.sha256("var/export/marker.int8.onnx") != stages.site_settings()["model"]["sha256"]:
        raise StopRun("var/export/marker.int8.onnx is not the model file that web/settings.json names")
    stages.check_card(4)
    stages.check_llm()
    return checked


@contextmanager
def awake():
    """Keep Windows from going to sleep until the run has ended."""
    if os.name != "nt":
        yield
        return
    continuous, system_required = 0x80000000, 0x00000001
    ctypes.windll.kernel32.SetThreadExecutionState(continuous | system_required)
    try:
        yield
    finally:
        ctypes.windll.kernel32.SetThreadExecutionState(continuous)


def quietly(run, folder: Path) -> None:
    """Run, and report a fault without its message, which could quote an essay or a mark. The whole of it goes to a log
    in `folder`.
    """
    try:
        run()
    except (StopRun, OllamaError) as stopped:  # our own messages, which quote neither
        sys.exit(f"stopped: {stopped}")
    except Exception as error:
        folder.mkdir(parents=True, exist_ok=True)
        log = folder / "error.log"
        log.write_text(traceback.format_exc(), encoding="utf-8")
        places = [f"  {Path(f.filename).name}:{f.lineno} in {f.name}"
                  for f in traceback.extract_tb(error.__traceback__)]
        said = (f"{type(error).__name__}. The full message, which may quote data, is in {log.name}, "
                "beside the saved marks.")
        sys.exit("\n".join(["stopped by a fault:", *places, said]))


# Writing.

def write_results(folder: Path, results: dict, marks: Path) -> None:
    """All seven are turned into text before the first is written. `marks` keeps a note that they were."""
    texts = {name: json.dumps(results[name.removesuffix(".json")], indent=2, ensure_ascii=False, allow_nan=False) + "\n"
             for name in freeze.RESULT_FILES}
    # From here on --after-crash is refused, also if the results files are deleted afterwards.
    stages.write_whole(marks / freeze.WRITTEN, lambda partial: partial.write_text("", encoding="utf-8"))
    for name, text in texts.items():
        stages.write_whole(folder / name, lambda partial: partial.write_text(text, encoding="utf-8", newline="\n"))


def note_start(marks: Path, files: dict[str, str]) -> dict:
    """Write down that the files are about to be opened, and by which commit. From then on only --after-crash may
    renew the freeze. Returns what the lock file says about the start.
    """
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True)
    started = {"commit": commit.stdout.strip(), "date": datetime.now().astimezone().isoformat(timespec="seconds"),
               "files": files}
    stages.write_whole(marks / freeze.STARTED,
                       lambda partial: partial.write_text(json.dumps(started), encoding="utf-8"))
    return started


def lock_content(job: stages.Job, started: dict) -> dict:
    opened = job.opened
    return {**started, "date": datetime.now().astimezone().isoformat(timespec="seconds"),
            "essays": {name: opened[name]["counts"] for name in stages.SETS},
            "packages": {name: metadata.version(name) for name in PACKAGES},
            "ollama_version": {"run": stages.read_json(job.folder / stages.OLLAMA_VERSIONS),
                               "dev": stages.llm_settings()["ollama_version"]},
            "llm_digest": stages.llm_settings()["digest"]}


def make(job: stages.Job, results_dir: Path, files: dict[str, str], recheck=lambda: None) -> None:
    """`files` are the checked SHA-256 of the files to be opened. `recheck` compares the frozen hashes once more, in
    case a file changed while the stages ran.
    """
    started = note_start(job.folder, files)
    stages.run(job)
    results = measures.build(job)
    empty = [row["id"] for row in results["targets"] if row["value"] is None]
    if empty:  # a fault to repair, which can't be done once a results file exists
        raise StopRun(f"no value could be worked out for target {', '.join(empty)}: nothing is written")
    # Worked out before anything is written: results without a lock could be neither locked nor fixed.
    lock = json.dumps(lock_content(job, started), indent=2) + "\n"
    recheck()
    write_results(results_dir, results, job.folder)
    stages.write_whole(results_dir / freeze.LOCK,
                       lambda partial: partial.write_text(lock, encoding="utf-8", newline="\n"))
    print(f"written: the seven results files and {freeze.LOCK}")


def _columns() -> None:
    for title, (key, password) in (("ASAP 2.0 test", ASAP_TEST), ("ELLIPSE test", ELLIPSE_TEST)):
        print(f"{title}: {', '.join(zip_csv(key, password, nrows=0).columns)}")


def _rehearse() -> None:
    with awake():
        files = preflight(NEEDED)
        make(stages.Job(REHEARSAL / "marks", rehearsal_source()), REHEARSAL / "results", files)


def _final() -> None:
    freeze.guard()
    with awake():
        files = preflight((*NEEDED, ASAP_TEST[0], ELLIPSE_TEST[0]))
        make(stages.Job(ROOT / freeze.STAGES, final_source()), RESULTS, files, recheck=freeze.check_frozen)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="The one final run.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--columns", action="store_true", help="print the column names of the test files")
    mode.add_argument("--rehearse", action="store_true", help="do it all on dev essays")
    mode.add_argument("--run", action="store_true", help="open the test files, once")
    args = parser.parse_args(argv)
    if args.columns:
        _columns()
    elif args.rehearse:
        quietly(_rehearse, REHEARSAL)
    else:
        quietly(_final, ROOT / freeze.STAGES)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
