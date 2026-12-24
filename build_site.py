"""Put the website together in site/: our pages and scripts, the results files, and, with a model, the two libraries,
the model and its tokenizer. From the command line, only the published model and tokenizer are accepted."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

from marker.config import RESULTS, ROOT, SIZE

SITE = ROOT / "site"
WEB = ROOT / "web"
NODE = ROOT / "node_modules"
# Libraries come from node_modules (pinned by package-lock.json), so no large file sits in git.
LIBRARIES = (
    "onnxruntime-web/dist/ort.wasm.min.mjs",
    "onnxruntime-web/dist/ort-wasm-simd-threaded.mjs",
    "onnxruntime-web/dist/ort-wasm-simd-threaded.wasm",
    "@huggingface/tokenizers/dist/tokenizers.min.mjs",
    "@huggingface/tokenizers/LICENSE",  # Apache 2.0 asks for its text beside every copy
)
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json")
CHECKSUMS = ROOT / "data" / "checksums.json"
# The results files that the pages read.
NEEDED_RESULTS = ("targets", "new_topics", "overall", "comparison", "fairness", "language", "school", "bad_inputs",
                  "joined_essays", "browser_speed", "verdict_sim", "final.lock")


def _sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _published_name(model_path: Path) -> str:
    """The name web/settings.json gives to this very file, which the pages ask for; any other file keeps its own."""
    settings = WEB / "settings.json"
    if settings.is_file():
        model = json.loads(settings.read_text(encoding="utf-8"))["model"]
        if model["sha256"] == _sha256(model_path):
            return model["file"]
    return model_path.name


def _check_inputs(model_path: Path | None, tokenizer_dir: Path | None) -> None:
    """Stop, naming the file, before anything is emptied: a half-built site must never be published."""
    data = [*(RESULTS / f"{name}.json" for name in NEEDED_RESULTS), WEB / "quoted.json", WEB / "strings.json"]
    needed = list(data)
    if model_path is not None:
        needed += [model_path, *(tokenizer_dir / name for name in TOKENIZER_FILES),
                   *(NODE / library for library in LIBRARIES)]
    for path in needed:
        if not path.is_file():
            raise SystemExit(f"The site was not built: {path.name} is missing ({path}).")
    for path in data:
        try:
            json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            raise SystemExit(f"The site was not built: {path.name} can't be read.") from None


def _check_published(model_path: Path, tokenizer_dir: Path) -> None:
    """The model must be the file in web/settings.json and the tokenizer the one that was downloaded and tested."""
    wanted = json.loads((WEB / "settings.json").read_text(encoding="utf-8"))["model"]["sha256"]
    if _sha256(model_path) != wanted:
        raise SystemExit(f"The site was not built: {model_path.name} is not the published model "
                         "(web/settings.json has another SHA-256).")
    checksums = json.loads(CHECKSUMS.read_text(encoding="utf-8"))
    for name in TOKENIZER_FILES:
        if _sha256(tokenizer_dir / name) != checksums[f"ettin-{SIZE}/{name}"]:
            raise SystemExit(f"The site was not built: {name} is not the published tokenizer "
                             "(data/checksums.json has another SHA-256).")


def build(out_dir: Path, model_path: Path | None = None, tokenizer_dir: Path | None = None) -> None:
    """Without a model only the pages that need none work: the check page, for one."""
    if (model_path is None) != (tokenizer_dir is None):
        raise ValueError("give a model and its tokenizer together, or neither")
    _check_inputs(model_path, tokenizer_dir)
    # Nothing from an earlier build may stay in the published folder. Only site/ is ever emptied.
    if out_dir.resolve() == SITE.resolve() and out_dir.exists():
        shutil.rmtree(out_dir)
    shutil.copytree(WEB, out_dir, dirs_exist_ok=True)
    (out_dir / "results").mkdir(exist_ok=True)
    for result in RESULTS.glob("*.json"):
        shutil.copy(result, out_dir / "results")
    if model_path is None:
        return
    for folder in (out_dir / "vendor", out_dir / "tokenizer"):
        folder.mkdir(exist_ok=True)
    for library in LIBRARIES:
        shutil.copy(NODE / library, out_dir / "vendor")
    for name in TOKENIZER_FILES:
        shutil.copy(tokenizer_dir / name, out_dir / "tokenizer")
    shutil.copy(model_path, out_dir / _published_name(model_path))


def main(arguments: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, help="the .onnx file")
    parser.add_argument("--tokenizer", type=Path, help="the folder that holds tokenizer.json")
    args = parser.parse_args(arguments)
    if (args.model is None) != (args.tokenizer is None):
        raise SystemExit("The site was not built: give --model and --tokenizer together, or neither.")
    if args.model:
        _check_inputs(args.model, args.tokenizer)
        _check_published(args.model, args.tokenizer)
    build(SITE, args.model, args.tokenizer)


if __name__ == "__main__":
    main()
