"""Put the website together in site/: our pages and scripts, the results files, and, with a model, the two libraries,
the model and its tokenizer."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

from marker.config import RESULTS, ROOT

SITE = ROOT / "site"
WEB = ROOT / "web"
NODE = ROOT / "node_modules"
# Libraries come from node_modules (pinned by package-lock.json), so no large file sits in git.
LIBRARIES = (
    "onnxruntime-web/dist/ort.wasm.min.mjs",
    "onnxruntime-web/dist/ort-wasm-simd-threaded.mjs",
    "onnxruntime-web/dist/ort-wasm-simd-threaded.wasm",
    "@huggingface/tokenizers/dist/tokenizers.min.mjs",
)
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json")


def _published_name(model_path: Path) -> str:
    """The name web/settings.json gives to this very file, which the pages ask for; any other file keeps its own."""
    settings = WEB / "settings.json"
    if settings.is_file():
        model = json.loads(settings.read_text(encoding="utf-8"))["model"]
        with model_path.open("rb") as file:
            if model["sha256"] == hashlib.file_digest(file, "sha256").hexdigest():
                return model["file"]
    return model_path.name


def build(out_dir: Path, model_path: Path | None = None, tokenizer_dir: Path | None = None) -> None:
    """Without a model only the pages that need none work: the check page, for one."""
    if (model_path is None) != (tokenizer_dir is None):
        raise ValueError("give a model and its tokenizer together, or neither")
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, help="the .onnx file")
    parser.add_argument("--tokenizer", type=Path, help="the folder that holds tokenizer.json")
    args = parser.parse_args()
    build(SITE, args.model, args.tokenizer)
