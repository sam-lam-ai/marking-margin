"""Put the website together in site/: our pages and scripts, the two libraries, the model and its tokenizer."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

from marker.config import ROOT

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


def build(out_dir: Path, model_path: Path, tokenizer_dir: Path) -> None:
    # Nothing from an earlier build may stay in the published folder. Only site/ is ever emptied.
    if out_dir.resolve() == SITE.resolve() and out_dir.exists():
        shutil.rmtree(out_dir)
    for folder in (out_dir / "vendor", out_dir / "tokenizer"):
        folder.mkdir(parents=True, exist_ok=True)
    shutil.copytree(WEB, out_dir, dirs_exist_ok=True)
    for library in LIBRARIES:
        shutil.copy(NODE / library, out_dir / "vendor")
    for name in TOKENIZER_FILES:
        shutil.copy(tokenizer_dir / name, out_dir / "tokenizer")
    shutil.copy(model_path, out_dir / _published_name(model_path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="the .onnx file")
    parser.add_argument("--tokenizer", type=Path, required=True, help="the folder that holds tokenizer.json")
    args = parser.parse_args()
    build(SITE, args.model, args.tokenizer)
