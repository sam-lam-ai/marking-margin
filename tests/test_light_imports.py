"""GitHub installs requirements.txt only. A test file that loads a training package at the top, itself or through what
it imports, would stop the whole Python run there, though every test passes on a machine that has the packages."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# What requirements-train.txt adds, and the tokenizer library that comes with transformers.
ABSENT = ["torch", "transformers", "tokenizers", "onnx", "onnxscript", "onnxruntime", "pyzipper"]


# Put first among the import finders, so that each name is as unknown as on a machine without the package. (A None in
# sys.modules would not do: scipy takes any entry there for a loaded package.)
BLOCK = """
import sys
class Absent:
    def find_spec(self, name, path=None, target=None):
        if name.partition(".")[0] in %r:
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
sys.meta_path.insert(0, Absent())
import pytest
sys.exit(pytest.main(["--collect-only", "-q", "-p", "no:cacheprovider"]))
""" % (ABSENT,)


def test_every_test_file_loads_without_the_models_packages():
    found = subprocess.run([sys.executable, "-c", BLOCK], cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
                           errors="replace")
    assert found.returncode == 0, found.stdout[-3000:] + found.stderr[-3000:]
