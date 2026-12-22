"""Checks that no secrets, private paths or co-author trailers are tracked.

Extra patterns that should not themselves be published can be kept, one regular
expression per line, in .git/info/hygiene-patterns (inside .git, so never committed).
"""
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
THIS_FILE = "tests/test_repo_hygiene.py"
LOCAL_PATTERNS = ROOT / ".git" / "info" / "hygiene-patterns"
MAX_BYTES = 5_000_000
GENERIC = [
    r"sk-ant-[A-Za-z0-9_\-]{10,}",           # API keys
    r"EAA[A-Za-z0-9]{20,}",                  # Meta access tokens
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    r"[Cc]:[\\/]+Users[\\/]",                # absolute Windows home paths
    r"(?i)co-authored-by",
]


def scan(text: str, patterns: list[str]) -> list[str]:
    return [p for p in patterns if re.search(p, text)]


def local_patterns() -> list[str]:
    if not LOCAL_PATTERNS.is_file():
        return []
    lines = LOCAL_PATTERNS.read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip() and not line.startswith("#")]


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
                          check=True).stdout


def tracked_files() -> list[str]:
    return [f for f in git("ls-files").splitlines() if f]


def test_scan_catches_known_bad_samples():
    assert scan("key=sk-ant-api03-abcdefghijklmnop", GENERIC)
    assert scan("Co-authored-by: someone <x@y.z>", GENERIC)
    assert scan(r"open C:\Users\someone\notes.txt", GENERIC)
    assert not scan("An ordinary sentence about essays.", GENERIC)


def test_tracked_files_are_clean():
    extra = local_patterns()
    hits = []
    for name in tracked_files():
        if name == THIS_FILE:
            continue
        path = ROOT / name
        if path.stat().st_size > MAX_BYTES:
            hits.append((name, "larger than 5 MB"))
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        patterns = GENERIC if name == "LICENSE" else GENERIC + extra
        hits += [(name, p) for p in scan(text, patterns)]
    assert hits == []


def test_env_file_not_tracked():
    assert ".env" not in tracked_files()


def test_commit_messages_have_no_co_author_trailers():
    assert not re.search(r"(?i)co-authored-by", git("log", "--format=%B"))
