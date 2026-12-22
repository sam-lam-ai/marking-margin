"""The remote files the project uses, pinned to a revision, and the one way to download them."""
import hashlib
import json
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from marker.config import ROOT

USER_AGENT = "marking-margin/0.1"


@dataclass(frozen=True)
class RemoteFile:
    url: str
    target: str  # relative to the project folder
    size: int | None  # in bytes; None when it is not known in advance


# size: (revision, bytes of pytorch_model.bin)
ETTIN = {
    "68m": ("ac19ae4bc51093b31c475665ac872a936d056cc2", 273_868_198),
    "32m": ("1b8ba06455dd44f80fc9c1ca9e22806157a57379", 128_345_969),
    "17m": ("987607455c61e7a5bbc85f7758e0512ea6d0ae4c", 67_669_371),
}
ETTIN_NAMES = ("config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
               "pytorch_model.bin")

FILES: dict[str, RemoteFile] = {
    f"ettin-{size}/{name}": RemoteFile(
        url=f"https://huggingface.co/jhu-clsp/ettin-encoder-{size}/resolve/{revision}/{name}",
        target=f"var/models/ettin-{size}/{name}",
        size=weights if name == "pytorch_model.bin" else None,
    )
    for size, (revision, weights) in ETTIN.items()
    for name in ETTIN_NAMES
}

_ASAP = "https://raw.githubusercontent.com/scrosseye/ASAP_2.0/060ab225ca0984c0bf43ff222bf6bb2bc6195b6f/"
_ELLIPSE = "https://raw.githubusercontent.com/scrosseye/ELLIPSE-Corpus/710963bbf1acf23a28e40643d9f937d06f047dd4/"
_DRIVE = "https://drive.usercontent.google.com/download?export=download&confirm=t&id="
_CSEE = ("https://huggingface.co/datasets/Xiaochr/Chinese-Student-English-Essay/resolve/"
         "4b3c29ea6aa66862ab77fe789efd127188fe0adf/")
# key: (address, bytes). The two test sets are opened only by the final run.
_DATASETS = {
    "asap/train.zip": (_ASAP + "ASAP_2_Final_github_train.zip", 11_240_696),
    "asap/test.zip": (_ASAP + "ASAP_2_Final_github_test.zip", 4_377_278),
    "asap/rubric.docx": (_ASAP + "asap_scoring_rubric.docx", None),
    "ellipse/train.csv": (_ELLIPSE + "ELLIPSE_Final_github_train.csv", 9_861_486),
    "ellipse/test.zip": (_ELLIPSE + "ELLIPSE_Final_github_test.zip", 1_900_327),
    "ellipse/raw_ratings.zip": (_ELLIPSE + "ellipsis_raw_rater_scores_anon_all_essay.zip", 6_227_206),
    "ellipse/rubrics.docx": (_ELLIPSE + "ELL_Rubrics.docx", None),
    "persuade/train.csv": (_DRIVE + "13phHyDzIsb0MHyJr6q-B-qIa9P2tM135", 616_894_963),
    "persuade/test.zip": (_DRIVE + "1K1SIJiG-2zWgMlTzxQeYOcLwOsFaVel1", 14_060_214),
    "csee/data.csv": (_CSEE + "CSEE_data.csv", 14_936_593),
    "csee/rubrics.md": (_CSEE + "rubrics.md", None),
}
FILES.update({key: RemoteFile(url, f"data/raw/{key}", size) for key, (url, size) in _DATASETS.items()})


def fetch(key: str) -> Path:
    """Download FILES[key] unless it is already complete, and return its path.

    The bytes go to a *.part file first, so a transfer that breaks off never looks like a finished file.
    """
    remote = FILES[key]
    target = ROOT / remote.target
    if target.is_file() and (remote.size is None or target.stat().st_size == remote.size):
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    digest, received = hashlib.sha256(), 0
    try:
        request = urllib.request.Request(remote.url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(request, timeout=60) as response, part.open("wb") as out:
            # Google Drive answers a failed download with a page and a success status.
            if response.headers.get_content_type() == "text/html":
                raise OSError(f"{key}: the server sent a web page instead of the file")
            announced = response.headers.get("Content-Length")
            while chunk := response.read(1 << 20):
                out.write(chunk)
                digest.update(chunk)
                received += len(chunk)
        if announced is not None and received != int(announced):
            raise OSError(f"{key}: received {received} bytes, the server announced {announced}")
        if remote.size is not None and received != remote.size:
            raise OSError(f"{key}: received {received} bytes, expected {remote.size}")
        os.replace(part, target)
    finally:
        part.unlink(missing_ok=True)
    _log_checksum(key, digest.hexdigest())
    return target


def _log_checksum(key: str, sha256: str) -> None:
    log = ROOT / "data" / "checksums.json"
    log.parent.mkdir(parents=True, exist_ok=True)
    sums = json.loads(log.read_text(encoding="utf-8")) if log.is_file() else {}
    sums[key] = sha256
    log.write_text(json.dumps(sums, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    for key in _DATASETS:
        print(key, fetch(key).stat().st_size, flush=True)
