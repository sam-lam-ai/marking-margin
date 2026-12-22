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
