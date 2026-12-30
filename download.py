"""Download the weights and the tokenizer into local/ (1.1 GB), and the prebuilt files of this version into build/.

Usage: python download.py [qwen3] [--draft]
qwen3: for Qwen3-1.7B, into local/qwen3/ and build/qwen3/. Otherwise for LFM3-1.7B
--draft: also the draft model LFM3-1.7B-DFlash2 (232 MB)"""
import hashlib
from pathlib import Path
import sys
import urllib.request
import zipfile

from models import DRAFT, MODELS

ROOT = Path(__file__).resolve().parent
LOCAL, BUILD = ROOT / "local", ROOT / "build"
VERSION, ARCHIVE = "v0.1.0", "HIJU-win-x64.zip"
PREBUILT = (f"https://github.com/tomhda/HIJU/releases/download/{VERSION}/{ARCHIVE}", "afe70ac13098c7e5cd3267114e44a97a876f94f060e4dfeee3d66e4484f0eb78")
RELEASE = BUILD / "release.txt"
# Older engines also used v0.1.0. Identify the actual binaries, not just the version.
BUILD_ID = f"HIJU {VERSION} {PREBUILT[1]}"


def fetch(name, url, sha256, folder=LOCAL):
    """Download `url` to `folder`/`name` unless it is there, and check its hash."""
    path = folder / name
    if path.is_file():
        if name != ARCHIVE or hashlib.sha256(path.read_bytes()).hexdigest() == sha256:
            return path
    folder.mkdir(parents=True, exist_ok=True)
    part, digest, done = path.with_name(name + ".part"), hashlib.sha256(), 0
    with urllib.request.urlopen(url) as source, part.open("wb") as out:
        total = int(source.headers["Content-Length"])
        while block := source.read(1 << 20):
            out.write(block)
            digest.update(block)
            done += len(block)
            if sys.stdout.isatty():
                print(f"\r{name}: {done >> 20} / {total >> 20} MB", end="", flush=True)
    print(f"\r{name}: {done >> 20} MB" + " " * 12)
    if digest.hexdigest() != sha256:
        part.unlink()
        raise SystemExit(f"{name}: the SHA-256 does not match")
    part.replace(path)
    return path


def prebuilt():
    """The NPU kernels and engine.dll, unless build.py has built them here."""
    if (BUILD / "engine.dll").is_file() and (not RELEASE.is_file() or RELEASE.read_text() == BUILD_ID):
        return
    archive = fetch(ARCHIVE, *PREBUILT)
    with zipfile.ZipFile(archive) as z:
        z.extractall(BUILD)
    archive.unlink()
    RELEASE.write_text(BUILD_ID)


if __name__ == "__main__":
    name = "qwen3" if "qwen3" in sys.argv[1:] else "lfm3"
    model = MODELS[name]
    if "--draft" in sys.argv[1:] and name != "lfm3":
        raise SystemExit("--draft is for LFM3-1.7B only")
    fetch("model.gguf", *model.weights, model.local)
    fetch("tokenizer.json", *model.tokenizer, model.local)
    if "--draft" in sys.argv[1:]:
        fetch("draft.gguf", *DRAFT)
    if model.prebuilt:
        prebuilt()
    elif not (model.build / "engine.dll").is_file():
        print(f"Next, build the NPU kernels and engine.dll: python build.py {name}")
