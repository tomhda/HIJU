"""Download the weights and the tokenizer into local/ (1.1 GB), and the prebuilt files of this version into build/.

Usage: python download.py [MODEL] [--draft]
MODEL: the name of a file in configs/, for example qwen3 for Qwen3-1.7B, into local/qwen3/ and build/qwen3/. Otherwise for LFM3-1.7B
--draft: also the draft model LFM3-1.7B-DFlash2 (232 MB)"""
import hashlib
from pathlib import Path
import sys
import urllib.request
import zipfile

from models import MODELS, choose

ROOT = Path(__file__).resolve().parent
LOCAL = ROOT / "local"
VERSION = "v0.4.0"
RELEASE = "release.txt"  # in the build folder of a model: where its files came from


def fetch(name, url, sha256, folder=LOCAL):
    """Download `url` to `folder`/`name` unless it is there, and check its hash."""
    path = folder / name
    if path.is_file():
        if path.suffix != ".zip" or hashlib.sha256(path.read_bytes()).hexdigest() == sha256:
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


def prebuilt(model):
    """The NPU kernels and engine.dll, unless build.py has built them here."""
    release, (name, sha256) = model.build / RELEASE, model.prebuilt
    source = f"HIJU {VERSION} {sha256}"
    if (model.build / "engine.dll").is_file() and (not release.is_file() or release.read_text() == source):
        return
    archive = fetch(name, f"https://github.com/tomhda/HIJU/releases/download/{VERSION}/{name}", sha256)
    with zipfile.ZipFile(archive) as z:
        z.extractall(model.build)
    archive.unlink()
    release.write_text(source)


if __name__ == "__main__":
    model = MODELS[choose(sys.argv[1:], "--draft", models=MODELS)]
    if "--draft" in sys.argv[1:] and not model.draft:
        raise SystemExit("--draft is for LFM3-1.7B only")
    if model.weights:
        fetch("model.gguf", *model.weights, model.local)
    else:
        print(f"The weights of {model.name} are not downloaded: make them with convert.py")
    if model.guess:
        fetch("guess.gguf", *model.guess, model.local)
    fetch("tokenizer.json", *model.tokenizer, model.local)
    if "--draft" in sys.argv[1:]:
        fetch("draft.gguf", *model.draft, model.local)
    if model.prebuilt:
        prebuilt(model)
    else:
        print(f"The release has no files for {model.name}: build them with build.py")
