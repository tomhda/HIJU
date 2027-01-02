"""python convert.py MODEL [--text FILE --llama SOURCE PROGRAMS] [--pictures FOLDER]: the weights of H2O-Lightning-4B for the NPU, into local/h2o/, or those of pplx-decider-flash-v1.2, into local/pplx/.

MODEL: the folder with the files of https://huggingface.co/h2oai/h2o-lightning-4b or https://huggingface.co/perplexity-ai/pplx-decider-flash-v1.2
--text, --llama: makes model.gguf, the language model with 4-bit weights.
    FILE: text like that the model will read, 40,000 tokens or more. It may have tokens such as <|im_start|>.
    SOURCE, PROGRAMS: the folders of the source code and of the programs of llama.cpp (tested: b13024). Needs 12 GB of disk space while it runs.
--pictures: makes vision.safetensors, the vision tower with 8-bit weights.
    FOLDER: pictures like those the model will see (tested: 12 screenshots). They are scaled and cut to 1280 x 800.
    Before this step: python download.py h2o, or python build.py h2o. For the other model: pplx
More packages: pip install -r requirements-check.txt -r requirements-h2o.txt"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from models import MODELS

CHUNKS = 80                                                        # of 512 tokens, for the importance of the weights
TYPES = "ssm_alpha=q8_0", "ssm_beta=q8_0", "ssm_out=q5_k"          # the others are Q4_0
SIZE = 1280, 800
CONVERT = """
import runpy, sys
source = sys.argv[1]
sys.path[:0] = [source, source + "/gguf-py"]
import conversion.base, conversion.qwen
conversion.base.ModelBase.load_hparams_guess = staticmethod(lambda folder: None)  # as Qwen3.5: llama.cpp has a model class of its own for the files of the shim
conversion.qwen.Qwen3_5TextModel._SHARED_INPUT_MERGES = ()         # HIJU reads the matrices of a layer one by one
conversion.TEXT_MODEL_MAP["Qwen3_5Model"] = "qwen"
@conversion.base.ModelBase.register("Qwen3_5Model")
class Inner(conversion.qwen.Qwen3_5TextModel):                     # pplx-decider-flash-v1.2
    model_arch, no_mtp = conversion.qwen.Qwen3_5TextModel.model_arch, True
sys.argv = ["convert_hf_to_gguf.py", *sys.argv[2:]]
runpy.run_path(source + "/convert_hf_to_gguf.py", run_name="__main__")
"""


def run(*command):
    print(">", *(c if "\n" not in str(c) else "..." for c in command), flush=True)
    subprocess.run([str(c) for c in command], check=True)


def language(model, text, source, programs, out):
    whole, importance, new = (out / f"draft-{name}.gguf" for name in ("bf16", "importance", "q4"))
    try:
        run(sys.executable, "-c", CONVERT, source, model, "--outtype", "bf16", "--outfile", whole)
        run(programs / "llama-imatrix", "-m", whole, "-f", text, "-o", importance, "-c", 512, "-b", 2048, "-ub", 2048, "-np", 4, "-ngl", 99,
            "--parse-special", "--no-ppl", "--chunks", CHUNKS)
        run(programs / "llama-quantize", "--imatrix", importance, *(a for t in TYPES for a in ("--tensor-type", t)), whole, new, "Q4_0", 8)
        os.replace(new, out / "model.gguf")
    finally:
        for file in whole, importance, new:
            file.unlink(missing_ok=True)


def readout(model, out):
    """The output layer of pplx-decider-flash-v1.2: a row for each option of a question"""
    from safetensors.torch import load_file, save_file
    temperature = json.loads((model / "decision_config.json").read_text(encoding="utf-8"))["temperature"]
    save_file(dict(weight=load_file(model / "readout.safetensors")["weight"].float()), out / "readout.safetensors", metadata=dict(temperature=repr(temperature)))


def pictures_in(folder):
    import numpy as np
    from PIL import Image
    out = []
    for file in sorted(folder.iterdir()):
        if file.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp", ".bmp"):
            image = Image.open(file).convert("RGB")
            scale = max(SIZE[0] / image.width, SIZE[1] / image.height)
            image = image.resize((round(image.width * scale), round(image.height * scale)), Image.Resampling.BICUBIC).crop((0, 0, *SIZE))
            out.append(np.asarray(image))
    if not out:
        raise SystemExit(f"no pictures in {folder}")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", type=Path)
    p.add_argument("--text", type=Path)
    p.add_argument("--llama", type=Path, nargs=2, metavar=("SOURCE", "PROGRAMS"))
    p.add_argument("--pictures", type=Path)
    p.add_argument("--out", type=Path, help="another folder")
    args = p.parse_args()
    decides = (args.model / "readout.safetensors").is_file()
    target = MODELS["pplx" if decides else "h2o"]
    args.out = args.out or target.local
    if bool(args.text) != bool(args.llama) or not (args.text or args.pictures):
        p.error("--text with --llama, --pictures, or all of them")
    args.out.mkdir(parents=True, exist_ok=True)
    if decides:
        readout(args.model, args.out)
    if args.text:
        language(args.model.resolve(), args.text, args.llama[0].resolve(), args.llama[1].resolve(), args.out)
    if args.pictures:
        sys.path.insert(1, str(Path(__file__).resolve().parent / "engine"))
        from vision_weights import make
        make(args.model, pictures_in(args.pictures), args.out / "vision.safetensors", target.build)


if __name__ == "__main__":
    main()
