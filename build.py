"""Build the NPU kernels, their instruction streams and engine.dll into build/.

Usage: python build.py [MODEL] [npu] [engine] [archive]
MODEL: the name of a file in configs/, for example qwen3 for Qwen3-1.7B, into build/qwen3/. Otherwise for LFM3-1.7B, into build/
archive: the zip file with the built files for a release"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
from importlib.util import find_spec
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

from download import LOCAL, RELEASE, fetch
from models import MODELS, choose

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "npu"))
from shape import read

MODEL = choose(sys.argv[1:], "npu", "engine", "archive")
SHAPE = read(MODEL)
OUT = MODELS[MODEL].build
WORK, XRT = OUT / "npu", LOCAL / "xrt_sdk/xrt"
XRT_SDK = ("https://github.com/Xilinx/XRT/releases/download/2.21.75/xrt_windows_sdk.zip",
           "ccc244c2c423588972ade76142cdc01049477aaa39a35be97e782b97eb7c5295")
# source, object file, definitions
KERNELS = [("decode", "decode"), ("prefill", "prefill"), *(("prompt", f"prompt{k}", f"-DSECOND={k}", f"-DRUN=run{k}") for k in range(2))]
def run(*command, **options):
    done = subprocess.run([str(c) for c in command], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", **options)
    if done.returncode:
        raise SystemExit(f"{done.stdout}\nfailed: {' '.join(map(str, command))}")
    return done.stdout


def xrt():
    """Headers, import library and xclbinutil from the XRT SDK of AMD."""
    if not (XRT / "xclbinutil.exe").is_file():
        archive = fetch("xrt_windows_sdk.zip", *XRT_SDK)
        with zipfile.ZipFile(archive) as z:
            z.extractall(LOCAL, [n for n in z.namelist() if n.startswith(("xrt_sdk/xrt/include/xrt/", "xrt_sdk/xrt/license/")) or
                                 n in ("xrt_sdk/xrt/lib/xrt_coreutil.lib", "xrt_sdk/xrt/xclbinutil.exe")])
        archive.unlink()


def npu():
    if not find_spec("mlir_aie") or not find_spec("aie"):
        raise SystemExit("mlir-aie is missing: pip install -r requirements-build.txt")
    if not str(WORK).isascii() or " " in str(WORK):
        raise SystemExit(f"The linker of the NPU kernels needs a folder without spaces and with ASCII characters only: {ROOT}")
    mlir_aie = Path(find_spec("mlir_aie").submodule_search_locations[0])
    peano = mlir_aie.parent / "llvm-aie"
    run(sys.executable, ROOT / "npu/product.py", WORK / "product.s")
    run(sys.executable, ROOT / "npu/prefill_product.py", WORK / "prefill.s")

    def kernel(name, out, *defines):
        # The macro skips the part of the AIE API that needs the headers of Vitis. Tail merging: see small_code in shape.py.
        run(peano / "bin/clang++.exe", "-O2", *(["-mllvm", "-aie-enable-tail-merge=true"] if SHAPE.small_code else []), "-std=c++20", "--target=aie2p-none-unknown-elf",
            "-DNDEBUG", "-D__AIE_API_AIE_ADF_HPP__", "-w", f"-I{mlir_aie / 'include'}", f"-I{WORK}", "-c", *defines, ROOT / f"npu/{name}.cc", "-o", WORK / f"{out}.o")

    def stream(graph, name, xclbin, *shape):
        (WORK / f"{name}.mlir").write_text(run(sys.executable, ROOT / f"npu/{graph}.py", *shape), encoding="utf-8")
        # The FIFO loops run a count read at run time, so they cannot be unrolled.
        run(mlir_aie / "bin/aiecc.exe", "-j", "2", "--dynamic-objFifos", f"--peano={peano}", f"--xclbinutil-path={XRT / 'xclbinutil.exe'}",
            *(["--get-xclbin", f"--xclbin-name={OUT / xclbin}.xclbin"] if xclbin else []),
            "--get-npu-insts", f"--npu-insts-name={OUT / name}.bin", f"{name}.mlir", cwd=WORK)

    with ThreadPoolExecutor(2) as pool:
        list(pool.map(lambda k: kernel(*k), KERNELS))
        list(pool.map(lambda s: stream(*s), SHAPE.streams(MODEL)))


def msvc():
    """The environment of the x64 compiler of Visual Studio."""
    finder = Path(os.environ["ProgramFiles(x86)"]) / "Microsoft Visual Studio/Installer/vswhere.exe"
    found = finder.is_file() and run(finder, "-latest", "-products", "*", "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                                     "-property", "installationPath", "-utf8").strip()
    if not found:
        raise SystemExit("Visual Studio Build Tools with the C++ x64 tools are missing")
    script = Path(found) / "VC/Auxiliary/Build/vcvars64.bat"
    text = subprocess.run(f'cmd.exe /d /u /s /c ""{script}" >nul && set"', stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                          check=True).stdout.decode("utf-16le")
    return dict(line.split("=", 1) for line in text.splitlines() if "=" in line[1:])


def engine():
    env = msvc()
    cl = shutil.which("cl.exe", path=next(v for k, v in env.items() if k.upper() == "PATH"))
    run(cl, "/nologo", "/LD", "/EHsc", "/std:c++20", "/O2", "/MD", "/openmp", "/arch:AVX512", "/fp:contract", "/utf-8", "/DNDEBUG",
        "/D__WINDOWS__", "/DWIN32_LEAN_AND_MEAN", "/Zc:__cplusplus", f"/I{WORK}", f"/I{XRT / 'include'}", ROOT / "engine/engine.cpp",
        XRT / "lib/xrt_coreutil.lib", f"/Fo{OUT}\\", f"/Fe{OUT / 'engine.dll'}", env=env)


def built():
    return sorted(p for p in OUT.iterdir() if p.suffix in (".xclbin", ".bin", ".dll"))


def archive():
    out = OUT / f"HIJU-{MODELS[MODEL].name}-win-x64.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for path in [*built(), ROOT / "LICENSE", ROOT / "NOTICE"]:
            z.write(path, path.name)
        z.write(XRT / "license/LICENSE", "LICENSE-XRT")
    print(out.name, hashlib.sha256(out.read_bytes()).hexdigest())


if __name__ == "__main__":
    parts = [a for a in sys.argv[1:] if a != MODEL] or ["npu", "engine"]
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "config.h").write_text(SHAPE.header(MODEL), encoding="utf-8")  # for the kernels and the engine
    xrt()
    for part in parts:
        {"npu": npu, "engine": engine, "archive": archive}[part]()
    (OUT / RELEASE).unlink(missing_ok=True)  # download.py keeps files that were built here
    print("built:", *(p.name for p in built()))
