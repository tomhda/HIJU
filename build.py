"""Build the NPU kernels, their instruction streams and engine.dll into build/.

Usage: python build.py [MODEL] [npu] [engine] [archive]
       python build.py h2o|pplx [vision] [WIDTHxHEIGHT...]
MODEL: the name of a file in configs/, for example qwen3 for Qwen3-1.7B, into build/qwen3/. Otherwise for LFM3-1.7B, into build/
archive: the zip file with the built files for a release
WIDTHxHEIGHT: only the instruction streams for pictures of this size, next to those for the sizes in the file in configs/"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
from importlib.util import find_spec
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import zipfile

from download import LOCAL, RELEASE, fetch
from models import MODELS, choose

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "npu"))
sys.path.insert(1, str(ROOT / "npu/vision"))
import passes
from shape import read

SIZES = [a for a in sys.argv[1:] if re.fullmatch(r"\d+x\d+", a)]     # of pictures
MODEL = choose([a for a in sys.argv[1:] if a not in SIZES], "npu", "vision", "engine", "archive", models=MODELS)
SHAPE = read(MODEL)
OUT = MODELS[MODEL].build
WORK, XRT = OUT / "npu", LOCAL / "xrt_sdk/xrt"
XRT_SDK = ("https://github.com/Xilinx/XRT/releases/download/2.21.75/xrt_windows_sdk.zip",
           "ccc244c2c423588972ade76142cdc01049477aaa39a35be97e782b97eb7c5295")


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


def tools():
    """The folders of mlir-aie and of the compiler Peano"""
    if not find_spec("mlir_aie") or not find_spec("aie"):
        raise SystemExit("mlir-aie is missing: pip install -r requirements-build.txt")
    if not str(WORK).isascii() or " " in str(WORK):
        raise SystemExit(f"The linker of the NPU kernels needs a folder without spaces and with ASCII characters only: {ROOT}")
    mlir_aie = Path(find_spec("mlir_aie").submodule_search_locations[0])
    return mlir_aie, mlir_aie.parent / "llvm-aie"


def compile(source, out, *options):
    """A kernel or its generated loops. The macro skips the part of the AIE API that needs the headers of Vitis."""
    mlir_aie, peano = tools()
    run(peano / "bin/clang++.exe", *options, "-std=c++20", "--target=aie2p-none-unknown-elf", "-DNDEBUG", "-D__AIE_API_AIE_ADF_HPP__", "-w",
        f"-I{mlir_aie / 'include'}", f"-I{WORK}", "-c", source, "-o", WORK / f"{out}.o")


def stream(name, xclbin, instructions, *graph):
    """graph: the command that prints it. instructions: the name of the files for its instruction streams"""
    mlir_aie, peano = tools()
    (WORK / f"{name}.mlir").write_text(run(sys.executable, *graph), encoding="utf-8")
    # The FIFO loops run a count read at run time, so they cannot be unrolled.
    run(mlir_aie / "bin/aiecc.exe", "-j", "2", "--dynamic-objFifos", f"--peano={peano}", f"--xclbinutil-path={XRT / 'xclbinutil.exe'}",
        *(["--get-xclbin", f"--xclbin-name={OUT / xclbin}.xclbin"] if xclbin else []), "--get-npu-insts", f"--npu-insts-name={OUT / instructions}.bin", f"{name}.mlir", cwd=WORK)


def npu():
    _, peano = tools()
    run(sys.executable, ROOT / "npu/product.py", WORK / "product.s")
    run(sys.executable, ROOT / "npu/prefill_product.py", WORK / "prefill.s")
    if SHAPE.packed:
        run(sys.executable, ROOT / "npu/pack.py", peano, WORK / "prefill.s")
    options = "-O2", *(["-mllvm", "-aie-enable-tail-merge=true"] if SHAPE.small_code else [])  # tail merging: see small_code in shape.py
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(lambda k: compile(ROOT / f"npu/{k[0]}.cc", k[1], *options, *k[2:]), SHAPE.kernels))
        list(pool.map(lambda s: stream(s[1], s[2], s[1], ROOT / f"npu/{s[0]}.py", *s[3:]), SHAPE.streams(MODEL)))


def vision():
    """The vision tower: kernels in three versions for the top, the middle and the end of a column, and instruction streams for the sizes of pictures"""
    _, peano = tools()
    folder, loops = ROOT / "npu/vision", ["attention", *(f"{kind}{role}" for kind in ("chain", "post") for role in range(3))]
    try:
        units = sorted({passes.size(s).units for s in SIZES or MODELS[MODEL].vision["sizes"]})
    except ValueError as e:
        raise SystemExit(str(e))

    def generate(name):
        kind, role = (name[:-1], name[-1]) if name[-1].isdigit() else (name, None)
        run(sys.executable, folder / f"{kind}.py", *([role] if role else []), WORK / f"{name}.s")
        run(sys.executable, ROOT / "npu/pack.py", peano, WORK / f"{name}.s")
        compile(WORK / f"{name}.s", name)

    def kernel(role):
        compile(folder / "vision.cc", f"vision{role}", "-Oz" if role == 2 else "-O2", f"-DROLE={role}")
        parts = [f"vision{role}", f"chain{role}", f"post{role}", "attention"]
        if role == 2:                                              # the program of the end core is made for size, but for some loops
            compile(folder / "vision.cc", "hot", "-O2", "-DROLE=2", "-DHOT")
            parts.append("hot")
        run(peano / "bin/ld.lld.exe", "-r", "-o", WORK / f"v{role}.o", *(WORK / f"{p}.o" for p in parts))

    jobs = [(run, units[i:i + 4]) for run in passes.RUNS for i in range(0, len(units), 4)]
    with ThreadPoolExecutor(4) as pool:
        if not SIZES or not all((WORK / f"v{role}.o").is_file() for role in range(3)):  # the prebuilt files come without them
            list(pool.map(generate, loops))
            list(pool.map(kernel, range(3)))
        list(pool.map(lambda j: stream(f"vision_{j[0]}_{j[1][0]}", "vision" if j == jobs[0] and not SIZES else None, "{0}",
                                       folder / "graph.py", j[0], *j[1]), jobs))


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
    sources = [SHAPE.engine] + ["vision"] * bool(MODELS[MODEL].vision)
    env = msvc()
    cl = shutil.which("cl.exe", path=next(v for k, v in env.items() if k.upper() == "PATH"))
    run(cl, "/nologo", "/LD", "/EHsc", "/std:c++20", "/O2", "/MD", "/openmp", "/arch:AVX512", "/fp:contract", "/utf-8", "/DNDEBUG",
        "/D__WINDOWS__", "/DWIN32_LEAN_AND_MEAN", "/Zc:__cplusplus", f"/I{WORK}", f"/I{XRT / 'include'}", *(ROOT / f"engine/{name}.cpp" for name in sources),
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
    model = MODELS[MODEL]
    parts = [a for a in sys.argv[1:] if a not in (MODEL, *SIZES)] or ["vision"] * bool(SIZES) or ["npu", *(["vision"] if model.vision else []), "engine"]
    if (SIZES or "vision" in parts) and not model.vision:
        raise SystemExit(f"{model.name} has no vision tower")
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "config.h").write_text(SHAPE.header(MODEL), encoding="utf-8")  # for the kernels and the engine
    xrt()
    for part in parts:
        {"npu": npu, "vision": vision, "engine": engine, "archive": archive}[part]()
    if not SIZES:
        (OUT / RELEASE).unlink(missing_ok=True)                    # download.py keeps files that were built here
    print("built:", *(p.name for p in built()))
