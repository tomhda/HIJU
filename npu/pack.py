"""python pack.py PEANO FILE.s...: write the bundles of generated inner loops in their short forms where they are outside of the hardware loops. The program of a
core gets up to 2.6 KB shorter. A loop has to begin at a multiple of 16 bytes: some bundles in front of it get empty slots. PEANO: the folder of the compiler"""
import itertools
from pathlib import Path
import re
import subprocess
import sys

IDLE = "nopa", "nopb", "nops", "nopx", "nopm", "nopxm", "nopv"


def variants(row):
    """A bundle with fewer empty slots"""
    used = [o for o in row.split(" ; ") if o not in IDLE]
    if not used:
        return ["nop", "nopa", "nopxm", "nopa ; nopxm", "nopa ; nopb ; nopxm", row]
    parts, out = row.split(" ; "), []
    idle = [i for i, o in enumerate(parts) if o in IDLE]
    for n in range(len(idle) + 1):
        for keep in itertools.combinations(idle, n):
            out.append(" ; ".join(o for i, o in enumerate(parts) if i not in idle or i in keep))
    return out


def sizes(texts, peano, work):
    """The bytes of the bundles that the assembler accepts"""
    texts, source, asm = list(texts), work.with_suffix(".v.s"), work.with_suffix(".v.o")
    while True:
        labels = sorted({l for t in texts for l in re.findall(r"#(\.L\w+)", t)})
        source.write_text("\n".join(["f:", *texts, *(f"{l}:" for l in labels)]) + "\n")
        r = subprocess.run([peano / "bin/clang.exe", "--target=aie2p-none-unknown-elf", "-c", source, "-o", asm], capture_output=True, text=True)
        if r.returncode == 0:
            break
        bad = {int(n) - 2 for n in re.findall(r"\.v\.s:(\d+):\d+: error", r.stderr)}
        if not bad:
            raise SystemExit(r.stderr[:600])
        texts = [t for i, t in enumerate(texts) if i not in bad]
    dump = subprocess.run([peano / "bin/llvm-objdump.exe", "-d", "--no-show-raw-insn", asm], capture_output=True, text=True).stdout
    at = [int(m, 16) for m in re.findall(r"^\s*([0-9a-f]+):", dump, re.M)] + [None]
    out = {}
    for i, t in enumerate(texts):
        if at[i + 1] is not None:
            out[t] = at[i + 1] - at[i]
    source.unlink(), asm.unlink()
    return out


def pack(lines, peano, work):
    kinds, inside, active = [], False, False                       # of the lines: whether it is a bundle outside of a loop
    for i, l in enumerate(lines):
        if l.startswith(".section"):
            active = False
        if l == ".p2align 4" and not lines[i - 1].startswith(".globl"):
            active = True
        if l.startswith("ret"):
            active = False
        if l.startswith(".L") and not l.endswith("_end:"):
            inside = True
        kinds.append(active and not inside and " ; " in l)
        if inside and lines[i - 1].endswith("_end:"):
            inside = False
    rows = {l for l, k in zip(lines, kinds) if k}
    forms = {l: variants(l) for l in rows}
    size = sizes(sorted({v for f in forms.values() for v in f}), peano, work)
    size.update({l: 16 for l in rows if l not in size})
    out, i = list(lines), 0
    while i < len(lines):
        if not kinds[i]:
            i += 1
            continue
        end = i
        while end < len(lines) and kinds[end]:
            end += 1
        best = {0: (0, [])}                                        # bytes modulo 16 -> the shortest forms
        for l in lines[i:end]:
            new = {}
            options = {}
            for v in forms[l]:
                if v in size:
                    options.setdefault(size[v], v)
            for m, (total, chosen) in best.items():
                for s, v in options.items():
                    k = (m + s) % 16
                    if k not in new or total + s < new[k][0]:
                        new[k] = total + s, (chosen, v)
            best = new
        aligned = end < len(lines) and lines[end].startswith(".L")
        total, chosen = best[0] if aligned else min(best.values(), key=lambda b: b[0])
        texts = []
        while chosen:
            chosen, v = chosen
            texts.append(v)
        out[i:end] = reversed(texts)
        i = end
    return out


if __name__ == "__main__":
    for path in map(Path, sys.argv[2:]):
        path.write_text("\n".join(pack(path.read_text().split("\n"), Path(sys.argv[1]), path)), newline="\n")
