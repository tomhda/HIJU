"""python post.py ROLE OUT.s: the loops of the end core as modulo schedules (the compiler does not overlap the iterations of these), and squares() for all cores.

A loop is a list of operations for one iteration. {v}: a vector register of 1,024 bits, {v.l} and {v.h} its halves. {:d}: an accumulator of 2,048 bits, {:d.l} and
{:d.h} its halves. The search finds the least interval with times for all operations and registers for all values. A register holds the old value until the latency of
the next operation that writes it is over.
The vector registers have a port for the loads of vldb and another one for the loads of vlda and the results of the other operations: two of these in one cycle, and one
is lost."""
import random
import re
import struct
import sys

from attention import A, B, MV, QUARTER, ST, V, X, bundle, function

SLOT = {"vldb": B, "lda": A, "vlda": A, "vst": ST, "st": ST, "vmac": V, "vmul": V, "vmsc": V, "vadd": V, "invsqrt": X}
LATENCY = {"vldb": 7, "vlda": 7, "lda": 7, "vmac": 6, "vmul": 6, "vmsc": 6, "vadd": 6, "vconv": 2, "vband": 1}


def parse(text):
    name = text.split()[0].split(".")[0]
    names = re.findall(r"\{(:?\w+)(?:\.[lhw])?\}", text)
    store = name in ("vst", "st")
    writes, reads = ([], names) if store else (names[:1], names[1:])
    slot, latency = SLOT.get(name, MV), LATENCY.get(name, 2)
    if text.startswith("vconv.bf16.fp32"):
        slot = ST
    pointer = re.search(r"\[(\w+)", text)
    # An accumulator is read 3 cycles after the begin of the product, the numbers of a comparison 1 cycle before
    late = {r: 3 if name in ("vmac", "vmsc", "vadd") and r.startswith(":") else -1 if name in ("vmax_lt", "vmin_ge") else 0 for r in reads}
    return slot, latency, writes, reads, late, pointer and pointer.group(1)


def color(spans, free, total):
    """Registers for the values. spans: of time, modulo the interval"""
    used, out = {r: set() for r in free}, {}
    for v, (a, b) in sorted(spans.items(), key=lambda s: s[1][0] - s[1][1]):
        if b - a > total:
            return None
        times = {t % total for t in range(a, b)}
        r = next((r for r in free if not used[r] & times), None)
        if r is None:
            return None
        used[r] |= times
        out[v] = r
    return out


def schedule(ops, vectors, sums, start=1, tries=3000, seed=1):
    """From the last operation to the first, each as late as its readers permit: values live for a short time"""
    info, rng = [parse(o) for o in ops], random.Random(seed)
    for II in range(max([start] + [sum(i[0] == s for i in info) for s in range(6)]), 64):
        best = None
        for _ in range(tries):
            slack = rng.choice((0, 0, 1, 2, 4))
            at, taken, need, follow, final = [], set(), {}, {}, {}
            for slot, latency, writes, reads, late, pointer in reversed(info):
                t = min([need[w] - latency for w in writes] + [follow[pointer] - 1 if pointer in follow else 0]) - rng.randint(0, slack)
                port = bool(writes) and writes[0][0] != ":" and slot != B
                places = [k for k in range(t, t - II, -1) if (k % II, slot) not in taken and not (port and ((k + latency) % II, "port") in taken)]
                if not places:
                    break
                t = places[0]
                if pointer:
                    if t <= final.setdefault(pointer, t) - II:
                        break
                    follow[pointer] = t
                taken.add((t % II, slot))
                if port:
                    taken.add(((t + latency) % II, "port"))
                at.append(t)
                for r in reads:
                    need[r] = min(need.get(r, 0), t + late[r])
            if len(at) < len(ops):
                continue
            at = [t - min(at) for t in reversed(at)]
            spans = {}
            for t, (slot, latency, writes, reads, late, pointer) in zip(at, info):
                for v, a, b in [(w, t + latency, t + latency + 1) for w in writes] + [(r, t + late[r], t + late[r] + 1) for r in reads]:
                    s = spans.get(v, (a, b))
                    spans[v] = min(s[0], a), max(s[1], b)
            y, d = color({v: s for v, s in spans.items() if v[0] != ":"}, vectors, II), color({v: s for v, s in spans.items() if v[0] == ":"}, sums, II)
            if y is None or d is None:
                continue
            if best is None or max(at) < max(best[0]):
                best = at, y, d
        if best:
            return II, *best
    raise ValueError("no schedule")


def loop(name, count, ops, setup=(), vectors=(), sums=(), scalars=(), start=1):
    II, at, y, d = schedule(ops, vectors or list(scalars), sums, start)

    def register(m):
        v, half = m.group(1), m.group(2)
        if v[0] == ":":
            return f"dm{d[v]}" if not half else f"cm{half[1]}{d[v]}"
        if scalars:
            return y[v]
        if half == ".w":
            return f"wl{2 * y[v]}"
        return f"y{y[v]}" if not half else f"x{2 * y[v] + (half == '.h')}"
    rows = [(n * II + t, parse(o)[0], re.sub(r"\{(:?\w+)(\.[lhw])?\}", register, o)) for n in range(count) for t, o in zip(at, ops)]
    begin = -(-max(at) // II) * II
    if begin // II > count - 2:
        begin = (count - 2) * II
    return function(name, list(setup), rows, II, begin)


MODE = "movxm r3, #0x33c"                                          # of the products: bfloat16


def pair(v, pointer, slots="ab"):
    """Load a register in two halves"""
    return [f"vld{slot} {{{v}.{part}}}, [{pointer}], #0x40" for slot, part in zip(slots, "lh")]


def half(v, a):
    return [f"vconv.bf16.fp32 {{{v}.{part}}}, {{{a}.{part}}}" for part in "lh"]


def store(a, pointer):
    return [f"vst.conv.bf16.fp32 {{{a}.{part}}}, [{pointer}], #0x40" for part in "lh"]


def push(a):
    """Store as bfp16"""
    return [f"vst.push.576.conv.bfp16ebs8.fp32 {{{a}}}, [p2, sf, r26]", "vst.flush.512.conv [p2, sf, r26]"]


def word(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def vector(y, value):
    """All numbers of a vector register, in bfloat16"""
    bits = word(value)
    return [f"movxm r2, #{(bits + 0x8000) >> 16 if bits & 0xFFFF else bits >> 16}", "nop", f"vbcst.16 x{2 * y}, r2", "nop", f"vmov x{2 * y + 1}, x{2 * y}"]


def sums_of(d, value):
    """All numbers of an accumulator, in float"""
    bits = word(value)
    return [f"movxm r2, #{bits - (1 << 32) if bits >> 31 else bits}", "nop", "vbcst.32 x11, r2", "nop", f"vmov bmll{d}, x11", f"vmov bmlh{d}, x11", "nop", f"vmov cmh{d}, cml{d}"]


def norms():
    """void norms(const float *sums, float *space, bfloat16 *to, const float *sums of the second 8 tokens): 1 / sqrt(sum) of 16 tokens, 8 times each"""
    rows = []
    for i in range(16):
        r, c = i % 8, i + i // 8 * 8                               # a load and invsqrt must not end in the same cycle: one of the two numbers is lost
        rows += [(c, A, f"lda r{r}, [p{0 if i < 8 else 3}], m0"), (c + 11, X, f"invsqrt r{r}, r{r}"), (c + 15, ST, f"st r{r}, [p1], #0x4")]
        rows += [(i + 50, A, f"lda.s16 r{r}, [p5], #0x2"), (i + 57, MV, f"vbcst.16 x{i % 4}, r{r}"), (i + 59, ST, f"vst.128 wl{i % 4}, [p2], #0x10")]
    rows += [(40, A, "vlda bmll0, [p4, #0x0]"), (47, ST, "vst.conv.bf16.fp32 bmll0, [p4, #0x0]")]
    return straight("norms", ["mov p4, p1", "mova r4, #0x24", "mov p5, p1", "mov m0, r4"], rows)


def linear_half():
    """void linear_half(const bfloat16 *sums, const bfloat16 *norms, bfloat16 *to, const bfloat16 *bias): sums * norms + bias"""
    ops = ["vldb.128 {b.w}, [p3], #0x10", "vextbcst.128 {c.l}, {b.l}, #0x0", "vmov {c.h}, {c.l}", "vmul.f {:b}, {c}, y2, r3", *pair("u", "p0"), *pair("v", "p0"),
           "vmac.f {:u}, {:b}, {u}, y0, r3", "vmac.f {:v}, {:b}, {v}, y1, r3", *store(":u", "p2"), *store(":v", "p2")]
    setup = [*(f"vldb x{i}, [p1], #0x40" for i in range(4)), *vector(2, 1.0), MODE, "nop", "nop", "nop"]
    return loop("linear_half", 16, ops, setup, vectors=(3, 4, 5), sums=(0, 1, 2, 3, 4))


def gelu():
    """max(u, 0) + r, where r is a polynomial of v = min(|u|, 3.5) / 2 - 1, in four loops over 32 tiles"""
    # void gelu_begin(const bfloat16 *u, bfloat16 *v)
    ops = [*pair("u", "p0", "bb"), "vband {a.l}, {u.l}, x0", "vband {a.h}, {u.h}, x0", "vmin_ge.bf16 {m.l}, r16, {a.l}, x10", "vmin_ge.bf16 {m.h}, r16, {a.h}, x10",
           "vmac.f {:v}, dm0, {m}, y1, r3", *store(":v", "p1")]
    setup = ["movxm r2, #0x7fff7fff", "nop", "vbcst.32 x0, r2", *sums_of(0, -1.0), *vector(1, 0.5), "movxm r2, #0x4060", "nop", "vbcst.16 x10, r2", MODE]
    out = loop("gelu_begin", 32, ops, setup, vectors=(2, 3, 4), sums=(1, 2, 3, 4))
    # void gelu_first(const bfloat16 *v, bfloat16 *r): r = (c0 v + c1) v + c2
    ops = [*pair("v", "p0"), "vmac.f {:a}, dm0, {v}, y0, r3", *half("a", ":a"), *pair("w", "p2"), "vmac.f {:b}, dm1, {a}, {w}, r3", *store(":b", "p1")]
    setup = ["mov p2, p0", *sums_of(0, -0.2197923), *sums_of(1, 0.2122057), *vector(0, -0.1118858), MODE]
    out += loop("gelu_first", 32, ops, setup, vectors=(1, 2, 3, 4, 5), sums=(2, 3, 4))
    # void gelu_next(const bfloat16 *v, bfloat16 *r): r = (r v + c3) v + c4
    ops = [*pair("r", "p3"), *pair("v", "p0", "bb"), "vmac.f {:a}, dm0, {r}, {v}, r3", *half("a", ":a"), *pair("w", "p2", "bb"), "vmac.f {:b}, dm1, {a}, {w}, r3", *store(":b", "p1")]
    setup = ["mov p2, p0", "mov p3, p1", *sums_of(0, 0.1042386), *sums_of(1, -0.1556388), MODE]
    out += loop("gelu_next", 32, ops, setup, vectors=(0, 1, 2, 3, 4), sums=(2, 3, 4))
    # void gelu_last(const bfloat16 *v, const bfloat16 *r, void *to, const bfloat16 *u): max(u, 0) + r' (v - 0.75), r' = r v + c5
    ops = [*pair("r", "p1", "bb"), *pair("v", "p0", "bb"), "vmac.f {:a}, dm0, {r}, {v}, r3", *half("a", ":a"), *pair("u", "p3"),
           "vmax_lt.bf16 {m.l}, r16, {u.l}, x10", "vmax_lt.bf16 {m.h}, r16, {u.h}, x10", "vconv.fp32.bf16 {:m.l}, {m.l}", "vconv.fp32.bf16 {:m.h}, {m.h}",
           *pair("w", "p4"), "vmac.f {:b}, {:m}, {a}, {w}, r3", "vmsc.f {:c}, {:b}, {a}, y0, r3", *push(":c")]
    setup = ["mov p4, p0", *sums_of(0, 0.059795), *vector(0, 0.75), "mova r2, #0x0", "nop", "vbcst.16 x10, r2", "mova r26, #0x0", MODE]
    return out + loop("gelu_last", 32, ops, setup, vectors=(1, 2, 3, 4), sums=(1, 2, 3, 4))


def rotate():
    """void *rotate_minus, *rotate_plus(const bfloat16 *a, const bfloat16 *b, void *to, const bfloat16 *table): a cos -+ b sin of 8 tiles. Return the end of the output.
    The table: [8][cos, sin][8][8]"""
    out = []
    for name, op in (("rotate_minus", "vmsc"), ("rotate_plus", "vmac")):
        ops = [*pair("a", "p0"), "vlda {c.l}, [p3], #0x40", "vlda {c.h}, [p3], m0", "vmul.f {:a}, {a}, {c}, r3", *pair("b", "p1"),
               "vldb {s.l}, [p4], #0x40", "vldb {s.h}, [p4], m0", op + ".f {:b}, {:a}, {b}, {s}, r3", *push(":b")]
        setup = ["mov p4, p3", "mova r16, #0xc0", "paddb [p4], #0x80", "mov m0, r16", "mova r26, #0x0", MODE]
        out += loop(name, 8, ops, setup, vectors=(0, 1, 2, 3, 4, 5), sums=(0, 1, 2, 3, 4))
    return out


def pack():
    """void pack(const bfloat16 *from, -, void *to, int low, int high): 32 tiles as bfp16, each through two shuffles: [8 tokens][8 rows] -> [8 rows][8 tokens], or as it is"""
    ops = [*pair("u", "p0", "bb"), "vshuffle {t.l}, {u.l}, {u.h}, r4", "vshuffle {t.h}, {u.l}, {u.h}, r5", "vmul.f {:t}, {t}, y0, r3", *push(":t")]
    return loop("pack", 32, ops, ["mov r4, r0", "mov r5, r1", *vector(0, 1.0), "mova r26, #0x0", MODE], vectors=(1, 2, 3, 4, 5), sums=(0, 1, 2, 3, 4))


def straight(name, setup, rows):
    """Operations without a loop"""
    table = {}
    for cycle, slot, text in rows:
        assert slot not in table.setdefault(cycle, {}), (name, cycle, table[cycle], text)
        table[cycle][slot] = text
    return [f'.section .text.{name},"ax",@progbits', f".globl {name}", ".p2align 4", f".type {name},@function", f"{name}:", *setup, ".p2align 4",
            *(bundle(table.get(c, {})) for c in range(max(table) + 1)), "ret lr", *["nop"] * 5, f".size {name}, .-{name}"]


def squares(role):
    """void squares(const void *x, const void *second half, float *to): the sums of the squares of 16 tokens over the columns of this core and of the cores above.
    To the next core or to memory"""
    ops = []
    for n in range(16):
        c = 4 * n
        for k, (slot, load, pointer) in enumerate(((A, "vlda", "[p0, lf0, r24]"), (B, "vldb", "[p1, lf1, r25]"))):
            t = c + 2 * k
            ops.append((t - 9, slot, f"{load}.fill.512 {pointer}"))
            ops += [(t + i - 8, slot, f"{load}.pop.576 ex{2 * k + i}, {pointer}") for i in range(2)]
            ops += [(t + i, V, f"vmac.f dm{2 * k + i}, dm{2 * k + i}, ex{2 * k + i}, ex{2 * k + i}, r3") for i in range(2)]
    ops += [(68, V, "vadd.f dm0, dm0, dm2, r4"), (69, V, "vadd.f dm1, dm1, dm3, r4")]
    parts = [(i + 4 * k, q, k) for k in range(2) for i, q in enumerate(QUARTER)]
    if role:
        ops += [(67 + i, A, f"vmov bm{q}4, scd") for i, q, _ in parts] + [(74, V, "vadd.f dm0, dm0, dm4, r4"), (78, V, "vadd.f dm1, dm1, dm4, r4")]
    ops += [((80 if role else 74) + i, ST, f"vmov mcd, bm{q}{k}" if role < 2 else f"vst bm{q}{k}, [p2], #0x40") for i, q, k in parts]
    setup = ["mova r24, #0x0", "mova r25, #0x0", "movxm r3, #0x30c", "mova r4, #0x3c", "vclr dm2", "vclr dm3"]
    setup += ["vclr dm0", "vclr dm1"] if role else sums_of(0, 1024e-6) + sums_of(1, 1024e-6)
    return function("squares", setup, ops, 4, 3)


if __name__ == "__main__":
    role = int(sys.argv[1])
    lines = squares(role) + (norms() + linear_half() + gelu() + rotate() + pack() if role == 2 else [])
    with open(sys.argv[2], "w", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
