"""python attention.py OUT: the inner loops of attention for 128 queries (8 units of 16) and 32 keys of a head.

void weigh(const void *q, const void *k, void *to)
    to = 2^(q k'), [8 units][4 of 8 keys][2 of 8 queries]. 16 blocks of 16 queries x 16 keys, 42 cycles each
void gather(const void *w, const void *v, float *sums, const void *ones)
    sums += w v', [2 of 8 queries][8 units][9]: 8 x 8 numbers of the result, then the sums of w. 90 cycles for a unit.
    A load and a store in one cycle are for the two groups of queries, which are in different banks of the memory. So are the keys and the result of weigh: in different cycles
An operation is (cycle, slot, text). Latencies: 8 cycles for a FIFO pop, 6 from vmac to a store or vexp2, 4 from vmac to vmac and from a load to vmac, 2 for vexp2 and vconv."""
import sys

A, B, ST, X, MV, V = range(6)
IDLE = "nopa", "nopb", "nops", "nopx", "nopm", "nopv"
QUARTER = "ll", "lh", "hl", "hh"


def weigh(II=42):
    ops, table = [], (2, 3, 6, 7, 8, 9, 10, 11)
    for b in range(16):
        c = b * II
        for s in range(8):
            t = c + 4 * s
            if s % 4 == 0:
                ops += [(t - 9, A, "vlda.fill.512 [p0, lf0, r24]"), (t - 9, B, "vldb.fill.512 [p1, lf1, r25]")]
            for i in range(2):
                ops += [(t - 8 + i, A, f"vlda.pop.576 ex{4 + i}, [p0, lf0, r24]"), (t - 8 + 2 * i, B, f"vldb.pop.576 ex{i}, [p1, lf1, r25]")]
            for i in range(4):
                ops.append((t + i, V, f"vmac.f dm{i}, dm{i}, ex{4 + i % 2}, ex{i // 2}, r3" if s else f"vmul.f dm{i}, ex{4 + i % 2}, ex{i // 2}, r3"))
        ops += [(c + 22, X, "add r18, r18, r19"), (c + 23, X, "sub r19, r23, r19"), (c + 24, X, "sub r20, r22, r20")]
        ops += [(c + 28, MV, "mov p0, r18"), (c + 29, MV, "mov p1, r20")]
        for i in range(4):
            lo, hi = table[2 * i:2 * i + 2]
            ops += [(c + 34 + 4 * i + q, MV, f"vexp2 w{'lh'[q % 2]}{(lo, hi)[q // 2]}, bm{QUARTER[q]}{i}") for q in range(4)]
            ops += [(c + 62 + 2 * i, MV, f"vconv.fp32.bf16 cml4, x{lo}"), (c + 63 + 2 * i, MV, f"vconv.fp32.bf16 cmh4, x{hi}"),
                    (c + 65 + 2 * i, ST, "vst.push.576.conv.bfp16ebs8.fp32 dm4, [p2, sf, r26]"), (c + 66 + 2 * i, ST, "vst.flush.512.conv [p2, sf, r26]")]
    setup = ["mova r24, #0x0", "mova r25, #0x0", "mova r26, #0x0", "movxm r3, #0x30c", "movxm r23, #0x480", "mova r19, #0x0", "mov r18, p0", "mov r20, p1",
             "add r22, r20, r20", "add r22, r22, r23"]
    return setup, ops, II, II * 2 - 9


def gather():
    II, units, regs = 90, 8, (0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0, 1, 2, 3, 0, 1, 2, 3)
    use = {(j, k): 10 * j + 4 * k for j in range(8) for k in range(4)}
    order, arrive, limit = [(j, k) for j in range(8) for k in range(4)], {}, 10 ** 9
    for n in reversed(range(32)):                                  # values: as late as possible
        arrive[n] = limit = min(use[order[n]], limit - (2 if (n + 1) % 8 == 0 else 1))
    port, ex, free = {}, {}, [-99] * 3
    for n in range(32):
        r = min((f, r) for r, f in enumerate(free) if f < arrive[n])[1]
        ex[order[n]], free[r] = 9 + r, use[order[n]] + 5
        port[(arrive[n] - 8) % II] = n
        if n % 8 == 0:
            port[(arrive[n] - 9) % II] = -1
    pops, at = [], -99                                             # weights of the next unit: [4 of 8 keys][2]
    for n in range(8):
        k, q = divmod(n, 2)
        at = next(a for a in range(max(at + 1, 81 - 90 + 5 * q + 4 * k), 5 * q + 4 * k + 1) if (a - 8) % II not in port)
        port[(at - 8) % II] = 100 + n
        pops.append(at)
    fill = next(a for a in range(pops[0] - 9, pops[0] - 40, -1) if a % II not in port)
    ops = []
    for u in range(units):
        c = u * II
        ops.append((c + fill, B, "vldb.fill.512 [p0, lf0, r24]"))
        ops += [(c + pops[n] - 8, B, f"vldb.pop.576 ex{n}, [p0, lf0, r24]") for n in range(8)]
        for n in range(32):
            if n % 8 == 0:
                ops.append((c + arrive[n] - 9, B, "vldb.fill.512 [p1, lf1, r25]"))
            ops.append((c + arrive[n] - 8, B, f"vldb.pop.576 ex{ex[order[n]]}, [p1, lf1, r25]"))
        ops.append((c + arrive[31] - 6, MV, "mov p1, r21"))
        for n, r in enumerate(regs):
            j, q = divmod(n, 2)
            s = c + 5 * n
            for w in range(4):
                ops += [(s - 7 + w, A, f"vlda bm{QUARTER[w]}{r}, [p{2 + 2 * q}], #0x40"), (s + 18 + w, ST, f"vst bm{QUARTER[w]}{r}, [p{3 + 2 * q}], #0x40"),
                        (s + 4 * w, V, f"vmac.f dm{r}, dm{r}, ex{2 * w + q}, ex{ex[j, w] if j < 8 else 8}, r3")]
    setup = ["mova r24, #0x0", "mova r25, #0x0", "movxm r3, #0x30c", "mov r21, p1", "mov r16, p0", "mov p0, p3", "nop",
             "vldb.fill.512 [p0, lf0, r24]", "vldb.pop.576 ex8, [p0, lf0, r24]", *["nop"] * 8, "mova r24, #0x0", "mov p0, r16",
             "movxm r17, #0x4800", "mov r16, p2", "add r16, r16, r17", "mov p3, p2", "mov p4, r16", "mov p5, r16"]
    return setup, ops, II, II - 20


def bundle(row, short=False):
    if short:
        return " ; ".join(row[s] for s in sorted(row)) if row else "nop"
    scalar = [row.get(s, IDLE[s]) for s in (X, MV)] if X in row or MV in row else ["nopxm"]
    return " ; ".join([row.get(s, IDLE[s]) for s in (A, B, ST)] + scalar + [row.get(V, IDLE[V])])


def function(name, setup, ops, period, begin):
    table = {}
    for cycle, slot, text in ops:
        assert slot not in table.setdefault(cycle, {}), (name, cycle, table[cycle], text)
        table[cycle][slot] = text
    row = lambda c: bundle(table.get(c, {}))
    first, end = min(table), max(table)
    count = 1
    while all(row(c) == row(c + count * period) for c in range(begin, begin + period)):
        count += 1
    lines = [f'.section .text.{name},"ax",@progbits', f".globl {name}", ".p2align 4", f".type {name},@function", f"{name}:"] + setup
    lines += [f"movxm ls, #.L{name}", f"movxm le, #.L{name}_end", f"mova r0, #{count}", "add.nc lc, r0, #0x0", ".p2align 4"]
    lines += [row(c) for c in range(first, begin)]
    lines += [f".L{name}:"] + [row(c) for c in range(begin, begin + period - 1)] + [f".L{name}_end:", row(begin + period - 1)]
    lines += [row(c) for c in range(begin + count * period, end + 1)] + ["ret lr"] + ["nop"] * 5 + [f".size {name}, .-{name}"]
    print(f"{name}: {count} times {period} cycles, {begin - first} before and {end + 1 - begin - count * period} after", file=sys.stderr)
    return lines


if __name__ == "__main__":
    with open(sys.argv[1], "w", newline="\n") as f:
        f.write("\n".join(function("weigh", *weigh()) + function("gather", *gather())) + "\n")
