"""python chain.py ROLE OUT: chain(x, weights, in, out) for a core of a column. 16 tokens, 128 rows, 256 columns, in 8 parts of 16 rows without a gap between them.
The four cores of a column have 256 of 1,024 columns each. The sums go from one to the next over the cascade: ROLE 0 (top) takes them from bfloat16 numbers at
`in` (p2 moves by m2, 0 repeats the first ones), 1 (mid) from the cascade, 2 (end) writes them to `out` as bfloat16 numbers.
The loop over 4 parts ends after the first 16 cascade words of the next unit have been taken: every core but the last sends 16 more words after a call.
Made like those of prefill_chain.py; a part needs 128 cycles for its products, one in every cycle."""
import sys
A, B, ST, X, MV, V, LNG = range(7)
PERIOD, PARTS, JOBS = 32, 4, 5
IDLE = "nopa", "nopb", "nops", "nopx", "nopm", "nopv"
X_POP, X_FILL = "vlda.pop.576 ex{}, [p0, lf0, r24]", "vlda.fill.512 [p0, lf0, r24]"
W_POP, W_FILL = "vldb.pop.576 ex{}, [p1, lf1, r25]", "vldb.fill.512 [p1, lf1, r25]"
QUARTER, HALF = ("ll", "lh", "hl", "hh"), ("l", "h")


class Conflict(Exception):
    pass


def data(gaps, role):
    table = {}

    def put(c, slot, text, n):
        row = table.setdefault(c, {})
        if slot in row:
            raise Conflict((c, slot, text, row))
        row[slot] = text, n // PARTS

    count = len(gaps)
    base = [sum(gaps[:n]) for n in range(count)]
    regs, spare = [[0, 1, 2, 3]], 4
    for n in range(1, PARTS):
        last = regs[-1]
        regs.append([spare, *last[:3]])
        spare = last[3]
    regs = regs * (count // PARTS)
    for n, start in enumerate(base):
        for c in range(start, start + 128, 4):
            if (c - start) % 16 == 0:
                put(c - 9, A, X_FILL, n)
                put(c - 9, B, W_FILL, n)
            for i in range(2):
                put(c - 8 + i, A, X_POP.format(4 + i), n)
                put(c - 8 + 2 * i, B, W_POP.format(i), n)
            for i in range(4):
                put(c + i, V, f"vmac.f dm{regs[n][i]}, dm{regs[n][i]}, ex{4 + i % 2}, ex{i // 2}, r3", n)
    outs, ins = (2, 4) if role == "end" else (4, 2) if role == "top" else (4, 4)
    out = (lambda r, q: f"vst.conv.bf16.fp32 cm{HALF[q]}{r}, [p3], #0x40") if role == "end" else lambda r, q: f"vmov mcd, bm{QUARTER[q]}{r}"
    into = (lambda r, q: f"vlda.conv.fp32.bf16 cm{HALF[q]}{r}, [p2], m2") if role == "top" else lambda r, q: f"vmov bm{QUARTER[q]}{r}, scd"
    loads, stores = [], []
    for n, start in enumerate(base):
        at, mine = -999, []
        for m in range(4 * outs):
            i, q = divmod(m, outs)
            at = max(at + 1, start + 124 + i + 6)
            while ST in table.get(at, {}):
                at += 1
            put(at, ST, out(regs[n][i], q), n)
            mine.append(at)
        if stores and mine[0] <= stores[-1][-1] + 1:
            raise Conflict("stores")
        stores.append(mine)
    for n, start in enumerate(base):                               # as late as possible
        limit, mine = 10 ** 9, []
        for m in reversed(range(4 * ins)):
            i, q = divmod(m, ins)
            at = min(limit - 1, start + i - 7)
            while A in table.get(at, {}):
                at -= 1
            for old in range(n):                                   # the register is free after it has been stored
                if regs[n][i] in regs[old] and at < stores[old][regs[old].index(regs[n][i]) * outs + outs - 1] - 6:
                    raise Conflict(("load", n, m, at))
            put(at, A, into(regs[n][i], q), n)
            mine.append(at)
            limit = at
        mine.reverse()
        if loads and mine[0] <= loads[-1][-1] + 2:
            raise Conflict("loads")
        loads.append(mine)
    return table, base, loads, stores


def find_gaps(role):
    for inner in range(128, 200):
        for outer in range(inner, 220):
            try:
                gaps = ([inner] * (PARTS - 1) + [outer]) * JOBS
                data(gaps, role)
                return gaps
            except Conflict:
                pass
    raise SystemExit("no schedule")


def bundle(row):
    row = {slot: text for slot, (text, _) in row.items()}
    scalar = [row[LNG]] if LNG in row else [row.get(s, IDLE[s]) for s in (X, MV)] if X in row or MV in row else ["nopxm"]
    return " ; ".join([row.get(s, IDLE[s]) for s in (A, B, ST)] + scalar + [row.get(V, IDLE[V])])


def chain(name, role, gaps=None):
    gaps = gaps or find_gaps(role)
    table, base, loads, stores = data(gaps, role)
    period, middle = sum(gaps[:PARTS]), PARTS * 2
    origin = base[middle]
    at = lambda n: base[middle + n] - origin
    row = lambda c: bundle(table.get(c, {}))
    same = lambda c: all(row(origin + i) == row(origin + i + PERIOD * k) for i in range(c, c + PERIOD) for k in (1, 2))
    loop = [next(c for c in range(at(n) - 1, at(n) + PERIOD) if same(c)) for n in range(PARTS + 1)]
    inside = lambda c: any(c0 <= c < c0 + 3 * PERIOD for c0 in loop)

    def place(text, slot, low, high, own=False):
        taken = {X, MV, LNG} if slot == LNG else {slot, LNG} if slot in (X, MV) else {slot}
        for c in range(low, high + 1):
            cells = {job: table.setdefault(job * period + c, {}) for job in range(-1, JOBS + 1)}
            if not inside(c) and not any(cell.keys() & taken for cell in cells.values()):
                for job, cell in cells.items():
                    cell[slot] = text, job if own else None
                return c
        raise SystemExit(f"no place for {text}: {low} to {high}")

    for n in range(1, PARTS + 1):
        end, own = loop[n - 1] + 3 * PERIOD, n < PARTS
        place("mov p0, r18", MV, at(n - 1) + 118, at(n) - 10, own)
        place(f"movxm ls, #.L{name}{n % PARTS}", LNG, end, loop[n] - 8, own)
        place(f"movxm le, #.L{name}{n % PARTS}_end", LNG, end, loop[n] - 8, own)
        place("add.nc lc, r0, #0x0", MV, end, loop[n] - 8, own)
    place(f"jnz r17, #.L{name}0", LNG, loop[PARTS] - 6, loop[PARTS] - 6)
    place("add r17, r17, #-1", X, loop[PARTS - 1] + 3 * PERIOD, loop[PARTS] - 9)
    begin = origin + loop[0]
    assert all(row(c) == row(c + period) for c in range(begin, begin + period)), "not periodic"
    first = min(c for c in table if any(job == 2 for _, job in table[c].values()))
    head = [bundle({slot: cell for slot, cell in table.get(c, {}).items() if cell[1] == 2}) for c in range(first, begin)]
    lines = [f'.section .text.{name},"ax",@progbits', f".globl {name}", ".p2align 4", f".type {name},@function", f"{name}:",
             "mov m2, r0" if role == "top" else "nop", "mova r24, #0x0", "mova r25, #0x0", "mova r3, #0x30c", "mova r17, #0x2", "mova r0, #0x3", "mov r18, p0",
             f"movxm ls, #.L{name}0", f"movxm le, #.L{name}0_end", "add.nc lc, r0, #0x0", ".p2align 4"] + head
    starts = {origin + loop[n]: n for n in range(PARTS)}
    c = begin
    while c < begin + period:
        if c in starts:
            n = starts[c]
            lines += [f".L{name}{n}:"] + [row(k) for k in range(c, c + PERIOD - 1)] + [f".L{name}{n}_end:", row(c + PERIOD - 1)]
            c += 3 * PERIOD
        else:
            lines.append(row(c))
            c += 1
    lines += ["ret lr"] + ["nop"] * 5 + [f".size {name}, .-{name}"]
    late = [c for c in range(begin + period - period, begin) for s, (t, j) in table.get(c, {}).items() if s == ST]
    return lines


if __name__ == "__main__":
    with open(sys.argv[2], "w", newline="\n") as f:
        f.write("\n".join(chain("chain", ("top", "mid", "end")[int(sys.argv[1])])) + "\n")
