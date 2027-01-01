"""python graph.py NAME UNITS...: the data flow of the vision tower on 32 cores, with the instructions of the run NAME (see passes.py) for these numbers of units.
See layout.h. An array in B has room for a multiple of 64 units: [unit][8 columns][2,304 bytes].
Arguments of a run: A weights [pass][8 columns][row 2 to 5]{plan, weights}, B arrays, C arrays [8 columns][unit][4,096 bytes], the positions after the last one."""
import re
import sys
from pathlib import Path

import numpy as np
from aie.extras.context import mlir_mod_ctx
from aie.dialects.aie import *
from aie.dialects.aiex import *

from passes import RUNS, rounds, shares

text = (Path(__file__).parent / "layout.h").read_text(encoding="utf-8")
C = {k: int(v, 0) for k, v in re.findall(r"(k\w+) = (0x[0-9A-Fa-f]+|\d+)[,;]", text)}
LOCKS = [s.strip() for s in re.search(r"enum Lock \{(.*?)\}", text).group(1).split(",")]
OPS = [s.strip() for s in re.search(r"enum Op \{(.*?)\}", text).group(1).split(",")]
i32 = lambda n: np.ndarray[(n,), np.dtype[np.int32]]
IN, OUT, DMA = DMAChannelDir.S2MM, DMAChannelDir.MM2S, WireBundle.DMA
COLUMNS, STACK, RING = 8, 0x600, 40
PIECE, PLAN, WEIGHTS, HALF_OUT, SIDE = C["kPiece"] // 4, C["kPlan"] // 4, C["kWeights"] // 4, 576, 1024
CORE = PLAN + WEIGHTS                                              # words for a core and a pass
X_COLUMN = {5: 1, 4: 3, 3: 5, 2: 7}                                # the shim that sends x to a row
ONE = LockAction.AcquireGreaterEqual
POSITIONS = 6                                                      # array in C

# In the memory of a core: name, place, words
BUFFERS = (("plan", "kAtPlan", PLAN), ("x0", "kAtX0", PIECE), ("x1", "kAtX1", PIECE), ("w", "kAtW", WEIGHTS), ("side", "kAtSide", 2304),
           ("o0", "kAtOut0", HALF_OUT), ("o1", "kAtOut1", HALF_OUT))
FREE = {"kXFree": 2, "kPlanFree": 1, "kWFree": 1, "kSideFree": 2, "kOutFree": 2, "kHalfFree": 2, "kQFree": 1}


def design(name, sizes):
    with mlir_mod_ctx() as ctx:
        @device(AIEDevice.npu2, sym_name="vision")           # aiecc names the files vision_NAME_UNITS
        def body():
            sequences(name, sizes, *fabric())
    return ctx.module


def fabric():
    """The cores, their memory and the connections"""
    shims, hubs = [tile(c, 0) for c in range(COLUMNS)], [tile(c, 1) for c in range(COLUMNS)]
    cores = {(c, r): tile(c, r) for c in range(COLUMNS) for r in range(2, 6)}
    data, locks = {}, {}
    for (c, r), t in cores.items():
        for name, at, size in BUFFERS[:None if r == 2 else -2]:    # only the end of a column has results
            data[c, r, name] = buffer(t, i32(size), name=f"{name}_{c}_{r}", address=C[at])
        for i, name in enumerate(LOCKS):
            locks[c, r, name] = lock(t, lock_id=i, init=FREE.get(name, 0), sym_name=f"l{i}_{c}_{r}")

    def ring(bd, channels):
        """channels: (direction, channel, [(buffer, offset, words, lock to take, lock to give)]), each an endless ring"""
        at = len(channels) + 1
        for i, (direction, channel, blocks) in enumerate(channels):
            with bd[i]:
                dma_start(direction, channel, dest=bd[at], chain=bd[i + 1])
            for j, (memory, offset, words, take, put) in enumerate(blocks):
                with bd[at + j]:
                    use_lock(take, ONE)
                    dma_bd(memory, offset=offset, transfer_len=words)
                    use_lock(put, LockAction.Release)
                    next_bd(bd[at + (j + 1) % len(blocks)])
            at += len(blocks)
        with bd[len(channels)]:
            EndOp()

    def program(c, r):
        t, at, l = cores[c, r], lambda n: data[c, r, n], lambda n: locks[c, r, n]

        @mem(t)
        def dma(bd):
            channels = [(IN, 0, [(at(f"x{i}"), 0, PIECE, l("kXFree"), l("kXFull")) for i in range(2)])]
            if r == 2:
                channels += [(OUT, 0, [(at(f"o{i}"), 0, HALF_OUT, l("kOutFull"), l("kOutFree")) for i in range(2)]),
                             (OUT, 1, [(at("side"), i * SIDE, SIDE, l("kHalfFull"), l("kHalfFree")) for i in range(2)])]
            ring(bd, channels)

    for c, r in cores:
        program(c, r)
    kernels = {k: external_func(f"run{k}", inputs=[i32(PLAN)], link_with=f"v{k}.o") for k in range(3)}
    for (c, r), t in cores.items():
        @core(t, stack_size=STACK)
        def body():
            kernels[{5: 0, 2: 2}.get(r, 1)](data[c, r, "plan"])
    for c in range(COLUMNS):
        for r in (5, 4, 3):
            cascade_flow(cores[c, r], cores[c, r - 1])
        flow(shims[c], DMA, 0, hubs[c], DMA, 0)
        for r in range(2, 6):
            flow(hubs[c], DMA, r - 2, cores[c, r], DMA, 1)
        flow(cores[c, 2], DMA, 0, shims[c], DMA, 0)
        flow(cores[c, 2], DMA, 1, shims[c], DMA, 1)
        shim_dma_allocation(f"w{c}", shims[c], OUT, 0), shim_dma_allocation(f"o{c}", shims[c], IN, 0), shim_dma_allocation(f"h{c}", shims[c], IN, 1)
    for r, c in X_COLUMN.items():
        for k in range(COLUMNS):
            flow(shims[c], DMA, 1, cores[k, r], DMA, 0)
        shim_dma_allocation(f"x{r}", shims[c], OUT, 1)
    kept = [buffer(t, i32(4 * CORE + RING * SIDE), name=f"kept{c}") for c, t in enumerate(hubs)]
    hub = [[lock(t, lock_id=i, init=n, sym_name=f"h{i}_{c}") for i, n in enumerate((1, 0) * 4 + (RING, 0))] for c, t in enumerate(hubs)]
    return hubs, cores, data, locks, kept, hub


def sequences(name, sizes, hubs, cores, data, locks, kept, hub):
    for units in sizes:
        @runtime_sequence(i32(1 << 28), i32(1 << 28), i32(1 << 28), sym_name=f"{name}_{units}")
        def sequence(A, B, C):
            instructions(RUNS[name](units), units, A, B, C, hubs, cores, data, locks, kept, hub)


def instructions(passes, units, A, B, C, hubs, cores, data, locks, kept, hub):
    array_words, half_words = -(-units // 64) * 64 * 4 * PIECE, COLUMNS * units * SIDE   # of an array in B, in C

    def task(t, direction, channel, blocks, repeat=1, first=None):
        """blocks: (buffer, offset, words, lock, how many, lock, how many, iteration)"""
        k = dma_configure_task(t, direction, channel, repeat_count=repeat - 1)
        with bds(k) as bd:
            for i, (memory, offset, words, take, n, put, m, step) in enumerate(blocks):
                with bd[i]:
                    use_lock(take, ONE, value=n)
                    dma_bd(memory, offset=offset, transfer_len=words, **(dict(iteration=step) if step else {}), **(dict(bd_id=first + i) if first is not None else {}))
                    use_lock(put, LockAction.Release, value=m)
                    next_bd(bd[i + 1]) if i + 1 < len(blocks) else EndOp()
        return k

    def shim(name, memory, offset, sizes, strides, token=False):
        k = dma_configure_task_for(name, repeat_count=0, issue_token=token)
        with bds(k) as bd:
            with bd[0]:
                shim_dma_bd(memory, offset=offset, sizes=sizes, strides=strides)
                EndOp()
        return k

    start = lambda *many: [dma_start_task(k) for k in many]
    line = lambda name, memory, offset, words, token=False: shim(name, memory, offset, [1, 1, words], [0, 0, 1], token)
    # What stays the same for all passes: only a word starts it
    weights_in, weights_out, plan_in, turn_out, turn_core, query_in, query_out, query_core = ([] for _ in range(8))
    side_tasks = {p.units: [] for p in passes if p.start not in "-r"}
    heads = 16 * len(rounds(units))
    for c in range(COLUMNS):
        h = hub[c]
        weights_in.append(task(hubs[c], IN, 0, [(kept[c], i * CORE, CORE, h[2 * i], 1, h[2 * i + 1], 1, None) for i in range(4)]))
        weights_out += [task(hubs[c], OUT, i, [(kept[c], i * CORE, CORE, h[2 * i + 1], 1, h[2 * i], 1, None)]) for i in range(4)]
        for r in range(2, 6):
            l = lambda n: locks[c, r, n]
            plan_in.append(task(cores[c, r], IN, 1, [(data[c, r, "plan"], 0, PLAN, l("kPlanFree"), 1, l("kPlanFull"), 1, None),
                                                     (data[c, r, "w"], 0, WEIGHTS, l("kWFree"), 1, l("kWFull"), 1, None)], first=8))
        step = BdIteration(RING, SIDE)
        ring_in = (kept[c], 4 * CORE, SIDE, h[8], 1, h[9], 1, step)
        ring_out = (kept[c], 4 * CORE, SIDE, h[9], 1, h[8], 1, step)
        for k, (many, tasks) in enumerate(side_tasks.items()):
            assert many % 2 == 0
            l = lambda n: locks[c, 5, n]
            tasks += [task(hubs[c], IN, 0, [ring_in], many), task(hubs[c], OUT, 3, [ring_out], many),
                      task(cores[c, 5], IN, 1, [(data[c, 5, "side"], i * SIDE, SIDE, l("kSideFree"), 1, l("kSideFull"), 1, None) for i in range(2)], many // 2, first=10 + 2 * k)]
        if any(p.start == "r" for p in passes):
            l = lambda n: locks[c, 2, n]
            turn_out.append((task(hubs[c], IN, 0, [ring_in], units // 2), task(hubs[c], OUT, 0, [ring_out], units // 2)))
            turn_core.append(task(cores[c, 2], IN, 1, [(data[c, 2, "side"], i * SIDE // 2, SIDE // 2, l("kSideFree"), 1, l("kSideFull"), 1, None) for i in range(2)],
                                  units // 2, first=10))
        if any(p.op == "kAttention" for p in passes):
            query_in.append(task(hubs[c], IN, 0, [(kept[c], i * CORE, 2 * PIECE, h[2 * i], 1, h[2 * i + 1], 1, None) for i in range(4)], heads))
            query_out += [task(hubs[c], OUT, i, [(kept[c], i * CORE, 2 * PIECE, h[2 * i + 1], 1, h[2 * i], 1, None)], heads) for i in range(4)]
            query_core += [task(cores[c, r], IN, 1, [(data[c, r, "side"], 0, 2 * PIECE, locks[c, r, "kQFree"], 1, locks[c, r, "kQFull"], 1, None)],
                                heads, first=12) for r in range(2, 6)]

    def head(array, h, rows):
        """Keys and values of a head: k [2 units], v [8 of 8 numbers][2 units]. rows: the first piece and how many, for the rows 2 to 5"""
        tasks, unit = [], 4 * PIECE
        for r, (first, n) in zip(range(2, 6), rows):
            k = dma_configure_task_for(f"x{r}", repeat_count=n - 1, issue_token=True)
            with bds(k) as bd:
                with bd[0]:
                    shim_dma_bd(B, offset=array[1] * array_words + h * 288 + first * 2 * unit, sizes=[1, 2, 288], strides=[0, unit, 1], iteration=BdIteration(n, 2 * unit))
                    next_bd(bd[1])
                with bd[1]:
                    shim_dma_bd(B, offset=array[2] * array_words + h * 288 + first * 2 * unit, sizes=[8, 2, 36], strides=[36, unit, 1], iteration=BdIteration(n, 2 * unit))
                    EndOp()
            tasks.append(k)
        return tasks

    def four_times(c, offset):                                     # the same 128 queries for the cores of a column
        k = dma_configure_task_for(f"w{c}", repeat_count=15, issue_token=False)
        with bds(k) as bd:
            for i in range(4):
                with bd[i]:
                    shim_dma_bd(B, offset=offset, sizes=[1, 8, 288], strides=[0, 4 * PIECE, 1], iteration=BdIteration(16, 288))
                    next_bd(bd[i + 1]) if i < 3 else EndOp()
        return k

    def attention(p, first, shared):                               # a round
        array, many, pieces = [int(a) for a in p.x.split(",")], 8 if shared else 32, units // 2
        at = lambda a, c: a * array_words + (first + c * many) * 4 * PIECE
        qs = [four_times(c, at(array[0], c)) if shared else shim(f"w{c}", B, at(array[0], c), [16, 32, 288], [288, 4 * PIECE, 1]) for c in range(COLUMNS)]
        results = [shim(f"o{c}", B, at(int(p.out), c), [16, many, 288], [288, 4 * PIECE, 1], True) for c in range(COLUMNS)]
        start(*qs, *results)
        return qs, results, [(array, h, rows) for h in range(16) for rows in ([shares(pieces)] if shared else [[(f, min(64, pieces - f))] * 4 for f in range(0, pieces, 64)])]

    def load(n):                                                   # the weights of a pass, while the pass before it runs
        ws = [line(f"w{c}", A, (n * COLUMNS + c) * 4 * CORE, 4 * CORE) for c in range(COLUMNS)]
        start(*weights_in, *ws, *weights_out, *plan_in)
        return ws

    def place(spec, many):                                         # the first word of an array
        n, _, k = spec.partition(".")
        return int(n) * array_words + int(k or 0) * many * 4 * PIECE

    def patches(p, r):                                             # x of a pass for a row of cores: parts of 256 columns
        many, (array, at, j) = p.units, p.x.partition("@")
        if not at:
            return [(place(p.x, many) + (5 - r) * PIECE, [many, 2, PIECE // 2], [4 * PIECE, PIECE // 2, 1])]
        begin, j, eights = int(array) * array_words + (5 - r) * PIECE, int(j), units // 2  # eights: of 2 x 2 patches
        main = eights // 2
        blocks = [(begin + j * 4 * PIECE, [main, 2, PIECE // 2], [16 * PIECE, PIECE // 2, 1])]
        if eights % 2:
            blocks.append((begin + (4 * main + j // 2) * 4 * PIECE + j % 2 * 18, [1, 1, PIECE], [0, 0, 1]))
        return blocks + [(begin, [1, 1, PIECE], [0, 0, 1])] * (many - main - eights % 2)

    def shim_list(name, memory, blocks):
        k = dma_configure_task_for(name, repeat_count=0, issue_token=False)
        with bds(k) as bd:
            for i, (offset, sizes, strides) in enumerate(blocks):
                with bd[i]:
                    shim_dma_bd(memory, offset=offset, sizes=sizes, strides=strides)
                    next_bd(bd[i + 1]) if i + 1 < len(blocks) else EndOp()
        return k

    old = load(0)
    for n, p in enumerate(passes):
        if p.op == "kAttention":
            start(*query_in, *query_out, *query_core)
            for i, which in enumerate(rounds(units)):
                (qs, results, jobs), flying = attention(p, *which), []
                if i + 1 == len(rounds(units)):
                    new = load(n + 1) if n + 1 < len(passes) else []
                for job in jobs:
                    if len(flying) == 3:
                        for k in flying.pop(0):
                            dma_await_task(k)
                    flying.append(head(*job))
                    start(*flying[-1])
                for k in [k for tasks in flying for k in tasks] + results:
                    dma_await_task(k)
                for k in qs:
                    dma_free_task(k)
            for k in old:
                dma_free_task(k)
            old = new
            continue
        many = p.units
        xs = [shim_list(f"x{r}", B, patches(p, r)) for r in X_COLUMN]
        start(*xs)
        results, sides = [], []
        if p.out != "-":
            results += [shim(f"o{c}", B, place(p.out, many) + c * HALF_OUT, [1, many, HALF_OUT], [0, 4 * PIECE, 1], True) for c in range(COLUMNS)]
        if p.half != "-":
            results += [line(f"h{c}", C, int(p.half) * half_words + c * many * SIDE, many * SIDE, True) for c in range(COLUMNS)]
        start(*results)
        if p.start == "r":
            sides = [line(f"w{c}", C, POSITIONS * half_words, units * SIDE // 2) for c in range(COLUMNS)]
            start(*sides, *(k for pair in turn_out for k in pair), *turn_core)
        elif p.start != "-":
            sides = [line(f"w{c}", C, int(p.start) * half_words + c * many * SIDE, many * SIDE) for c in range(COLUMNS)]
            start(*sides, *side_tasks[many])
        new = load(n + 1) if n + 1 < len(passes) else []
        for k in results:
            dma_await_task(k)
        for k in old + xs + sides:
            dma_free_task(k)
        old = new


if __name__ == "__main__":
    print(design(sys.argv[1], [int(a) for a in sys.argv[2:]]))
