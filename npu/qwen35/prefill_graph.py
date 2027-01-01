"""Prefill of Qwen3.5-4B for two chunks of 128 tokens on 32 cores (prefill.cc, prefill_layout.h): 8 columns of two pairs. A run is one step of a layer. The pairs in rows 2
and 3 compute the products of chunk 0, those in rows 4 and 5 the ones of chunk 1, both with the weights that the column gets. x is broadcast from the
memory tiles, which keep it for all passes of a step. The instruction streams share one xclbin:
    product PASSES WIDTH SHEETS     PASSES * 512 rows, WIDTH * 512 columns, SHEETS 4-bit numbers for a weight
    feed_forward SHEETS             the feed-forward block. SHEETS: of the second product
    attention                       the host writes the length of the keys into the stream: KEYS marks the places
    delta HISTORIES                 the states of a layer. HISTORIES: pieces for the questions
Arguments of a run, all in pieces of 1,152 words unless they say otherwise:
    A  weights: [8 columns]{plan, [pass][sheet][512 columns][2 of 256 columns][2 of 32 rows]}, for the feed-forward block both products
    B  x: [chunk][16 of 32 columns][512 columns]
       attention: [8 columns]{plan, [64 tokens][2 pairs][2 cores][2] queries}
       delta: [8 columns]{plan, [32 tokens]{[2 pairs] values of the first 64 numbers, [8 tokens]{[HISTORIES], [2 pairs] factors}, [2 pairs] values of the last 64}}
    C  attention: keys and values, see KEY. delta: [8 columns][2 parts][2 pairs][16] states
    D  results in buffers of 576 words: product: [chunk][8 columns][pass][8]. feed_forward: x of the second product, then its results
       attention: [16 pairs][64 tokens][16]. delta: [16 pairs][2 parts][32]"""
import sys
import numpy as np
from aie.extras.context import mlir_mod_ctx
from aie.dialects.aie import *
from aie.dialects.aiex import *

kind, *shape = sys.argv[1], *map(int, sys.argv[2:])
i32 = lambda n: np.ndarray[(n,), np.dtype[np.int32]]
IN, OUT, DMA = DMAChannelDir.S2MM, DMAChannelDir.MM2S, WireBundle.DMA
COLUMNS, PAIRS = 8, 16
PIECE, RESULT, HALF = 1152, 576, 144  # words: weights or x of 256 columns, a buffer of results, x of 32 columns and 16 tokens
STACK = 0x800
HUBS = 1, 2, 3, 4, 5, 6              # columns of the memory tiles for x: [chunk][first cores, second cores, set 3 of both]
SETS = 3, 3, 2
BLOCKS = 18                          # of 512 columns that a memory tile keeps
KEY_BLOCK, KEY_LAYER = 3 * 2304, 128 # of the decoder: words of 32 keys: what is left of the keys behind 8 bits, keys, values. Blocks of a layer
KEY_HEAD = 8 * KEY_LAYER * KEY_BLOCK # words from a head to the next one
KEYS = 101                           # marks the number of blocks


def place(*banks):
    """Every list of buffers starts at the given address."""
    out = {}
    for start, limit, items in banks:
        at = start
        for name, words in items:
            out[name] = (at, words)
            at += words * 4
        assert at <= limit, (hex(at), items)
    return out


# A core does not lose cycles as long as x, the sums and the weights that it reads are in different 16 KB banks, and the other core and the DMA use others.
# e: expanded weights; the lower core holds the input stream, the upper one the results.
small = lambda k: [(f"plan{k}", 96)] + [(f"x{k}{i}", PIECE) for i in range(3)]
SETUP = 57
FIRST = place((STACK, 0x4000, small(0)), (0x4000, 0x8000, [("sum0", 4096)]), (0x8000, 0xC000, [("e0", 2304), ("sums0", 800), ("sums1", 800)]),
              (0xC000, 0x10000, [(f"w{i}", PIECE) for i in range(3)] + [("setup0", SETUP)]))
SECOND = place((STACK, 0x4000, small(1)), (0x4000, 0x8000, [("sum1", 4096)]), (0x8000, 0xC000, [("e1", 2304)] + [(f"r0{i}", RESULT) for i in range(3)]),
               (0xC000, 0x10000, [("c0", PIECE), ("c1", PIECE)] + [(f"r1{i}", RESULT) for i in range(3)] + [("setup1", SETUP)]))
# Locks of a tile, as in prefill.cc
W_FREE, W_DONE, W_FULL, W_SECOND, X_FREE, X_FULL = range(6)                                       # first core. W_DONE: it has used the buffer
R_FREE0, R_FULL0, R_FREE1, R_FULL1, _, _, C_FREE0, C_FULL0, C_FREE1, C_FULL1 = range(10)          # second core


def setup(second, side):
    """struct Core: a core sees its own memory at 0x70000, the one above at 0x60000, the one below at 0x40000. The same for locks: from 48, 32 and 0 on."""
    at = lambda name: (0x70000 if (name in SECOND) == bool(second) else 0x40000 if second else 0x60000) + (SECOND if name in SECOND else FIRST)[name][0]
    k = second
    rows = [at(f"sum{k}") + i * 4096 for i in range(4)] + [at(f"x{k}{i}") for i in range(3)] + [at(f"c{k}")]
    s = [at(f"w{i}") for i in range(3)] + ([W_SECOND, W_FREE] if second else [48 + W_FULL, 48 + W_DONE]) + [0]
    s += [at(f"r{k}{i}") for i in range(3)] + ([48 + R_FREE1, 48 + R_FULL1] if second else [32 + R_FREE0, 32 + R_FULL0]) + [0]
    s += [at(f"plan{k}"), at(f"e{k}"), at(f"e{1 - k}"), *rows, at(f"sums{k}"), second, side]
    s += [60, 61, 6, 7, 8, 58] if second else [54, 55, 44, 45, 42, 56]             # expanded weights: own free, full, those of the other one. meet, met
    for i in range(5):                                             # the 4 sets of 16 tokens, then the first one again with a lock that is always free
        n = i % 4 if second else (0, 3, 1, 2)[i % 4]               # the cores use the last set at different times
        to, down = rows[0] + n * 2048, rows[0] + (n + 4) * 2048
        full = (48 + C_FULL1 if second else 32 + C_FULL0) if n == 3 else 48 + X_FULL
        s += [rows[4 + n], down if second else to, to if second else down, full if i < 4 else 63, full - 1]
    assert len(s) == SETUP
    return np.array(s, np.int32)


with mlir_mod_ctx() as ctx:
    @device(AIEDevice.npu2)
    def design():
        shims = [tile(i, 0) for i in range(COLUMNS)]
        hubs = [tile(c, 1) for c in HUBS]
        pairs = [[tile(n // 2, 2 + n % 2 * 2 + k) for k in range(2)] for n in range(PAIRS)]
        run = external_func("run", inputs=[i32(SETUP)], link_with="prefill.o")

        def channels(bd, rings):
            """rings: (direction, channel, blocks). blocks: an endless ring of (buffer, acquire, release). The buffers of 1,152 words that arrive
            on the channels of x get the order [32 of 8 columns][2 of 8 tokens][72 bytes]; the stream has the first 8 tokens before the last 8."""
            count, at = len(rings), len(rings) + 1
            for i, (direction, channel, blocks, *order) in enumerate(rings):
                with bd[i]:
                    dma_start(direction, channel, dest=bd[at], chain=bd[i + 1])
                for j, (memory, size, take, give) in enumerate(blocks):
                    with bd[at + j]:
                        use_lock(take, LockAction.AcquireGreaterEqual)
                        dma_bd(memory, offset=0, transfer_len=size, **(order[0] if order else {}))
                        use_lock(give, LockAction.Release)
                        next_bd(bd[at + (j + 1) % len(blocks)])
                at += len(blocks)
            with bd[count]:
                EndOp()

        def program(n, first, second):
            shim, side = shims[n // 2], n % 2
            data = {k: buffer(t, i32(size), name=f"{k}_{n}", address=at, **(dict(initial_value=setup(int(k[-1]), side)) if k.startswith("setup") else {}))
                    for t, table in ((first, FIRST), (second, SECOND)) for k, (at, size) in table.items()}
            name = lambda t, i, init: lock(t, lock_id=i, init=init, sym_name=f"lock{n}_{0 if t is first else 1}_{i}")
            a = [name(first, i, init) for i, init in enumerate((3, 0, 0, 0, 3, 0, 1, 0, 0))]                      # 6, 7: e0 free, full
            b = [name(second, i, init) for i, init in enumerate((3, 0, 3, 0, 3, 0, 1, 0, 1, 0, 0, 0, 1, 0))]  # 12, 13: e1 free, full
            name(first, 15, 1), name(second, 15, 1)                               # always free
            by_columns = dict(sizes=[2, 32, PIECE // 64], strides=[PIECE // 64, PIECE // 32, 1])
            x = lambda k, locks: (IN, 1, [(data[f"x{k}{i}"], PIECE, locks[X_FREE], locks[X_FULL]) for i in range(3)], by_columns)

            @mem(first)
            def dma(bd):
                channels(bd, [(IN, 0, [(data[f"w{i}"], PIECE, a[W_FREE], a[W_FULL]) for i in range(3)]), x(0, a)])

            @mem(second)
            def dma(bd):
                channels(bd, [x(1, b), (IN, 0, [(data[f"c{k}"], PIECE, b[C_FREE0 + 2 * k], b[C_FULL0 + 2 * k]) for k in range(2)], by_columns),
                              (OUT, 0, [(data[f"r{k}{i}"], RESULT, b[2 * k + 1], b[2 * k]) for i in range(3) for k in range(2)])])

            flow(shim, DMA, 0, first, DMA, 0)
            for i, (t, channel) in enumerate(((first, 1), (second, 1), (second, 0))):
                flow(hubs[side * 3 + i], DMA, 0, t, DMA, channel)
            flow(second, DMA, 0, shim, DMA, side)
            shim_dma_allocation(f"r{n}", shim, IN, side)

            for k, t in enumerate((first, second)):
                @core(t, stack_size=STACK)
                def body():
                    run(data[f"setup{k}"])

        for n, (first, second) in enumerate(pairs):
            program(n, first, second)
        for i, shim in enumerate(shims):
            shim_dma_allocation(f"w{i}", shim, OUT, 0)
        kept, full, free_blocks = [], [], []                       # x: [512 columns][256 columns][set][8 tokens][8 of 32 columns]
        for i, (column, t) in enumerate(zip(HUBS, hubs)):
            shim_dma_allocation(f"x{i}", shims[column], OUT, 1)
            flow(shims[column], DMA, 1, t, DMA, 0)
            kept.append(buffer(t, i32(BLOCKS * 2 * SETS[i % 3] * 8 * HALF), name=f"x_{i}"))
            full.append(lock(t, lock_id=0, init=0, sym_name=f"x_full_{i}"))
            free_blocks.append(lock(t, lock_id=1, init=BLOCKS, sym_name=f"x_free_{i}"))

        big = i32(1 << 28)

        @runtime_sequence(big, big, big, big)
        def sequence(A, B, C, D):
            def tasks(name, blocks, repeat=1, token=False):
                """blocks: (buffer, offset, sizes, strides, iteration) one after the other, all of them `repeat` times. Not started."""
                t = dma_configure_task_for(name, repeat_count=repeat - 1, issue_token=token)
                with bds(t) as bd:
                    for i, (buffer, offset, sizes, strides, step) in enumerate(blocks):
                        with bd[i]:
                            shim_dma_bd(buffer, offset=offset, sizes=sizes, strides=strides, iteration=step)
                            next_bd(bd[i + 1]) if i + 1 < len(blocks) else EndOp()
                return t

            line = lambda buffer, offset, words, step=None: (buffer, offset, [1, 1, words], [0, 0, 1], step)
            start = lambda *lists: [dma_start_task(t) for tasks in lists for t in tasks]
            wait = lambda tasks: [dma_await_task(t) for t in tasks]

            def keep(passes, blocks):
                """The memory tiles take the x of a step once and send it for every pass."""
                for i, t in enumerate(hubs):
                    sets = SETS[i % 3]
                    size = 2 * sets * 8 * HALF                     # of 512 columns
                    arrive = dma_configure_task(t, IN, 0, repeat_count=blocks - 1)
                    with bds(arrive) as bd:
                        for half in range(2):                      # 256 columns: [8 parts][set][8 tokens] -> [set][8 tokens][8 parts]
                            with bd[half]:
                                if half:
                                    use_lock(free_blocks[i], LockAction.AcquireGreaterEqual, value=1)
                                dma_bd(kept[i], sizes=[8, 2 * sets, HALF // 2], strides=[HALF // 2, 4 * HALF, 1], offset=half * size // 2, transfer_len=size // 2, iteration=BdIteration(blocks, size))
                                if half:
                                    use_lock(full[i], LockAction.Release, value=1)
                                EndOp() if half else next_bd(bd[1])
                    first = dma_configure_task(t, OUT, 0, repeat_count=blocks - 1)
                    with bds(first) as bd:
                        with bd[0]:
                            use_lock(full[i], LockAction.AcquireGreaterEqual, value=1)
                            dma_bd(kept[i], offset=0, transfer_len=size, iteration=BdIteration(blocks, size))
                            use_lock(free_blocks[i], LockAction.Release, value=1)
                            EndOp()
                    start([arrive, first])
                    if passes > 1:
                        again = dma_configure_task(t, OUT, 0, repeat_count=passes - 2)
                        with bds(again) as bd:
                            with bd[0]:
                                dma_bd(kept[i], offset=0, transfer_len=blocks * size)
                                EndOp()
                        start([again])

            def wide(memory, at, width):
                """x: [chunk][16 of 32 columns][512 columns] pieces -> the memory tiles"""
                out = []
                for i in range(len(HUBS)):
                    begin, step, k = at + i // 3 * PAIRS * width * PIECE, width * PIECE, i % 3
                    if k < 2:
                        out.append(tasks(f"x{i}", [(memory, begin + k * 4 * HALF, [width, 16, 3 * HALF], [PIECE, step, 1], None)]))
                    else:
                        out.append(tasks(f"x{i}", [(memory, begin + 3 * HALF, [16, 2, HALF], [step, 4 * HALF, 1], BdIteration(width, PIECE))], width))
                return out

            def rows(at, passes):
                size = passes * 8 * RESULT
                return [tasks(f"r{n}", [line(D, at + (n % 2 * COLUMNS + n // 2) * size, size)], token=True) for n in range(PAIRS)]

            # The results come much later than all others, so their descriptors are the last ones: the NPU does not wait for them.
            if kind == "product":
                passes, width, sheets = shape
                keep(passes * sheets, width)
                words = (1 + passes * sheets * width * 4) * PIECE
                start([tasks(f"w{i}", [line(A, i * words, words)]) for i in range(COLUMNS)], wide(B, 0, width))
                received = rows(0, passes)
                start(received)
                wait(received)
            elif kind == "feed_forward":
                sheets, = shape
                gates, width, many, passes = 36, 5, 18, 5
                keep(gates, width)
                words = (2 + gates * width * 4 + passes * sheets * many * 4) * PIECE
                start([tasks(f"w{i}", [line(A, i * words, words)]) for i in range(COLUMNS)], wide(B, 0, width))
                first = [tasks(f"r{n}", [line(D, (n % 2 * PAIRS + n // 2 + 8 * h) * many * PIECE, PIECE, BdIteration(many, PIECE)) for h in range(2)], many, True) for n in range(PAIRS)]
                start(first)
                keep(passes * sheets, many)
                second, received = wide(D, 0, many), rows(2 * PAIRS * many * PIECE, passes)
                start(received)
                wait(first)                                        # x of the second product is complete
                start(second)
                wait(received)
            elif kind == "attention":
                words = 33 * PIECE
                for i in range(COLUMNS):
                    keys = i // 2 * KEY_HEAD + KEY_BLOCK // 3      # behind what is left of the keys
                    start([tasks(f"w{i}", [line(B, i * words, PIECE)]),
                           tasks(f"w{i}", [line(B, i * words + PIECE, 8 * PIECE, BdIteration(4, 8 * PIECE)), (C, keys, [KEYS, 8, 576], [KEY_BLOCK, 576, 1], None)], 4)])
                received = [tasks(f"r{n}", [line(D, n * 64 * RESULT, 64 * RESULT)], token=True) for n in range(PAIRS)]
                start(received)
                wait(received)
            else:
                group = (4 + 4 * (2 + shape[0])) * PIECE
                words = PIECE + 8 * group
                for i in range(COLUMNS):
                    begin, state = i * words + PIECE, i * 64 * PIECE
                    fetch = lambda part: [line(C, state + part * 32 * PIECE, 32 * PIECE)]
                    start([tasks(f"w{i}", [line(B, i * words, PIECE)] + fetch(0)), tasks(f"w{i}", [line(B, begin, group - 2 * PIECE, BdIteration(8, group))], 8), tasks(f"w{i}", fetch(1)),
                           tasks(f"w{i}", [line(B, begin + group - 2 * PIECE, 2 * PIECE, BdIteration(8, group)), line(B, begin + 2 * PIECE, group - 4 * PIECE, BdIteration(8, group))], 8)])
                received = [tasks(f"r{n}", [f(part) for part in range(2) for f in (lambda part: line(D, (n * 2 + part) * 32 * RESULT, 32 * RESULT),
                            lambda part: line(C, (n // 2 * 4 + part * 2 + n % 2) * 16 * PIECE, 32 * RESULT))], token=True) for n in range(PAIRS)]
                start(received)
                wait(received)

    print(ctx.module)
