"""Decoding with one run for all layers (decode.cc). Two sets of 16 cores compute one token each.

Core i of both sets receives stream i: weights and tail chunks. The cores of a set are in groups of four, which gather their results
for the memory tile. From there, all results go to every core of the set and to the host.
The stream of a core alternates between the weights and the keys and values of the context: [init, stages up to the first attention], then for every
layer with attention its keys and values and [output projection, feed-forward block, the stages up to the next attention]. A task repeats a chain of
descriptors for that, and each repetition moves on by a layer (Qwen3) or by two of them (LFM3: one with all tokens, one with a window).
Arguments of a run: A weights [16 streams], B keys and values, D results [2 tokens].
    Qwen3  B: [heads][layers][32 positions][3 pieces]. The first layers can have offsets behind their weights (kShifts in layout.h), so their parts are longer.
    LFM3   B: [32 positions][heads][layers with attention][4 pieces and a gap]. A distance in a descriptor is at most 2^20 words. So a part of the
           weights is six blocks, and the blocks of five parts take turns in the memory: see Run::chunk() in engine.cpp.
The host writes the lengths and some places in B into the instruction stream (engine.cpp): PIECES, WINDOW, STRIDE and START only mark them."""
import sys
import numpy as np
from aie.extras.context import mlir_mod_ctx
from aie.extras import types as T
from aie.extras.dialects import arith, memref
from aie.dialects.aie import *
from aie.dialects.aiex import *
from aie.helpers.dialects.scf import _for as loop
from shape import CHUNK, PIECES, START, STRIDE, WINDOW, read

# The name of a file in configs/, then `head` or `no_head`: with the output layer or without it
shape, no_head = read(sys.argv[1]), sys.argv[2] == "no_head"
places, stride, head, rounds = shape.decode                      # stride: chunks between the streams, rounds: of the results
last = stride - places[-1] - no_head * head                      # chunks behind the last keys
rounds -= no_head * shape.head_rounds
i32 = lambda n: np.ndarray[(n,), np.dtype[np.int32]]
f32 = lambda n: np.ndarray[(n,), np.dtype[np.float32]]
P, C = ObjectFifoPort.Produce, ObjectFifoPort.Consume
CORES, GROUP, SETS = 16, 4, 2
W, BLOCK, STATE, NARROW, WIDE = CHUNK, 64, shape.state_words, 1088, 4096  # words, as in layout.h and decode.cc
# FIRST, NEXT: chunks before the first keys, between those of two layers. LAYERS: with attention. KEYS, STEP: words for 32 positions, and with the gap
HEADS, LAYERS, FIRST, NEXT, KEYS, STEP = shape.num_key_value_heads, len(places), shape.first, shape.next, shape.key_words, shape.key_step
SHIFTED, OFFSETS = shape.q4_1_layers, shape.groups                      # layers with offsets, their chunks
PARTS, TURNS = 6, (LAYERS - 1) // 2                                    # with a window: blocks of a part of the weights, parts that take turns

with mlir_mod_ctx() as ctx:
    @device(AIEDevice.npu2)
    def design():
        n32 = np.int32
        f = {name: external_func(name, inputs=args, link_with="decode.o") for name, args in dict(
            open=[i32(STATE), f32(shape.hidden_size), i32(NARROW), i32(WIDE), f32(384), n32, n32],
            next=[i32(STATE)],
            take_chunk=[i32(STATE), n32, i32(W)],
            pass_own=[i32(STATE), n32, f32(32)],
            make_block=[i32(STATE), n32, i32(BLOCK)],
            take_block=[i32(STATE), n32, i32(BLOCK * CORES)],
            send_one=[i32(BLOCK), i32(BLOCK)],
            send_two=[i32(BLOCK), i32(BLOCK), i32(BLOCK * 2)],
            send_four=[i32(BLOCK * 2), i32(BLOCK), i32(BLOCK), i32(BLOCK * 4)]).items()}
        shims = [tile(i, 0) for i in range(8)]
        hubs = [tile(3, 1), tile(4, 1)]
        tiles = [[tile(i, row) for row in rows for i in range(8)] for rows in ((2, 5), (3, 4))]

        w = [object_fifo(f"w{n}", shims[n % 8], [tiles[s][n] for s in range(SETS)], 2, i32(W)) for n in range(CORES)]
        link = [object_fifo(f"link{n}", tiles[0][n], tiles[1][n], 2, f32(32)) for n in range(CORES)]
        # In a group of four, core 0 sends to core 1, cores 1 and 3 to core 2, and core 2 to the memory tile.
        y, every = [], []
        for s in range(SETS):
            y.append([])
            for n, t in enumerate(tiles[s]):
                to, blocks = {0: (n + 1, 1), 1: (n + 1, 2), 2: (None, 4), 3: (n - 1, 1)}[n % GROUP]
                y[s].append(object_fifo(f"y{s}_{n}", t, hubs[s] if to is None else tiles[s][to], 2, i32(BLOCK * blocks)))
            every.append(object_fifo(f"every{s}", hubs[s], [*tiles[s], shims[3 + s]], 2, i32(BLOCK * CORES)))
            object_fifo_link(y[s][2::GROUP], every[s], [i * BLOCK * GROUP for i in range(CORES // GROUP)], [])

        def program(set, n, t):
            name = f"{set}_{n}"
            state, h, own = buffer(t, i32(STATE), name=f"state{name}"), buffer(t, f32(shape.hidden_size), name=f"h{name}"), buffer(t, f32(384), name=f"own{name}")
            narrow, wide, block = (buffer(t, i32(size), name=f"{kind}{name}") for kind, size in (("narrow", NARROW), ("wide", WIDE), ("block", BLOCK)))
            out_of, everything, port = y[set], every[set], C if set else P

            @core(t, stack_size=3072)
            def body():
                count = lambda i: memref.load(state, [arith.constant(i, index=True)])
                number = lambda i: arith.index_cast(i, to=T.i32())
                f["open"](state, h, narrow, wide, own, n, set)
                for _ in loop(0, 0x7FFFFFFF):
                    f["next"](state)
                    for i in loop(0, count(0)):
                        f["take_chunk"](state, number(i), w[n].acquire(C, 1))
                        w[n].release(C, 1)
                    for i in loop(0, count(1)):
                        f["pass_own"](state, number(i), link[n].acquire(port, 1))
                        link[n].release(port, 1)
                    for i in loop(0, count(2)):
                        f["make_block"](state, number(i), block)
                        out = out_of[n].acquire(P, 1)
                        if n % GROUP == 1:
                            f["send_two"](out_of[n - 1].acquire(C, 1), block, out)
                            out_of[n - 1].release(C, 1)
                        elif n % GROUP == 2:
                            f["send_four"](out_of[n - 1].acquire(C, 1), block, out_of[n + 1].acquire(C, 1), out)
                            out_of[n - 1].release(C, 1)
                            out_of[n + 1].release(C, 1)
                        else:
                            f["send_one"](block, out)
                        out_of[n].release(P, 1)
                        f["take_block"](state, number(i), everything.acquire(C, 1))
                        everything.release(C, 1)

        for s in range(SETS):
            for n, t in enumerate(tiles[s]):
                program(s, n, t)

        align = 512 * 1024 // 4
        step = -(-stride * W // align) * align                   # words between the streams, as in engine.cpp
        results = rounds * BLOCK * CORES
        big = i32(1 << 28)

        @runtime_sequence(big, big, i32(results * SETS))
        def run(A, B, D):
            def task(name, blocks, repeat=1, token=False):
                """blocks: (buffer, offset, sizes, strides, words from one repetition to the next), one after the other, all of them `repeat` times."""
                t = dma_configure_task_for(name, repeat_count=repeat - 1, issue_token=token)
                with bds(t) as bd:
                    for i, (buffer, offset, sizes, strides, move) in enumerate(blocks):
                        with bd[i]:
                            shim_dma_bd(buffer, offset=offset, sizes=sizes, strides=strides, iteration=BdIteration(repeat, move) if repeat > 1 else None)
                            next_bd(bd[i + 1]) if i + 1 < len(blocks) else EndOp()
                dma_start_task(t)
                return t

            line = lambda buffer, offset, words: (buffer, offset, [1, 1, words], [0, 0, 1], words)
            done = [task(f"every{s}", [line(D, s * results, results)], token=True) for s in range(SETS)]

            def one_kind(i, at):                                 # two cores share a head: each one takes every other block of 32 positions
                keys = lambda layer: (B, ((i // 2 * LAYERS + layer) * STRIDE + i % 2) * KEYS, [PIECES, 6, KEYS // 6], [2 * KEYS, KEYS // 6, 1], STRIDE * KEYS)
                for layer, count, chunks in (0, SHIFTED, NEXT + OFFSETS), (SHIFTED, LAYERS - 1 - SHIFTED, NEXT):
                    if count:
                        task(f"w{i}", [keys(layer), line(A, at, chunks * W)], count)
                    at += count * chunks * W
                task(f"w{i}", [keys(LAYERS - 1), line(A, at, last * W)])

            def two_kinds(i, at):                                # four cores share a head: each one takes every fourth block of 32 positions
                around = HEADS * LAYERS * STEP                   # from 32 positions to the next ones
                keys = lambda layer: (B, i % 4 * around + (i // 4 * LAYERS + layer) * STEP + layer % 2 * START * around,
                                      [WINDOW if layer % 2 else PIECES, 8, KEYS // 8], [4 * around, KEYS // 8, 1], 2 * STEP)
                block = NEXT // PARTS * W
                part = lambda k: (A, at + k * TURNS * NEXT * W, [PARTS, block // 576, 576], [TURNS * block, 576, 1], block)
                task(f"w{i}", [keys(0), part(0), keys(1), part(1)], TURNS)
                task(f"w{i}", [keys(LAYERS - 1), line(A, at + (LAYERS - 1) * NEXT * W, last * W)])

            for i in range(CORES):
                task(f"w{i}", [line(A, i * step, FIRST * W)])
                (two_kinds if shape.sliding else one_kind)(i, i * step + FIRST * W)
            for t in done:
                dma_await_task(t)

    print(ctx.module)
