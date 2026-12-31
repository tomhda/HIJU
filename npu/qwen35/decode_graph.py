"""Decoder of Qwen3.5-4B: the connections of the cores (decode.cc) and the instructions of a run. argv: `head` or `no_head`, with the output layer or without it, or `guess`: the layer that guesses the next token.
Core n of both sets receives stream n. Cores 0 to 7 of a set have role 0 (delta nets), cores 8 to 15 role 1 (attention). The cores of a set are in groups
of four that gather their blocks for a memory tile; from there, all blocks go to every core of the set and to the host. The states of a column come back
through one channel: [2048 words of a chunk: columns 0 to 63 of both value heads, columns 64 to 127].
Arguments of a run: A0 [8 streams of role 0: weights and states], A1 [8 streams of role 1: weights], B keys and values
[key heads][layers][32 positions][3 chunks], D results [2 tokens][rounds][16 blocks]. PIECES (MARK in qwen35_shape.py): the host writes the length of the keys."""
import sys
from pathlib import Path
import numpy as np
from aie.extras.context import mlir_mod_ctx
from aie.extras import types as T
from aie.extras.dialects import arith, memref
from aie.dialects.aie import *
from aie.dialects.aiex import *
from aie.helpers.dialects.scf import _for as loop
sys.path.insert(0, str(Path(__file__).parent.parent))
import qwen35_shape as plan

GUESS = sys.argv[1] == "guess"
PERIODS, HEAD = 1 if GUESS else 8, sys.argv[1] != "no_head"
i32 = lambda n: np.ndarray[(n,), np.dtype[np.int32]]
f32 = lambda n: np.ndarray[(n,), np.dtype[np.float32]]
P, C = ObjectFifoPort.Produce, ObjectFifoPort.Consume
CORES, GROUP, SETS, HALF = 16, 4, 2, 8
W, BLOCK, OUT, KEYS = plan.W, 64, 512, 3 * plan.W

with mlir_mod_ctx() as ctx:
    @device(AIEDevice.npu2)
    def design():
        n32 = np.int32
        f = [{name: external_func(f"{name}_{role}", inputs=args, link_with=f"decode{role}.o") for name, args in dict(
            open=[i32(plan.WORDS[role]), n32, n32],
            next=[i32(plan.WORDS[role])],
            take_chunk=[i32(plan.WORDS[role]), n32, i32(W)],
            pass_link=[i32(plan.WORDS[role]), n32, f32(32)],
            make_block=[i32(plan.WORDS[role]), n32, i32(BLOCK)],
            take_block=[i32(plan.WORDS[role]), n32, i32(BLOCK * CORES)],
            take_after=[i32(plan.WORDS[role]), n32, i32(W)],
            send_one=[i32(BLOCK), i32(BLOCK)],
            send_two=[i32(BLOCK), i32(BLOCK), i32(BLOCK * 2)],
            send_four=[i32(BLOCK * 2), i32(BLOCK), i32(BLOCK), i32(BLOCK * 4)],
            **({} if role else dict(take_state=[i32(plan.WORDS[0]), n32, n32, i32(W), i32(OUT)], leave=[i32(plan.WORDS[0]), n32, i32(OUT)]))).items()} for role in (0, 1)]
        shims, memories = [tile(i, 0) for i in range(8)], [tile(i, 1) for i in range(8)]
        hubs = memories[3:5]
        tiles = [[tile(i, row) for row in rows for i in range(8)] for rows in ((2, 5), (3, 4))]

        w = [object_fifo(f"w{n}", shims[n % 8], [tiles[s][n] for s in range(SETS)], 2, i32(W)) for n in range(CORES)]
        link = [object_fifo(f"link{n}", tiles[0][n], tiles[1][n], 2, f32(32)) for n in range(CORES)]
        # In a group of four, core 0 sends to core 1, cores 1 and 3 to core 2, and core 2 to the memory tile.
        # A core gets the blocks of all others before it makes the next one: one buffer is enough.
        y, every, back = [], [], []
        for s in range(SETS):
            y.append([])
            for n, t in enumerate(tiles[s]):
                to, blocks = {0: (n + 1, 1), 1: (n + 1, 2), 2: (None, 4), 3: (n - 1, 1)}[n % GROUP]
                y[s].append(object_fifo(f"y{s}_{n}", t, hubs[s] if to is None else tiles[s][to], [1, 2] if to is None else 1, i32(BLOCK * blocks)))
            every.append(object_fifo(f"every{s}", hubs[s], [*tiles[s], shims[3 + s]], [2] + [1] * CORES + [2], i32(BLOCK * CORES)))
            object_fifo_link(y[s][2::GROUP], every[s], [i * BLOCK * GROUP for i in range(CORES // GROUP)], [])
            back.append([object_fifo(f"back{s}_{n}", tiles[s][n], memories[n], [2, 2], i32(OUT)) for n in range(HALF)])
        states = [object_fifo(f"state{n}", memories[n], shims[n], 2, i32(OUT * 2)) for n in range(HALF)]
        for n in range(HALF):
            object_fifo_link([back[0][n], back[1][n]], states[n], [0, OUT], [])

        def program(set, n, t):
            role = n // HALF
            g = f[role]
            state, block = buffer(t, i32(plan.WORDS[role]), name=f"core{set}_{n}"), buffer(t, i32(BLOCK), name=f"block{set}_{n}")
            out_of, everything, port = y[set], every[set], C if set else P

            @core(t, stack_size=plan.STACK)
            def body():
                count = lambda i: memref.load(state, [arith.constant(i, index=True)])
                number = lambda i: arith.index_cast(i, to=T.i32())
                g["open"](state, n, set)
                for _ in loop(0, 0x7FFFFFFF):
                    g["next"](state)
                    for i in loop(0, count(0)):
                        g["take_chunk"](state, number(i), w[n].acquire(C, 1))
                        w[n].release(C, 1)
                    if role == 0:
                        for i in loop(0, count(2)):
                            chunk = w[n].acquire(C, 1)
                            for half in 0, 1:
                                g["take_state"](state, number(i), half, chunk, back[set][n].acquire(P, 1))
                                back[set][n].release(P, 1)
                            w[n].release(C, 1)
                    for i in loop(0, count(1)):
                        g["pass_link"](state, number(i), link[n].acquire(port, 1))
                        link[n].release(port, 1)
                    if role == 0:
                        for i in loop(0, count(3)):
                            g["leave"](state, number(i), back[set][n].acquire(P, 1))
                            back[set][n].release(P, 1)
                    for i in loop(0, count(4)):
                        g["make_block"](state, number(i), block)
                        out = out_of[n].acquire(P, 1)
                        if n % GROUP == 1:
                            g["send_two"](out_of[n - 1].acquire(C, 1), block, out)
                            out_of[n - 1].release(C, 1)
                        elif n % GROUP == 2:
                            g["send_four"](out_of[n - 1].acquire(C, 1), block, out_of[n + 1].acquire(C, 1), out)
                            out_of[n - 1].release(C, 1)
                            out_of[n + 1].release(C, 1)
                        else:
                            g["send_one"](block, out)
                        out_of[n].release(P, 1)
                        g["take_block"](state, number(i), everything.acquire(C, 1))
                        everything.release(C, 1)
                    for i in loop(0, count(5)):
                        g["take_after"](state, number(i), w[n].acquire(C, 1))
                        w[n].release(C, 1)

        for s in range(SETS):
            for n, t in enumerate(tiles[s]):
                program(s, n, t)

        results = (plan.GUESS_ROUNDS if GUESS else plan.rounds(PERIODS, HEAD)) * BLOCK * CORES
        big = i32(1 << 29)

        @runtime_sequence(big, big, big, i32(results * SETS))
        def run(A0, A1, B, D):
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
            if GUESS:
                head = [line(A, n * plan.step(r) + plan.places(r, 8, True, "head")[0][0] * W, 5 * plan.HEAD * W) for r, A in enumerate((A0, A1)) for n in range(HALF)]
                keys = lambda n: (B, ((4 * 8 + n // 2) * plan.POSITIONS // 32 + n % 2) * KEYS, [plan.MARK, 12, KEYS // 12], [2 * KEYS, KEYS // 12, 1], 0)
                for n in range(HALF):
                    at0, at1 = (n * plan.step(r) + plan.guess_at(r) * W for r in (0, 1))
                    task(f"w{n}", [line(A0, at0, (2 + plan.GUESS_IN + plan.guess_layer(0)) * W), head[n]])
                    done.append(task(f"w{n + HALF}", [line(A1, at1, (2 + plan.GUESS_IN + 1) * W), keys(n), line(A1, at1 + (2 + plan.GUESS_IN + 1) * W, (plan.guess_layer(1) - 1) * W), head[n + HALF]], token=True))
                for t in done: dma_await_task(t)
                return
            # The distance of two layers is too large for one descriptor, and a channel has a queue for four tasks. So the tasks of later layers start when
            # earlier ones have ended. States: a task for each layer, two units. Keys: a task for each period, with the weights behind the keys.
            units, unit = plan.places(0, PERIODS, HEAD, "state")[0], plan.STATE * W
            store = lambda at: [task(f"state{n}", [(A0, n * plan.step(0) + at * W + 2 * W, [16, 4, OUT], [W, OUT, 1], unit),
                                                   (A0, n * plan.step(0) + at * W, [1, 6, OUT], [0, OUT, 1], unit)], 2, True) for n in range(HALF)]
            end = plan.places(0, PERIODS, HEAD, "init")[1]
            parts, end1 = plan.places(1, PERIODS, HEAD, "keys")      # where the weights behind the keys start
            parts.append(end1)
            keys = lambda n, i: (B, ((n // 2 * 8 + i) * plan.POSITIONS // 32 + n % 2) * KEYS, [plan.MARK, 12, KEYS // 12], [2 * KEYS, KEYS // 12, 1], 0)
            attend = lambda i: [task(f"w{n + HALF}", [keys(n, i), line(A1, n * plan.step(1) + parts[i] * W, (parts[i + 1] - parts[i]) * W)], token=True) for n in range(HALF)]
            def wait(tasks):
                for t in tasks: dma_await_task(t)
            stores = [store(at) for at in units[:3]]
            for n in range(HALF):
                task(f"w{n}", [line(A0, n * plan.step(0), end * W)])
                task(f"w{n + HALF}", [line(A1, n * plan.step(1), parts[0] * W)])
            attends = [attend(i) for i in range(min(3, PERIODS))]
            for j in range(3, len(units)):
                wait(stores[j - 3])
                if j % 3 == 0 and 3 <= j // 3 < PERIODS:            # a layer of period j / 3 - 1 has ended: the keys of the one two before it are done
                    wait(attends[j // 3 - 3])
                    attends.append(attend(j // 3))
                stores.append(store(units[j]))
            wait(sum(stores[-3:] + attends[-3:], []) + done)

    print(ctx.module)
