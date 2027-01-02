"""The vision tower of Qwen3.5-4B, with the weights of H2O-Lightning-4B or pplx-decider-flash-v1.2, on the NPU: a picture -> a row of 2,560 numbers for each token. npu/vision/passes.py describes the runs."""
from collections import OrderedDict
from contextlib import nullcontext
import ctypes as c
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(1, str(ROOT / "npu/vision"))
from passes import DIM, LAYERS, MOST, OUT_DIM, RUNS, Shape, merged_units, rounds, shares

OPS = "kLinear kRope kTurn kGelu kSum kPart kAttention".split()    # enum Op of npu/vision/layout.h
PLAN, WEIGHTS, BIAS = 448, 36864, 64                               # bytes of struct Plan, of the weights of a core for a pass; where the bias is in the plan
CORE, CORES = PLAN + WEIGHTS, 32
B_UNIT, C_UNIT = 18432, 32768                                      # bytes of 16 patches in an array of B (bfp16), of C (bfloat16)
ROTARY, LEARNED = 6, 7                                             # arrays in C
GRID = 48                                                          # the learned positions are for GRID x GRID patches


def bfp16(x):
    """[..., 8] -> [..., 9] bytes: an exponent and 8 numbers"""
    x = np.asarray(x, np.float32)
    most = np.abs(x).max(-1, keepdims=True)
    exponent = np.where(most > 0, np.floor(np.log2(np.maximum(most, 1e-30))) + 1, -120)
    exponent += np.abs(np.round(most * np.exp2(7 - exponent))) > 127
    return np.concatenate([(exponent + 126).astype(np.uint8), np.round(x * np.exp2(7 - exponent).astype(np.float32)).astype(np.int8).view(np.uint8)], -1)


def from_bfp16(b):
    return b[..., 1:].view(np.int8).astype(np.float32) * np.exp2(b[..., :1].astype(np.float32) - 133)


def bfloat16(x):
    u = np.ascontiguousarray(x, np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def patches_of(b):
    """An array of B, [unit][128 of 8 numbers][2 of 8 patches][8 patches][9] -> [patch][1024]"""
    return from_bfp16(b.reshape(-1, 128, 2, 8, 9)).transpose(0, 2, 3, 1, 4).reshape(-1, DIM)


def halves(x):
    """[patch][1024] -> an array of C: [8 columns][unit][16 of 8 numbers][2 of 8 patches][8 patches][8]"""
    return bfloat16(x.reshape(-1, 2, 8, 8, 16, 8).transpose(3, 0, 4, 1, 2, 5))


def plan(op, units, start=False, keys=0, masked=0, shared=0):
    """struct Plan of all cores without the bias"""
    p = np.zeros((8, 4, PLAN), np.uint8)
    p[..., :16] = np.array([OPS.index(op), units, start, keys], np.int32).view(np.uint8)
    p[..., 16] = np.arange(3, -1, -1)                              # cores above this one
    p[..., 20], p[..., 24] = masked, shared
    p[..., 28], p[:, 3, 32] = [n for _, n in shares(keys)], masked
    p[..., 320:392] = np.array([127] + [64] * 8, np.uint8).repeat(8).reshape(9, 8).T.reshape(-1)  # the 8 x 8 identity
    return p.reshape(CORES, PLAN)


def plan_of(p, masked):
    """The plan of a pass"""
    if p.op != "kAttention":
        return plan(p.op, p.units, p.start not in "-r")
    parts = rounds(p.units)
    whole = sum(not shared for _, shared in parts)
    return plan(p.op, 16 * whole, keys=p.units // 2, masked=masked, shared=16 * (len(parts) - whole))


def rows_of(shape):
    """The row and the column of every patch in the order of the model: 2 x 2 patches for each token"""
    t = np.arange(4 * shape.tokens)
    token, at, width = t // 4, t % 4, shape.width // 2
    return token // width * 2 + at // 2, token % width * 2 + at % 2


class Tower:
    """Use it from one thread at a time. After an error of the NPU, close it and open another one."""

    def __init__(self, weights=ROOT / "local/h2o/vision.safetensors", build=ROOT / "build/h2o"):
        self.build, self.shape, self.codes = Path(build), None, {}
        d = self.dll = c.CDLL(str(self.build / "engine.dll"))
        d.vision_error.restype, d.vision_run.restype = c.c_char_p, c.c_double
        d.vision_open.restype = d.vision_data.restype = c.c_void_p
        d.vision_open.argtypes = [c.c_char_p, c.c_size_t, c.c_size_t]
        d.vision_close.argtypes = [c.c_void_p]
        d.vision_data.argtypes = [c.c_void_p, c.c_int]
        d.vision_add.argtypes = [c.c_void_p, c.c_size_t]
        d.vision_load.argtypes = [c.c_void_p, c.c_char_p]
        d.vision_sync.argtypes = [c.c_void_p, c.c_int, c.c_int]
        d.vision_run.argtypes = [c.c_void_p, c.c_void_p, c.c_void_p, c.c_int]
        d.vision_patches.argtypes = [c.c_void_p, c.c_void_p, c.c_int, c.c_void_p, c.c_int]
        d.vision_rows.argtypes = [c.c_void_p, c.c_int, c.c_int, c.c_void_p]
        b, half = 11 * -(-MOST // 64) * 64 * B_UNIT, 8 * MOST * C_UNIT
        self.handle = d.vision_open(str(self.build / "vision.xclbin").encode(), b, half)
        self._good(self.handle or -1)
        self.b, self.c = self._bytes(0, b), self._bytes(1, half)
        with safe_open(weights, "np") as f:
            self.positions = f.get_tensor("positions").reshape(GRID, GRID, DIM)
            self.weights = [self._load(f.get_slice("weights"), run, i) for run, i in self._runs()]

    def _good(self, result):
        if result < 0:
            raise RuntimeError(self.dll.vision_error().decode(errors="replace"))
        return result

    def _bytes(self, i, size):
        return np.ctypeslib.as_array(c.cast(self.dll.vision_data(self.handle, i), c.POINTER(c.c_uint8)), (size,))

    @staticmethod
    def _runs():
        """(name of the instructions, place of its first weights in the file) of all runs"""
        out, at = [], 0
        for i in range(LAYERS):
            out.append(("even" if i % 2 == 0 else "odd", at))
            at += 12
        return [("embed", at), *out, ("merge", at + 1)]

    def _load(self, tensor, run, first):
        """A buffer with the weights and the biases of a run. Returns the name of the run, its number and [pass][core][CORE]"""
        row = RUNS[run](8)
        i = self._good(self.dll.vision_add(self.handle, len(row) * CORES * CORE))
        data, at = self._bytes(i, len(row) * CORES * CORE).reshape(len(row), CORES, CORE), first
        for k, p in enumerate(row):
            if p.op != "kAttention":                               # which has no weights
                from_file = tensor[at:at + 1][0]
                data[k, :, BIAS:BIAS + 256], data[k, :, PLAN:], at = from_file[:, :256], from_file[:, 256:], at + 1
        return run, i, data

    def _code(self, run, units):
        if (run, units) not in self.codes:
            path = self.build / f"vision_{run}_{units}.bin"
            if not path.is_file():
                raise ValueError(f"there are no instructions for this size. To make them: python build.py {self.build.name} {self.shape.width * 16}x{self.shape.height * 16}")
            self.codes[run, units] = self._good(self.dll.vision_load(self.handle, str(path).encode()))
        return self.codes[run, units]

    def _set(self, height, width):
        """The plans, the positions and the instructions for pictures with so many patches"""
        if self.shape and (self.shape.height, self.shape.width) == (height, width):
            return
        before, self.shape = self.shape, Shape(height, width)
        shape = self.shape
        try:
            self.jobs = [np.array(v, np.int32) for v in zip(*((self._code(run, shape.units), i) for run, i, _ in self.weights))]
        except ValueError:
            self.shape = before
            raise
        for run, i, data in self.weights:
            for k, p in enumerate(RUNS[run](shape.units)):
                new = plan_of(p, shape.masked)
                data[k, :, :BIAS], data[k, :, BIAS + 256:PLAN] = new[:, :BIAS], new[:, BIAS + 256:]
                if p.op == "kAttention":                           # the bytes of the chances that stay, [4 of 8 keys][2 of 8 queries][8][9]: for the last keys
                    stay = np.arange(9) <= np.array(shape.valid)[:, None, None, None]
                    data[k, :, PLAN:PLAN + 576] = np.where(stay, 255, 0).repeat(2, 1).repeat(8, 2).astype(np.uint8).reshape(-1)
            self._good(self.dll.vision_sync(self.handle, i, 0))
        self._place(shape)

    def _place(self, shape):
        """The positions of the patches -> C"""
        rows, columns = rows_of(shape)
        here = shape.order >= 0
        order, size = shape.order[here], shape.units * C_UNIT
        speed = 1 / 10000 ** (np.arange(0, 32, 2) / 32)
        angles = np.concatenate([rows[:, None] * speed, columns[:, None] * speed], 1)
        table = np.zeros((2, 16 * shape.units, 32), np.float32)
        table[:, here] = np.stack([np.cos(angles), np.sin(angles)])[:, order]
        table = bfloat16(table.reshape(2, shape.units, 2, 8, 4, 8).transpose(1, 4, 2, 0, 3, 5)).view(np.uint8).reshape(-1)
        self.c[ROTARY * size:][:table.size] = table

        def between(at, patches):                                  # the learned positions on both sides, and how near the second one is
            at = (at.astype(np.float32) * np.float32(GRID - 1) / max(patches - 1, 1)).astype(np.float32)
            low = np.floor(at)
            return low.astype(int), np.minimum(low + 1, GRID - 1).astype(int), (at - low)[:, None]

        top, bottom, down = between(rows, shape.height)
        left, right, across = between(columns, shape.width)
        row = lambda y: self.positions[y, left] * (1 - across) + self.positions[y, right] * across
        learned = np.zeros((16 * shape.units, DIM), np.float32)
        learned[here] = (row(top) * (1 - down) + row(bottom) * down)[order]
        self.c[LEARNED * size:][:size] = halves(learned).view(np.uint8).reshape(-1)
        self._good(self.dll.vision_sync(self.handle, 1, 0))

    def __call__(self, image):
        """image: [height][width][3] bytes, multiples of 32. Returns [token][2560] and the ms of the NPU"""
        self._set(image.shape[0] // 16, image.shape[1] // 16)
        self.put(image)
        ms = self.run(*self.jobs)
        self._good(self.dll.vision_sync(self.handle, 1, 1))
        size, out = self.shape.units * C_UNIT, np.empty((self.shape.tokens, OUT_DIM), np.float32)
        arrays = (c.c_void_p * 3)(*(self.c.ctypes.data + i * size for i in (4, 5, 0)))
        self.dll.vision_rows(arrays, merged_units(self.shape.units), self.shape.tokens, out.ctypes.data)
        return out, ms

    def put(self, image):
        """The patches of a picture -> array 1 of B"""
        image, order = np.ascontiguousarray(image, np.uint8), np.ascontiguousarray(self.shape.order, np.int32)
        self.dll.vision_patches(self.array(1).ctypes.data, image.ctypes.data, self.shape.width, order.ctypes.data, self.shape.units)
        self._good(self.dll.vision_sync(self.handle, 0, 0))

    def run(self, codes, weights):
        return self._good(self.dll.vision_run(self.handle, codes.ctypes.data, weights.ctypes.data, len(codes)))

    def array(self, i):
        """Array i of B for the size of the last picture"""
        room = -(-self.shape.units // 64) * 64 * B_UNIT
        return self.b[i * room:][:self.shape.units * B_UNIT]

    def close(self):
        if self.handle:
            self.b = self.c = self.weights = None
            self.dll.vision_close(self.handle)
            self.handle = None


class Viewer:
    """A tower that keeps the rows of the last pictures, and opens the NPU again after an error"""
    def __init__(self, weights, build, npu=nullcontext()):
        """npu: a lock for the time in which the tower runs"""
        self.open, self.npu = lambda: Tower(weights, build), npu
        self.tower, self.rows = self.open(), OrderedDict()
        self.seconds = self.npu_seconds = 0.0                      # of all pictures

    def __call__(self, picture):
        """picture: (name, width, height, image). The tower runs once for a picture and a size."""
        *name, image = picture
        name, size = tuple(name), tuple(name[1:])
        if name not in self.rows:
            begin = time.perf_counter()
            shown = np.asarray(image if image.size == size else image.resize(size, Image.Resampling.BICUBIC))
            with self.npu:
                self.rows[name], ms = self._look(shown)
            self.seconds, self.npu_seconds = self.seconds + time.perf_counter() - begin, self.npu_seconds + ms / 1000
            while len(self.rows) > 4:
                self.rows.popitem(last=False)
        return self.rows[name]

    def _look(self, image):
        for attempt in range(3):
            try:
                if not self.tower:
                    self.tower = self.open()
                return self.tower(image)
            except RuntimeError as e:
                failed = e
                self.close()
        raise failed

    def close(self):
        if self.tower:
            self.tower.close()
        self.tower = None
