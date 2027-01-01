"""The vision tower as runs of the NPU: a run for the patches, one for each layer, one for the merger. A run is a row of passes, each a product of 1,024 x 1,024
numbers for all patches, or the attention of a layer.

Order of the patches: blocks of 64 (16 merged tokens), in them the 16 first ones of the 2 x 2 patches of a token, the 16 second ones, and so on. 8 merged tokens that
are left at the end are 4 times 8 patches. A unit is 16 patches.
Arrays in B (bfp16): 0 and 10 the residual stream, 1 to 9 inside of a layer; for the merger 1 the normed patches, 2 the hidden numbers, 3 the results.
Arrays in C (bfloat16): 0 and 5 the residual stream, 1 to 4 sums, 6 the rotary positions, 7 the learned positions."""
from typing import NamedTuple

import numpy as np

MOST = 510                                                         # units of a picture: 2,040 tokens, as of 1920 x 1088
LAYERS, DIM, OUT_DIM = 24, 1024, 2560


class Pass(NamedTuple):
    name: str
    op: str                                                        # what the end cores do with the sums: enum Op of layout.h
    x: str                                                         # an array in B, or three of them for the attention
    # N.K: the K-th array of that many units inside of array N. N@J: the patches J of every 2 x 2
    out: str                                                       # an array in B, or -
    start: str                                                     # what the sums start with: an array in C, r for the rotary positions, or -
    half: str                                                      # an array in C for the results in bfloat16, or -
    units: int


# Of a layer: queries, keys and values; the attention; the residual; the parts of the feed-forward block
LAYER = """
q     kRope       0      1  r  -
k     kRope       0      2  r  -
v     kTurn       0      3  -  -
att   kAttention  1,2,3  4  -  -
o     kSum        4      9  0  1
up0   kGelu       9      5  -  -
down0 kPart       5      -  1  2
up1   kGelu       9      6  -  -
down1 kPart       6      -  2  3
up2   kGelu       9      7  -  -
down2 kPart       7      -  3  4
up3   kGelu       9      8  -  -
down3 kSum        8     10  4  5
"""


def even(units):
    return [Pass(*line.split(), units) for line in LAYER.split("\n") if line]


def odd(units):
    """The same with the residual stream from the other array and back"""
    b, c = {"0": "10", "10": "0"}, {"0": "5", "5": "0"}
    return [p._replace(x=b.get(p.x, p.x), out=b.get(p.out, p.out), start=c.get(p.start, p.start), half=c.get(p.half, p.half)) for p in even(units)]


def embed(units):
    return [Pass("p", "kSum", "1", "0", "7", "0", units)]


def merge(units):
    """A LayerNorm, 4,096 x 4,096 numbers, GELU, 3,072 x 4,096 numbers: 2,560 of the rows are results"""
    merged = merged_units(units)
    out = [Pass("n", "kLinear", "0", "1", "-", "-", units)]
    for p in range(4):
        out += [Pass(f"a{p}{j}", "kGelu" if j == 3 else "kPart", f"1@{j}", f"2.{p}" if j == 3 else "-", str(j or "-"), "-" if j == 3 else str(j + 1), merged) for j in range(4)]
    for r in range(3):
        out += [Pass(f"b{r}{p}", "kSum" if p == 3 else "kPart", f"2.{p}", f"3.{r}" if p == 3 else "-", str(p or "-"), "450"[r] if p == 3 else str(p + 1), merged) for p in range(4)]
    return out


RUNS = dict(embed=embed, even=even, odd=odd, merge=merge)


def merged_units(units):                                           # units of 16 merged tokens, an even number
    return -(-units // 8) * 2


def rounds(units):
    """Of the attention: (first unit, whether the cores of a column share the keys). 4,096 queries with all keys in every core, or 1,024 with shared keys in a quarter of the time"""
    full, rest = divmod(units, 256)
    if rest > 192:
        full, rest = full + 1, 0
    return [(256 * i, False) for i in range(full)] + [(256 * full + 64 * i, True) for i in range(-(-rest // 64))]


def shares(pieces):
    """Of the keys for the rows 2 to 5: (first piece, how many)"""
    n = [pieces // 4 + (i < pieces % 4) for i in range(4)]
    return [(sum(n[:i]), n[i]) for i in range(4)]


class Shape:
    """Of a picture with `height` x `width` patches"""
    def __init__(self, height, width):
        if height % 2 or width % 2 or not 0 < height * width <= MOST * 16:
            raise ValueError(f"a picture of {width * 16} x {height * 16} pixels: expected multiples of 32 and at most {MOST * 4:,} tokens")
        self.height, self.width, self.tokens = height, width, height * width // 4
        eights = -(-self.tokens // 8)
        self.units, self.merged = 2 * eights, merged_units(2 * eights)
        last = self.tokens - 8 * (eights - 1)                      # tokens in the last 8
        self.masked = 0 if last == 8 else 1 if eights % 2 else 2   # pieces of 32 keys at the end with keys that do not exist
        self.valid = [last] * 4 if eights % 2 else [8, last] * 2   # keys in the 8s of these
        tokens, whole = np.arange(8 * eights).reshape(-1, 8), eights // 2 * 2
        order = (tokens[:whole].reshape(-1, 1, 16) * 4 + np.arange(4)[:, None]).reshape(-1)
        if eights % 2:
            order = np.concatenate([order, (tokens[whole:] * 4 + np.arange(4)[:, None]).reshape(-1)])
        self.order = np.where(order < 4 * self.tokens, order, -1)  # the number of a patch in the order of the model, or -1


def size(text):
    """The shape of a picture of WIDTHxHEIGHT pixels"""
    width, height = map(int, text.split("x"))
    if width % 32 or height % 32:
        raise ValueError(f"{text}: expected multiples of 32")
    return Shape(height // 16, width // 16)
