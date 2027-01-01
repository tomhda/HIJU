"""What follows from the numbers of a model in configs/: the constants of the kernels and the engine, and the sizes of the instruction streams.

A stage is a part of a layer: a short convolution, the products in front of the attention, the output projection behind either of them, or the
feed-forward block. A run of the prompt program goes from one attention to the next. engine.cpp packs the weights in the same order and compares
its counts with those from here."""
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
import tomllib

import qwen35_shape

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
CHUNK = 2304                                                       # words, as in layout.h
MARKS = PIECES, WINDOW, STRIDE, START = 102, 106, 131, 137         # of decode_graph.py: see there
PREFILL_KEYS, PREFILL_HEAD = (101, 107), 56320                     # marks of prefill_graph.py for the lengths of the keys, and for the distance of the heads with a window
# The instruction streams that engine.cpp knows, in the order of its enum
NAMES = ("decode", "decode_no_head", "prompt_first", "prompt_middle", "prompt_middle_shifted", "prompt_last", "follow_last", "follow_head",
         "tap_middle", "tap_last", "tap_follow_last", "draft_first", "draft_middle", "draft_last", "draft_context", "draft_join")
DRAFT = dict(draft_first=(73, 12), draft_middle=(404, 13), draft_last=(339, 5), draft_context=(120, 18), draft_join=(97, 15))  # engine/draft.h
up = lambda a, b: -(-a // b)


@dataclass(frozen=True)
class Shape:
    """The table [model] of a configuration."""
    architecture: str
    layers: str
    hidden_size: int
    intermediate_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    vocab_size: int
    norm_eps: float
    rope_theta: float
    control_tokens: tuple
    partial_rotary_factor: float = 1.0
    sliding_window: int = 256
    sliding_rope_theta: float = 0.0
    conv_L_cache: int = 7
    post_norms: bool = False
    gates: bool = False
    first_token_apart: bool = False
    q4_1_layers: int = 0
    draft: bool = False

    # For build.py: the source file in engine/, and source, object file, definitions of the kernels
    engine = "engine"
    kernels = ("decode", "decode"), ("prefill", "prefill"), *(("prompt", f"prompt{k}", f"-DSECOND={k}", f"-DRUN=run{k}") for k in range(2))

    def __post_init__(self):
        """What the kernels and the engine can compute"""
        def need(ok, what):
            if not ok:
                raise SystemExit(f"this model does not fit the engine: {what}")
        object.__setattr__(self, "layers", self.layers.replace(" ", ""))
        need(self.hidden_size in (1024, 2048), "hidden_size has to be 1024 or 2048")
        need(self.intermediate_size % 512 == 0 and 0 < self.intermediate_size <= (7168 if self.q4_1_layers else 7680),
             "intermediate_size has to be a multiple of 512, up to 7680, or 7168 with Q4_1 weights")
        need(self.num_attention_heads == 16 and self.head_dim == 128, "the attention has to have 16 heads of 128 numbers")
        need(self.vocab_size % 128 == 0 and self.head_steps <= 15, f"vocab_size has to be a multiple of 128, up to {15 * 3 * 512 * self.input_groups:,}")
        need(self.partial_rotary_factor in (0.5, 1), "partial_rotary_factor has to be 0.5 or 1")
        if self.sliding:
            pairs = self.layers.lstrip("c")
            need(self.layers[0] == "c" and pairs[1::2].strip("c") == "" and len(pairs) % 2 == 0 and pairs[::2] == "fs" * (len(pairs) // 4) + "f" and len(pairs) >= 6 and len(self.layers) <= 24,
                 "with a sliding window, there are up to 24 layers. They start with c, every attention has one convolution behind it, and f and s take turns from f to f")
            need(self.num_key_value_heads == 4 and not self.first_token_apart and not self.q4_1_layers and self.sliding_window == 256 and self.conv_L_cache == 7 and self.sliding_rope_theta,
                 "with a sliding window: 4 key heads, a window of 256, convolutions of 7 tokens, no Q4_1 weights")
            need(self.hidden_size == 2048, "with convolutions, hidden_size has to be 2048")
            need(self.next % 6 == 0, "the weights from one attention to the next one have to have a multiple of 6 chunks")
        else:
            need(self.layers.strip("f") == "" and 2 < len(self.layers) <= 64, "without a sliding window, all layers have attention, and there are 3 to 64 of them")
            need(self.num_key_value_heads == 8 and self.first_token_apart and not self.gates and self.partial_rotary_factor == 1,
                 "without a sliding window: 8 key heads, first_token_apart, no gates, partial_rotary_factor 1")
            need(self.next + self.groups <= 455, "the weights of a layer are too long for one transfer")
        need(self.q4_1_layers < len(self.layers) - 1, "the last two layers cannot have Q4_1 weights")
        need(not self.draft or (self.sliding and self.hidden_size == 2048 and len(self.layers) == 24), "the draft model is for LFM3-1.7B")

    # ---------------------------------------------------------------- numbers of a layer. A group: 32 rows for each of 16 cores or pairs of cores
    @property
    def sliding(self):
        return "s" in self.layers

    @property
    def convolutions(self):
        return self.layers.count("c")

    @property
    def small_code(self):                                          # decode.cc with convolutions, gates and a window hardly fits into the 16 KB of a core: no inlining, tail merging
        return self.convolutions > 0

    packed = False                                                 # whether pack.py shortens the inner loops of prefill.cc, which is larger in other models

    @property
    def groups(self):                                              # of the residual, also its columns / 512
        return self.hidden_size // 512

    @property
    def mixed(self):                                               # of what the attention returns
        return self.num_attention_heads * self.head_dim // 512

    @property
    def blocks(self):                                              # of the feed-forward channels
        return self.intermediate_size // 512

    @property
    def input_rows(self):                                          # queries, keys, values and gates
        return self.head_dim * (self.num_attention_heads + 2 * self.num_key_value_heads) + self.gates * self.num_attention_heads

    @property
    def input_groups(self):
        return up(self.input_rows, 512)

    @property
    def head_steps(self):                                          # the output layer in three runs of the prompt program, in steps of input_groups
        return up(self.vocab_size, 3 * 512 * self.input_groups)

    # ---------------------------------------------------------------- decode_graph.py
    @cached_property
    def decode(self):
        """Chunks of a stream in front of the keys and values of every attention, all of them, those of the output layer, and all result rounds."""
        k, chunks, rounds, keys = self.groups, 4, 0, []
        for l, kind in enumerate(self.layers):
            if kind == "c":
                chunks, rounds = chunks + 3 * k * k + 1, rounds + k
            else:
                chunks, rounds = chunks + self.input_groups * k + 1, rounds + self.input_groups + 4 * self.num_attention_heads // self.num_key_value_heads
                keys.append(chunks)
            chunks += k * (k if kind == "c" else self.mixed) + 1   # output projection
            chunks += 2 * self.blocks * k + k * (self.blocks + (l < self.q4_1_layers)) + 1
            rounds += self.blocks + 2 * (self.post_norms + k)
        head = up(self.vocab_size, 1024)
        return keys, chunks + head * k, head * k, rounds + self.head_rounds

    @property
    def first(self):                                               # chunks in front of the first keys
        return self.decode[0][0]

    @property
    def next(self):                                                # chunks between the last keys and the ones before, without Q4_1 weights
        return self.decode[0][-1] - self.decode[0][-2]

    @property
    def head_rounds(self):                                         # results of the output layer
        return 2 * up(self.vocab_size, 1024)

    @property
    def state_words(self):                                         # struct Core in decode.cc
        return (832 + 256 * self.sliding + 128 * self.post_norms) // 4

    @property
    def key_words(self):                                           # of 32 positions: 4 pieces with a sliding window, else 3
        return CHUNK // 2 * (4 if self.sliding else 3)

    @property
    def key_step(self):                                            # from the keys of a layer to those of the next one: with a window, they start at a page
        return 5120 if self.sliding else self.key_words

    # ---------------------------------------------------------------- the instruction streams
    def prompts(self):
        """prompt_graph.py: name, pieces for a pair of cores, result groups of a core"""
        k, g = self.groups, self.input_groups
        convolution, inputs, output, tap = k * (6 * k + 1), 2 * k * g, lambda columns: 2 * k * columns + 1, 2 * k * k + 1
        forward = 6 * k * self.blocks + 1
        layer = convolution + output(k) + forward                  # with a convolution. It returns the new states: k groups
        lead = len(self.layers) - len(self.layers.lstrip("c"))     # layers in front of the first attention
        rest = 8 + output(self.mixed) + forward                    # what is behind an attention
        behind = self.convolutions > 0                             # one layer with a convolution
        out = {"prompt_first": (8 + lead * layer + inputs, lead * k + g + k), "prompt_middle": (rest + behind * layer + inputs, behind * k + g + k)}
        if self.q4_1_layers:
            out["prompt_middle_shifted"] = rest + 2 * k + inputs, g + k
        if behind:
            out["prompt_last"] = rest + convolution, 2 * k
        out["follow_last"] = rest + behind * layer, behind * k + k
        out["follow_head"] = 8 + self.head_steps * inputs, self.head_steps * g + k
        if self.draft:
            for name, source in ("tap_middle", "prompt_middle"), ("tap_last", "prompt_last"), ("tap_follow_last", "follow_last"):
                out[name] = out[source][0] + tap, out[source][1] + k
            out |= DRAFT
        return out

    def prefills(self):
        """prefill_graph.py: name, kind, its numbers without the count of chunks"""
        k, output = self.groups, up(self.hidden_size, 1024)        # passes: 1,024 rows
        block = self.key_words
        if self.sliding:
            head, block = PREFILL_HEAD, self.num_key_value_heads * (len(self.layers) - self.convolutions) * self.key_step
        else:
            head = STRIDE * block
        if self.convolutions:
            yield "prefill_convolution", "product", up(3 * self.hidden_size, 1024), k
        yield "prefill_queries", "product", up(self.input_rows, 1024), k
        if self.convolutions:
            yield "prefill_output", "product", output, k
        yield "prefill_attention", "attention", output, self.num_key_value_heads, head, block
        yield "prefill_feed_forward", "feed_forward", self.blocks, k, output

    def streams(self, model):
        """graph, name of the stream, xclbin or None, arguments of the graph. model: the name of the configuration"""
        yield "decode_graph", "decode", "decode", model, "head"
        yield "decode_graph", "decode_no_head", None, model, "no_head"
        for i, (name, numbers) in enumerate(self.prompts().items()):
            yield "prompt_graph", name, None if i else "prompt", *numbers
        for chunks in 1, 2:
            for i, (name, kind, *numbers) in enumerate(self.prefills()):
                yield ("prefill_graph", name + "2" * (chunks == 2), None if i or chunks == 2 else "prefill", kind, chunks, *numbers,
                       *(PREFILL_KEYS[:chunks] if kind == "attention" else ()))

    def header(self, model):
        """config.h for the kernels and the engine"""
        keys, chunks, head, rounds = self.decode
        shapes = {"decode": (chunks, chunks, rounds), "decode_no_head": (chunks, chunks - head, rounds - self.head_rounds)}
        shapes |= {name: (pieces, pieces, results) for name, (pieces, results) in self.prompts().items()}
        table = ", ".join("{{\"{}\", {}, {}, {}}}".format(name, *shapes[name]) if name in shapes else "{}" for name in NAMES)
        yes = lambda v: "true" if v else "false"
        return f"""// configs/{model}.toml, written by build.py
#pragma once
constexpr const char *kArchitecture = "{self.architecture}";
constexpr char kKinds[] = "{self.layers}";
constexpr int kLayers = {len(self.layers)}, kDim = {self.hidden_size}, kFfn = {self.intermediate_size}, kHeads = {self.num_attention_heads}, kKv = {self.num_key_value_heads}, kHead = {self.head_dim}, kVocab = {self.vocab_size};
constexpr float kEps = {self.norm_eps!r}f;
constexpr int kConvolutions = {self.convolutions}, kConv = {self.conv_L_cache}, kWindow = {self.sliding_window};
constexpr bool kSlides = {yes(self.sliding)}, kPostNorms = {yes(self.post_norms)}, kGates = {yes(self.gates)}, kDrafts = {yes(self.draft)}, kFirstApart = {yes(self.first_token_apart)};
constexpr double kTheta[2] = {{{self.rope_theta!r}, {self.sliding_rope_theta or self.rope_theta!r}}};
constexpr int kRotated = {int(self.head_dim / 2 * self.partial_rotary_factor)}, kShifted = {self.q4_1_layers};
constexpr int kControl = {self.control_tokens[0]}, kControls = {self.control_tokens[1]};
constexpr int kFirstPart = {self.first}, kNextPart = {self.next};
#define SMALL_CODE {int(self.small_code)}
#define FIRST_APART {int(self.first_token_apart)}
#define SHAPES {table}
"""


def read(model):
    with (CONFIGS / f"{model}.toml").open("rb") as f:
        config = tomllib.load(f)
    if config["model"]["architecture"] == "qwen35":
        return qwen35_shape.Shape(**config["model"])
    return Shape(**config["model"], draft="draft" in config["files"])
