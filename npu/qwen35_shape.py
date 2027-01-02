"""The program for Qwen3.5-4B: what the cores do and in which order their streams come. config.h for the kernels and the engine, and the numbers for the graphs.

A layer has either a Gated DeltaNet (d) or attention to all tokens (f), then a feed-forward block. The program of a core is a list of phases,
struct Entry in qwen35/layout.h: how many chunks it takes from its stream, what it exchanges with the core of the other token, and how many blocks it
sends. The first chunks of a run have the list. Cores 0 to 7 (role 0) also compute the DeltaNets, cores 8 to 15 (role 1) the attention."""
from dataclasses import dataclass

W, POSITIONS = 2304, 4096                                          # words of a chunk, the longest context
GROUPS, BLOCKS = 5, 18                                             # hidden_size / 512, intermediate_size / 512
IN_DELTA, IN_FULL = 24, 20                                         # rounds of 512 rows of the products in front of a DeltaNet, of the attention
OUT, DOWN, SHIFTED = 2, 2, 4                                       # 4-bit matrices whose sum is ssm_out (Q5_K), ffn_down of the first SHIFTED layers (Q4_1)
STATE = 18                                                         # chunks of a key head: qwen35/layout.h
HEAD = 243                                                         # rounds of 1,024 rows of the output layer
WORDS, STACK = (8128, 8928), 3072                                  # the data of a core by its role, bytes of its stack
MARK = 102                                                         # stands for the number of pieces of the keys in the instructions
OPS = "init in_delta in_full rates unit_a unit_b mixed tail keys totals attended residual forward logits".split()
ALIGN = 512 * 1024 // 4                                            # streams start at multiples of 512 KB
# Instruction streams of prefill: name, arguments of qwen35/prefill_graph.py. The engine knows the names
PREFILL = dict(in_delta="product 24 5 1", in_attention="product 20 5 1", delta0="delta 0", delta1="delta 1", delta2="delta 2", attention="attention",
               out_delta="product 5 8 2", out_attention="product 5 8 1", feed_forward_sum="feed_forward 2", feed_forward="feed_forward 1", guess_in="product 5 10 1", guess_keys="product 4 5 1")


# ---------------------------------------------------------------- the phases
def entry(op, repeat=1, arg=0, chunks=0, links=0, states=0, leaves=0, blocks=0, after=0, first=None):
    """first: chunks behind the blocks in the first period of four layers"""
    return OPS.index(op), arg, repeat, chunks, links, states, leaves, blocks, after, after if first is None else first, 0, 0


def end():
    """The residual, the feed-forward block, the residual"""
    return [entry("residual", chunks=1, blocks=GROUPS + 1), entry("forward", BLOCKS, chunks=2 * GROUPS, blocks=1, after=GROUPS, first=GROUPS * DOWN),
            entry("residual", arg=1, blocks=GROUPS + 1)]


def delta(role):
    unit = [e for i in (0, 1) for e in (entry("unit_a", arg=i, chunks=1, links=16), entry("unit_b", arg=i, chunks=1, states=16, links=13, leaves=3))]
    return [entry("in_delta", IN_DELTA, chunks=GROUPS, blocks=1), *([] if role else [entry("rates", chunks=GROUPS), *unit]),
            entry("mixed", 8, blocks=2, after=GROUPS * OUT), *end()]


def attention(role):
    return [entry("in_full", IN_FULL, chunks=GROUPS, blocks=1), *([entry("tail", chunks=1, links=16), entry("keys")] if role else []),
            entry("totals", blocks=1), entry("attended", 8, blocks=4, after=GROUPS), *end()]


def script(role, head):
    """The phases of a period of four layers, which repeat, then the output layer and the start of the next run"""
    return delta(role) * 3 + attention(role) + logits() * head + [entry("init", chunks=2)]


def guess_script(role):
    """The layer that guesses the next token (MTP): one more layer with attention, and the output layer of the model"""
    return attention(role) + logits() + [entry("init", chunks=2)]


logits = lambda: [entry("logits", HEAD, chunks=GROUPS, blocks=2)]


# ---------------------------------------------------------------- the streams
def stream(role, periods, head):
    """(what, layer, chunks) in the order of a stream. The keys have 0 chunks: they come from another buffer"""
    s = [("init", 0, 2)]
    for l in range(periods * 4):
        d = l % 4 < 3
        s.append(("in", l, GROUPS * (IN_DELTA if d else IN_FULL)))
        if role == 0 and d:
            s += [("rates", l, GROUPS), ("state", l, 2 * STATE)]
        if role and not d:
            s += [("tail", l, 1), ("keys", l, 0)]
        s += [("out", l, 8 * GROUPS * (OUT if d else 1)), ("norms", l, 1), ("ffn", l, BLOCKS * GROUPS * (2 + (DOWN if l < SHIFTED else 1)))]
    return s + [("head", 0, GROUPS * HEAD)] * head


def places(role, periods, head, what):
    """The chunk numbers where the parts of this kind start, and where the stream ends"""
    at, out = 0, []
    for kind, layer, n in stream(role, periods, head):
        if kind == what:
            out.append(at)
        at += n
    return out, at


def rounds(periods, head):
    """Results of a token: every round has a block of each core"""
    residuals = 2 * (GROUPS + 1) + BLOCKS
    return periods * (3 * (IN_DELTA + 16 + residuals) + IN_FULL + 1 + 32 + residuals) + 2 * HEAD * head


GUESS_ROUNDS = IN_FULL + 1 + 32 + 2 * (GROUPS + 1) + BLOCKS + 2 * HEAD
GUESS_IN = GROUPS * IN_FULL                                        # chunks of its first products


def guess_at(role):
    """Its weights are behind those of the model: chunk number"""
    return places(role, 8, True, "init")[1]


def guess_layer(role):
    """Chunks behind its first products. Role 1: the keys come behind the first one"""
    return 8 * GROUPS + 1 + BLOCKS * GROUPS * 3 + role


def step(role):
    """Words from a stream to the next one, for all variants"""
    return -(-(guess_at(role) + 2 + GUESS_IN + guess_layer(role)) * W // ALIGN) * ALIGN


# ---------------------------------------------------------------- for build.py
@dataclass(frozen=True)
class Shape:
    """The table [model] of the configuration. The kernels have the numbers of Qwen3.5-4B only."""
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
    partial_rotary_factor: float
    q4_1_layers: int
    two_way: bool = False                                          # the attention of a token sees the whole text: for models that only read

    engine, small_code, packed = "qwen35", True, True              # source file in engine/. small_code, packed: see npu/shape.py
    decoder = (*(("qwen35/decode", f"decode{r}", f"-DROLE={r}", f"-DSTATE_WORDS={WORDS[r]}") for r in (0, 1)),)

    @property
    def kernels(self):
        return *(() if self.two_way else self.decoder), ("qwen35/prefill", "prefill")

    def __post_init__(self):
        object.__setattr__(self, "layers", self.layers.replace(" ", ""))
        have = {k: getattr(self, k) for k in self.__dataclass_fields__}
        want = dict(architecture="qwen35", layers="dddf" * 8, hidden_size=GROUPS * 512, intermediate_size=BLOCKS * 512, num_attention_heads=16, num_key_value_heads=4,
                    head_dim=256, vocab_size=248320, norm_eps=1e-6, rope_theta=1e7, partial_rotary_factor=0.25, q4_1_layers=SHIFTED)
        for name in want:
            if have[name] != want[name]:
                raise SystemExit(f"this model does not fit the engine: {name} has to be {want[name]}")

    def streams(self, model):
        """graph, name of the stream, xclbin or None, arguments of the graph"""
        if not self.two_way:
            yield "qwen35/decode_graph", "decode", "decode", "head"
            yield "qwen35/decode_graph", "decode_no_head", None, "no_head"
            yield "qwen35/decode_graph", "guess", None, "guess"
        for i, (name, arguments) in enumerate(PREFILL.items()):
            if self.two_way and name in ("delta1", "delta2", "guess_in", "guess_keys"):
                continue
            yield "qwen35/prefill_graph", f"prefill_{name}", None if i else "prefill", *arguments.split()

    def header(self, model):
        entries = lambda s: "{" + ", ".join("{" + ", ".join(map(str, e)) + "}" for e in s) + "}"
        tables = lambda f: ", ".join(entries(f(role)) for role in (0, 1))
        return f"""// configs/{model}.toml and npu/qwen35_shape.py, written by build.py
#pragma once
constexpr const char *kArchitecture = "{self.architecture}";
constexpr bool kTwoWay = {str(self.two_way).lower()};                                  // whether the attention of a token sees the whole text
constexpr int kLayers = {len(self.layers)}, kPeriods = {len(self.layers) // 4}, kDim = {self.hidden_size}, kFfn = {self.intermediate_size}, kVocab = {self.vocab_size};
constexpr int kHeads = {self.num_attention_heads}, kKv = {self.num_key_value_heads}, kHead = {self.head_dim}, kRotated = {int(self.head_dim / 2 * self.partial_rotary_factor)};
constexpr float kEps = {self.norm_eps!r}f;
constexpr double kTheta = {self.rope_theta!r};
constexpr int kPositions = {POSITIONS}, kShifted = {self.q4_1_layers}, kOutParts = {OUT}, kDownParts = {DOWN}, kStateChunks = {STATE};
constexpr int kIn[2] = {{{IN_DELTA}, {IN_FULL}}}, kHeadRounds = {HEAD}, kPiecesMark = {MARK};
constexpr int kRounds = {rounds(8, False)}, kGuessRounds = {GUESS_ROUNDS}, kPeriodRounds = {rounds(1, False)};  // of a token: kRounds without the output layer, kGuessRounds with it
constexpr int kGuessAt[2] = {{{guess_at(0)}, {guess_at(1)}}};       // chunks
constexpr long long kStep[2] = {{{step(0)}ll, {step(1)}ll}};  // words from a stream to the next one
enum {{ {", ".join("k" + "".join(p.title() for p in o.split("_")) for o in OPS)} }};
// Phases: [role]
#define SCRIPT {tables(lambda r: script(r, False))}
#define SCRIPT_HEAD {tables(lambda r: script(r, True))}
#define SCRIPT_GUESS {tables(guess_script)}
constexpr int kPeriod[2] = {{{len(delta(0)) * 3 + len(attention(0))}, {len(delta(1)) * 3 + len(attention(1))}}};  // phases of four layers
"""
