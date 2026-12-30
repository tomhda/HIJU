"""Steps with two tokens against single steps. Earlier calls must not change later results.

Usage: python check_two.py [MODEL]
MODEL: the name of a file in configs/. Otherwise LFM3-1.7B
A wrong second token must not change any bit of the logits. Behind a right one they can differ a little: the second token sees float32 keys and values
of the first one, a later token sees them in bfp16."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "engine"))
import numpy as np
from lfm3 import Drafts, Engine
from models import MODELS, choose

START, COUNT, LIMIT = (0, 240, 700), 40, 0.1  # 240: the sliding window of LFM3-1.7B fills up at 256. LIMIT: of the relative L2 error
rng = np.random.default_rng(1)
model = MODELS[choose(sys.argv[1:])]
engine = Engine(model.local / "model.gguf", context=1024, drafts=False, build=model.build)


class Guess(Drafts):
    def __init__(self, right):  # how many of the guesses are right
        super().__init__(engine.architecture)
        self.right = right

    def guess(self, tokens):
        return ids[len(tokens)] if len(tokens) < len(ids) and rng.random() < self.right else int(rng.integers(1000, 60000))


def run(start, drafts):
    engine.reset()
    engine.drafts, engine.steps, engine.accepted = drafts, 0, 0
    if start:
        engine.read(ids[:start])
    logits = [engine.step(i).copy() for i in ids[start:start + COUNT]]
    return logits + [engine.prompt(ids[start + COUNT:]).copy()]  # a prompt right after a guess


for start in START:
    ids = [1, *rng.integers(1000, 60000, start + COUNT + 40).tolist()]
    single, wrong, half = run(start, None), run(start, Guess(0)), run(start, Guess(0.5))
    equal = sum(np.array_equal(a.view(np.uint32), b.view(np.uint32)) for a, b in zip(single, wrong))
    error = max(float(np.linalg.norm(a - b) / np.linalg.norm(a)) for a, b in zip(single, half))
    print(f"position {start}: wrong guesses: {equal} of {len(single)} logits equal. Half of them right: {engine.steps} steps for {COUNT} tokens, largest error {error:.4f}", flush=True)
    if equal != len(single) or error > LIMIT:
        raise SystemExit("steps with two tokens differ")

engine.drafts = None
LENGTHS = 9, 132  # single tokens and batches; the prompt program with the attention on the NPU


def read_all():
    logits = []
    for n in LENGTHS:
        engine.reset()
        logits += [engine.read(ids[:n]).copy(), engine.step(ids[n]).copy()]
    return logits


want = read_all()
engine.reset()
engine.read(ids[300:700])  # longer than the next ones
engine.follow(ids[700], ids[701:732])
again = read_all()
engine.reset()
engine.step(ids[20])  # a step without a saved state before the next read
again += read_all()
engine.reset()
again += [engine.read(np.repeat(np.array(ids[:9], np.int32), 2)[::2]).copy(), engine.step(ids[9]).copy(), *want[2:]]  # an array with gaps
for wrong in (-1, engine.vocabulary, 2**40):
    try:
        engine.step(wrong)
        raise SystemExit(f"token {wrong} was accepted")
    except ValueError:
        pass
again += read_all()
if not all(np.array_equal(a, b) for a, b in zip(want * (len(again) // len(want)), again)):
    raise SystemExit("earlier calls change the result")
engine.drafts = Drafts(engine.architecture)
again = read_all() + read_all()  # now it knows the tokens, and the guesses are right
if max(float(np.linalg.norm(a - b) / np.linalg.norm(a)) for a, b in zip(want * 2, again)) > LIMIT:
    raise SystemExit("the guesses change the result")
print("earlier calls: no effect")
engine.close()
