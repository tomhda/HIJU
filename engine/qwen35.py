"""Python binding for engine.dll of Qwen3.5-4B."""
import ctypes as c
from pathlib import Path
import numpy as np
from lfm3 import ROOT, Session, token_ids


class Engine(Session):
    """One conversation. Use it from one thread at a time."""
    FEW = 8  # so many tokens take less time one or two at a time than in the program for prompts
    UNIT = 256  # tokens that this program reads at once

    def __init__(self, model=ROOT / "local/qwen3.5/model.gguf", guess=ROOT / "local/qwen3.5/guess.gguf", context=4096, threads=8, build=ROOT / "build/qwen3.5"):
        """guess: the layer of the model that guesses the next token, or None. build: the folder with the NPU kernels and engine.dll of this model"""
        super().__init__(build)
        d = self.dll
        d.lfm3_open_draft.restype = c.c_void_p
        d.lfm3_open_draft.argtypes = [c.c_char_p, c.c_char_p, c.c_int, c.c_int, c.c_char_p]
        d.lfm3_prompt_before.argtypes = [c.c_void_p, c.c_void_p, c.c_int, c.c_int]
        d.lfm3_follow.argtypes = [c.c_void_p, c.c_void_p, c.c_int, c.c_void_p, c.c_void_p, c.c_int, c.c_void_p, c.c_int, c.c_int, *[c.c_float] * 4, c.c_void_p]
        d.lfm3_guess.argtypes = [c.c_void_p, c.c_int]
        d.lfm3_restore.argtypes = d.lfm3_saved.argtypes = [c.c_void_p]
        self.arguments = str(model).encode(), str(build).encode(), context, threads, str(guess or "").encode()
        self.context, self.logits = context, np.empty(self.vocabulary, np.float32)
        self.steps = 0  # runs of follow()
        self._open()
        self.reset()

    def start(self):
        return self.dll.lfm3_open_draft(*self.arguments)

    def reset(self):
        self.dll.lfm3_reset(self.handle)
        self.tokens, self.reused = [], 0  # what the context holds, see read()

    def read(self, tokens, loose=0):
        """Make `tokens` the whole context and return the logits of the last one.

        A beginning that the context already holds is not read again. If the context continues differently, it goes back to where the
        program for prompts has stopped, or to the start.
        loose: so many tokens at the end will not be there in the next call. In a long context, the program for prompts stops in front of them."""
        tokens = token_ids(tokens, self.vocabulary).tolist()
        if len(tokens) > self.context:
            raise ValueError(f"the context has room for {self.context} tokens")
        same, most = 0, min(len(self.tokens), len(tokens) - 1)
        while same < most and self.tokens[same] == tokens[same]:
            same += 1
        if same < len(self.tokens) or len(tokens) - same > self.FEW:
            saved = self.dll.lfm3_saved(self.handle)
            if 0 < saved <= same:
                self.dll.lfm3_restore(self.handle)
                del self.tokens[saved:]
            else:
                self.reset()
        self.reused = at = len(self.tokens)
        if len(tokens) - at > self.FEW:
            # The last tokens take the other program: it computes the logits.
            end = len(tokens) - max(2, loose if len(tokens) > self.UNIT else 0)
            ids = np.asarray(tokens[at:end], np.int32)
            self._run(lambda: self.dll.lfm3_prompt_before(self.handle, ids.ctypes.data, len(ids), tokens[end]), self.tokens)
            self.tokens, at = tokens[:end], end
        return self.step(tokens[at:])

    def step(self, tokens):
        """Append a token or several and return the logits of the last one. They stay valid until the next step."""
        ids = token_ids(np.atleast_1d(tokens), self.vocabulary)
        self._run(lambda: self.dll.lfm3_step(self.handle, ids.ctypes.data, len(ids), self.logits.ctypes.data), self.tokens)
        self.tokens += ids.tolist()
        return self.logits

    def follow(self, token, guesses=(), seen=(), banned=(), temperature=0.0, top_k=20, penalty=1.0, rng=None, top_p=1.0, presence=0.0):
        """Append `token` and the guess if it turns out right. Returns the tokens behind `token`: the right guess and one more, which is
        not in the context yet. At most one guess.

        Every token is drawn from the logits behind the ones before it.
        seen: the tokens for the penalties: penalty divides their logits (or multiplies negative ones), presence is subtracted from them.
        The guess counts as seen from its place on. banned: tokens that must not come"""
        ids = token_ids([token, *guesses], self.vocabulary)
        seen, banned = (np.fromiter(v, np.int32) for v in (seen, banned))
        out, numbers = np.empty(2, np.int32), (rng or np.random.default_rng()).random(2)
        right = self._run(lambda: self.dll.lfm3_follow(self.handle, ids.ctypes.data, len(ids), out.ctypes.data, seen.ctypes.data, len(seen), banned.ctypes.data, len(banned),
                                                       top_k, temperature, penalty, top_p, presence, numbers.ctypes.data), self.tokens)
        self.steps += 1
        self.tokens += ids[:right + 1].tolist()
        return out[:right + 1].tolist()

    def guesses(self, token, most=1, banned=()):
        """The guess for the token behind `token`, which is not in the context yet, as a list for follow(). It can be empty."""
        if most < 1 or len(self.tokens) + 2 > self.context:
            return []
        guess = self._run(lambda: self.dll.lfm3_guess(self.handle, int(token)), self.tokens) - 1
        return [] if guess < 0 or guess in banned else [guess]
