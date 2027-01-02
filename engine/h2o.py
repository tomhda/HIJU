"""Python binding for engine.dll of H2O-Lightning-4B: questions behind a common text with pictures, and replies with coordinates."""
import base64
from collections import OrderedDict
import ctypes as c
import hashlib
import io
import math

import numpy as np
from PIL import Image
from tokenizers import Tokenizer

from lfm3 import ROOT, Session

DIM, UNIT = 2560, 32                                               # numbers of a token; pixels of an image token in a row
LONGEST = 88                                                       # tokens of a question: kLongest in qwen35_prefill.h
PAD = "<|image_pad|>"


def fitted(width, height, most, least=65536):
    """The size that the image processor of the model gives a picture: multiples of 32, `least` to `most` pixels"""
    near = [max(UNIT, round(n / UNIT) * UNIT) for n in (width, height)]
    if near[0] * near[1] > most:
        scale = math.sqrt(height * width / most)
        return tuple(max(UNIT, math.floor(n / scale / UNIT) * UNIT) for n in (width, height))
    if near[0] * near[1] < least:
        scale = math.sqrt(least / (height * width))
        return tuple(math.ceil(n * scale / UNIT) * UNIT for n in (width, height))
    return tuple(near)


class Prompts:
    """Messages with text and pictures -> tokens"""
    MOST = 16777216                                                # pixels of a picture, unless the request says it

    def __init__(self, tokenizer=ROOT / "local/h2o/tokenizer.json"):
        self.tokenizer = Tokenizer.from_file(str(tokenizer))
        self.pad = self.tokenizer.token_to_id(PAD)
        self.files = OrderedDict()                                 # the last pictures

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def decode(self, ids):
        return self.tokenizer.decode(list(ids), skip_special_tokens=False)

    def picture(self, url):
        """The picture in a data: URL and the SHA-256 of its file"""
        if url not in self.files:
            kind, _, data = url.partition(",")
            if not kind.startswith("data:") or not kind.endswith(";base64"):
                raise ValueError("a picture has to be a data: URL with base64")
            data = base64.b64decode(data)
            self.files[url] = Image.open(io.BytesIO(data)).convert("RGB"), hashlib.sha256(data).hexdigest()
            while len(self.files) > 4:
                self.files.popitem(last=False)
        return self.files[url]

    def chat(self, messages, most=None):
        """The tokens up to the start of the answer, and the pictures: [(SHA-256, width, height, image)]. most: pixels of a picture"""
        text, pictures = "", []
        for m in messages:
            text += f"<|im_start|>{m['role']}\n"
            for part in m["content"] if isinstance(m["content"], list) else [dict(type="text", text=m["content"])]:
                if part["type"] == "text":
                    text += part["text"]
                    continue
                image, digest = self.picture(part["image_url"]["url"])
                width, height = fitted(*image.size, most or self.MOST)
                pictures.append((digest, width, height, image))
                text += "<|vision_start|>" + PAD * (width * height // UNIT ** 2) + "<|vision_end|>"
            text += "<|im_end|>\n"
        return self.encode(text + "<|im_start|>assistant\n<think>\n\n</think>\n\n"), pictures


def places(ids, pad, grids):
    """The places of the tokens in time, height and width, and the row of a picture for each token, or -1. grids: (rows, columns) of the tokens of each picture"""
    ids = np.asarray(ids)
    at, picture = np.zeros((len(ids), 3), np.int32), np.full(len(ids), -1, np.int32)
    done = place = seen = 0
    for rows, columns in grids:
        first, n = done + int(np.argmax(ids[done:] == pad)), rows * columns
        if not (ids[first:first + n] == pad).all() or first + n > len(ids):
            raise ValueError("the tokens do not match the pictures")
        at[done:first] = (place + np.arange(first - done))[:, None]
        place += first - done
        k = np.arange(n)
        at[first:first + n] = np.stack([np.zeros(n, int), k // columns, k % columns], 1) + place
        picture[first:first + n] = seen + k
        seen, place, done = seen + n, place + max(rows, columns), first + n
    at[done:] = (place + np.arange(len(ids) - done))[:, None]
    return at, picture


class Ask(c.Structure):                                            # of qwen35.cpp
    _fields_ = [("slot", c.c_int), *((name, c.c_void_p) for name in ("ids", "at", "picture", "rows")), ("start", c.c_int), ("common", c.c_int),
                ("lengths", c.c_void_p), ("questions", c.c_int), ("places", c.c_void_p), ("count", c.c_int), ("out", c.c_void_p)]


class Pictures:
    """The pictures of a prompt. name: tells them from others. rows: [token][DIM] from the vision tower, one picture after the other"""
    def __init__(self, name=(), grids=(), rows=None):
        self.name, self.grids = name, grids
        self.rows = np.zeros((1, DIM), np.float32) if rows is None else np.ascontiguousarray(rows, np.float32)


class Job:
    """For Language.read(): prompts that share the first `common` tokens. Without questions, only those are read, from `start` on.
    out: the normalized residuals of the last tokens of the questions, then those of the tokens at `wanted`"""
    def __init__(self, slot, prompts, common, pictures, pad, start=0, wanted=(), questions=True):
        at, picture = zip(*(places(p, pad, pictures.grids) for p in prompts))
        join = lambda parts: np.ascontiguousarray(np.concatenate([parts[0][:common], *(p[common:] for p in parts if questions)]))
        lengths = np.array([len(p) - common for p in prompts if questions], np.int32)
        arrays = ids, at, picture, lengths, wanted = join(prompts), join(at), join(picture), lengths, np.asarray(wanted, np.int32)
        self.slot, self.name, self.text, self.arrays = slot, pictures.name, prompts[0][:common].copy(), (arrays, pictures)
        self.out = np.empty((len(lengths) + len(wanted), DIM), np.float32)
        data = lambda a: a.ctypes.data
        self.ask = Ask(slot, data(ids), data(at), data(picture), data(pictures.rows), start, common, data(lengths), len(lengths), data(wanted), len(wanted), data(self.out))


class Failed(RuntimeError):
    """The NPU: it has to be opened again"""


class Language(Session):
    """The language model. Use it from one thread at a time.

    asking() and writing() are generators that yield jobs; together() runs several of them and reads at the same time what they want to read."""
    SLOTS = 1, 2, 3                                                # for common texts that stay in memory. The decoder has 0

    def __init__(self, pad, model=ROOT / "local/h2o/model.gguf", build=ROOT / "build/h2o", context=4096, threads=8):
        """pad: the token that stands for a row of a picture"""
        super().__init__(build)
        d = self.dll
        d.lfm3_open_draft.restype = c.c_void_p
        d.lfm3_open_draft.argtypes = [c.c_char_p, c.c_char_p, c.c_int, c.c_int, c.c_char_p]
        d.hiju_ask.argtypes = [c.c_void_p, c.c_void_p, c.c_int]
        d.hiju_copy.argtypes = d.hiju_go_on.argtypes = [c.c_void_p, c.c_int, c.c_int]
        d.hiju_next.argtypes = [c.c_void_p, c.c_void_p, c.c_int, c.c_void_p]
        d.hiju_drop.argtypes = [c.c_void_p]
        d.hiju_logits.restype, d.hiju_logits.argtypes = None, [c.c_void_p, c.c_void_p, c.c_void_p, c.c_int, c.c_void_p]
        self.arguments = str(model).encode(), str(build).encode(), context, threads, b""
        self.pad, self.context = pad, context
        self.runs = 0                                              # of the decoder
        self._open()
        self.reset()

    def start(self):
        return self.dll.lfm3_open_draft(*self.arguments)

    def reset(self):
        self.kept = OrderedDict()                                  # slot: (name of the pictures, common text), the last used one at the end

    def _good(self, result):
        if result < 0:
            message = self.dll.lfm3_error().decode(errors="replace")
            raise (Failed if self._npu_error() else RuntimeError)(message)

    def _slot(self, name, fits):
        """The slot with a common text about these pictures that fits, or a free one and None"""
        for slot, (pictures, text) in reversed(self.kept.items()):
            if pictures == name and fits(text):
                self.kept.move_to_end(slot)
                return slot, text
        slot = next((s for s in self.SLOTS if s not in self.kept), None) or next(iter(self.kept))
        self.kept.pop(slot, None)
        self.kept[slot] = object(), ()                             # taken
        return slot, None

    def read(self, *jobs):
        """Read jobs for different slots at the same time"""
        jobs = sorted(jobs, key=lambda j: j.slot == 0)
        for j in jobs:
            self.kept.pop(j.slot, None)
        self._good(self.dll.hiju_ask(self.handle, (Ask * len(jobs))(*(j.ask for j in jobs)), len(jobs)))
        for j in jobs:
            if j.slot:
                self.kept[j.slot] = j.name, j.text

    def together(self, *plans):
        """plans: functions that start asking() or writing(). Returns their results. After an NPU error, those without a result start again."""
        results = {}
        for attempt in range(3):
            try:
                if attempt:
                    self.recovered += 1
                    self.close()
                    self._open()
                    self.reset()
                self._together({i: plan() for i, plan in enumerate(plans) if i not in results}, results)
                return [results[i] for i in range(len(plans))]
            except Failed as e:
                self.failure = str(e)
        raise RuntimeError(self.failure)

    def _together(self, plans, results):
        jobs = {}

        def go_on(i):
            try:
                jobs[i] = next(plans[i])
            except StopIteration as e:
                results[i] = e.value

        for i in plans:
            go_on(i)
        while jobs:
            now = dict(jobs)
            jobs.clear()
            self.read(*now.values())
            for i in sorted(now, key=lambda i: now[i].slot == 0):  # a reply takes longer
                go_on(i)

    def asking(self, prompts, pictures):
        """prompts: lists of tokens that begin with the same text, about the same pictures. Returns [prompt][DIM], for logits().
        The common text stays in memory: the next prompts that begin with it start behind it."""
        prompts = [np.asarray(p, np.int32) for p in prompts]
        shortest = min(map(len, prompts))
        first = prompts[0][:shortest]
        slot, text = self._slot(pictures.name, lambda t: all(len(t) < len(p) <= len(t) + LONGEST and (p[:len(t)] == t).all() for p in prompts))
        common = shortest - 1 if text is None else len(text)
        if text is None:
            for p in prompts[1:]:
                other = np.flatnonzero(p[:shortest] != first)
                common = min(common, int(other[0])) if len(other) else common
            if len(prompts) == 1 and pictures.grids:               # the next question may be about the same picture
                common = min(common, max(shortest - int(np.argmax(first[::-1] == self.pad)) + 1, shortest - LONGEST))
        if max(map(len, prompts)) - common > LONGEST:              # one after the other
            out = []
            for p in prompts:
                out.append((yield from self.asking([p], pictures)))
            return np.concatenate(out)
        job = Job(slot, prompts, common, pictures, self.pad, 0 if text is None else common)
        yield job
        return job.out

    def whole(self, prompt, pictures, wanted):
        """For attention in two directions: reads a prompt as a whole. Returns the normalized residuals of the tokens at `wanted`, [place][DIM]"""
        def plan():
            job = Job(self.SLOTS[0], [np.asarray(prompt, np.int32)], len(prompt), pictures, self.pad, 0, wanted, False)
            yield job
            return job.out
        out, = self.together(plan)
        if not np.isfinite(out).all():
            raise RuntimeError("the residuals are not finite")
        return out

    def writing(self, prompt, pictures, form, most=32, opening=(), follow=None):
        """The reply to a prompt that `form` allows (see boxes.py), always with the best token: [(token, tokens that were allowed, their log-probabilities)].
        opening: tokens that the reply most likely starts with. They are read with the prompt.
        follow(tokens): the most likely next token. It is read with the last one, in the same time."""
        prompt = np.asarray(prompt, np.int32)
        n, slot, self.runs = len(prompt), None, 0
        cut = (n - int(np.argmax(prompt[::-1] == self.pad)) + 1) // 8 * 8 if pictures.grids else 0  # the common text ends behind the pictures
        if cut:
            slot, text = self._slot(pictures.name, lambda t: 0 < len(t) < n and len(t) % 8 == 0 and (prompt[:len(t)] == t).all())
            if text is None:
                yield Job(slot, [prompt], cut, pictures, self.pad, questions=False)
            cut = len(self.kept[slot][1])
        opening = list(opening)
        while True:
            if cut:
                self._good(self.dll.hiju_copy(self.handle, slot, 0))
            whole = np.concatenate([prompt, np.array(opening, np.int32)])
            job = Job(0, [whole], len(whole), pictures, self.pad, cut, range(n - 1, len(whole)), False)
            yield job
            reply = Reply(self, form)
            right = next((i for i, row in enumerate(job.out[:-1]) if reply.choose(row) != opening[i]), None)
            if right is None:
                break
            opening = opening[:right]                              # once more: the reply starts differently
        token, rows = reply.choose(job.out[-1]), np.empty((2, DIM), np.float32)
        self._good(self.dll.hiju_go_on(self.handle, len(whole), int(places(whole, self.pad, pictures.grids)[0][-1, 0]) + 1))
        while token not in form.STOPS and len(reply.out) < most:
            guess = follow([step[0] for step in reply.out]) if follow and len(reply.out) + 1 < most else None
            tokens = np.array([token] if guess is None else [token, guess], np.int32)
            self._good(self.dll.hiju_next(self.handle, tokens.ctypes.data, len(tokens), rows.ctypes.data))
            self.runs += 1
            token = reply.choose(rows[0])
            if guess is not None and token == guess and token not in form.STOPS:
                token = reply.choose(rows[1])
            elif guess is not None:
                self._good(self.dll.hiju_drop(self.handle))
        return reply.out

    def logits(self, row, ids=None):
        """The logits of the tokens `ids`, or of all. row: from asking()"""
        ids = None if ids is None else np.ascontiguousarray(ids, np.int32)
        out = np.empty(self.vocabulary if ids is None else len(ids), np.float32)
        self.dll.hiju_logits(self.handle, row.ctypes.data, None if ids is None else ids.ctypes.data, len(out), out.ctypes.data)
        return out


class Reply:
    """The tokens so far: [(token, tokens that were allowed, their log-probabilities)]"""
    def __init__(self, language, form):
        self.language, self.form, self.state, self.out = language, form, form.start, []

    def choose(self, row):
        """The best token that the form allows"""
        ids = np.array(self.form.allowed(self.state), np.int32)
        p = log_softmax(self.language.logits(row, ids))
        if not np.isfinite(p).all():
            raise RuntimeError("the logits are not finite")
        token = int(ids[p.argmax()])
        self.out.append((token, ids, p))
        self.state = self.form.next(self.state, token)
        return token


def log_softmax(x):
    x = x.astype(np.float64)
    return x - np.logaddexp.reduce(x)
