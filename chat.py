"""Chat with a model on the NPU engine."""
import argparse, ctypes, os, signal, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "engine"))
import numpy as np
from tokenizers import Tokenizer
import lfm3, qwen35
from lfm3 import PREDICT, Copies
from models import DEFAULT, MODELS

GRAY, NORMAL = ("\x1b[90m", "\x1b[0m") if sys.stdout.isatty() else ("", "")
if GRAY:
    os.system("")  # makes the Windows console accept the color codes


JAPANESE = ctypes.windll.kernel32.GetUserDefaultUILanguage() & 0x3FF == 0x11  # the display language of Windows
say = lambda english, japanese: print(japanese if JAPANESE else english)


def sample(logits, seen, banned, rng, temperature, top_k, penalty, top_p, presence=0.0):
    y = logits.copy()
    ids = np.fromiter(seen, int)
    y[ids] -= presence
    y[ids] = np.where(y[ids] > 0, y[ids] / penalty, y[ids] * penalty)
    y[banned] = -np.inf
    if temperature == 0:
        return int(y.argmax())
    top = np.argpartition(y, -top_k)[-top_k:]
    p = np.exp((y[top] - y[top].max()) / temperature)
    if top_p < 1:  # the most likely tokens that reach top_p together
        order = np.argsort(-p)
        order = order[:np.searchsorted(np.cumsum(p[order]), top_p * p.sum()) + 1]
        top, p = top[order], p[order]
    return int(rng.choice(top, p=p / p.sum()))


class Chat:
    RIGHT = 2.6  # how many guesses of the draft model are right on average

    def __init__(self, engine, tok, model, args):
        self.engine, self.tok, self.model, self.args = engine, tok, model, args
        how = model.direct if args.no_think else model.usual
        temperature = how.temperature if args.temperature is None else args.temperature
        self.sampling = dict(temperature=temperature, top_k=how.top_k, penalty=how.penalty, top_p=how.top_p) | ({"presence": how.presence} if how.presence else {})
        self.rng = np.random.default_rng(args.seed)
        self.copies = None if model.guess else Copies(engine.architecture)
        self.usual = self.RIGHT  # how many guesses of the draft model were right lately
        self.turns = []  # the tokens of each question with its answer

    def encode(self, text):
        return self.tok.encode(text, add_special_tokens=False).ids

    def predict(self, count):
        """Is the draft model worth its time with `count` tokens in the context?"""
        return bool(self.engine.draft_model) and self.usual + 1 > PREDICT(count)

    def answer(self, y, ids, limit, thinking):
        """The tokens behind `ids`, at most `limit`, without the end token. y: the logits behind `ids`"""
        model, how, count = self.model, self.sampling, 0
        seen = set() if "presence" in how else set(ids)
        special = (*model.stops, model.think, model.end_think)
        banned = lambda: [model.think] if thinking else [model.think, model.end_think]
        new = [sample(y, seen, banned(), self.rng, **how)]
        draft = not model.guess and not self.engine.stepped
        while True:
            for token in new:
                if token in model.stops:
                    return
                yield token
                count += 1
                seen.add(token)
                thinking = thinking and token != model.end_think
            if count >= limit:
                return
            if model.guess:
                guesses = self.engine.guesses(token, limit - count - 1, special)
                new = self.engine.follow(token, guesses, seen, banned(), rng=self.rng, **how)
                continue
            # The context has all tokens but the last one. Text that repeats an earlier part comes many tokens at a time.
            guesses = self.copies.draft(self.engine.tokens + [token], limit - count - 1)
            ends = [i for i, t in enumerate(guesses) if t in special]  # the banned tokens change here
            guesses = guesses[:ends[0]] if ends else guesses
            draft = draft and self.predict(len(self.engine.tokens))  # not again in this answer: guesses() does not work behind step()
            if len(guesses) > 1 and (not draft or self.copies.right[self.copies.kind] >= self.usual):
                new = self.engine.follow(token, guesses, seen, banned(), rng=self.rng, **how)
                self.copies.check(len(new) - 1)
            elif draft:
                guesses, parents = self.engine.guesses(token, min(15, limit - count - 1), special)
                new = self.engine.follow(token, guesses, seen, banned(), rng=self.rng, parents=parents, **how)
                self.usual += (len(new) - 1 - self.usual) / 32
            else:
                new = [sample(self.engine.step(token), seen, banned(), self.rng, **how)]

    def ask(self, question):
        args, model = self.args, self.model
        start = self.encode(model.start)
        user = self.encode(f"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n")
        think = self.encode(model.answering if args.no_think else model.thinking)
        free = args.context - len(start + user + think)
        reserve = lambda part: min(args.max_tokens or args.context, args.context // part)  # tokens to keep for the answer
        room = free - reserve(4)
        if room < 0:
            say(f"[The question is too long. Shorten it by at least {-room} tokens]", f"[質問が長すぎます。{-room} トークン以上短くしてください]")
            return
        dropped, room = 0, free - reserve(4 if args.no_think else 2)
        while self.turns and sum(map(len, self.turns)) > room:
            del self.turns[0]
            dropped += 1
        ids = start + sum(self.turns, []) + user + think
        if dropped:
            say(f"[The conversation is too long. Removed the {dropped} oldest questions and answers]", f"[長くなったため、古いやり取りを {dropped} 件外しました]")

        self.usual = (self.usual + self.RIGHT) / 2  # the next answer can be of another kind
        begin = time.perf_counter()
        # The next question comes without the start of this answer.
        y = self.engine.read(ids, loose=len(think)) if model.guess else self.engine.read(ids, self.predict(len(ids)))
        ready, count, part, thinking = time.perf_counter(), 0, [], not args.no_think
        shown = ""
        limit = min(args.max_tokens or args.context, args.context - len(ids))
        stopped, ended = [], True
        previous = signal.signal(signal.SIGINT, lambda *_: stopped.append(True))  # Ctrl+C ends the answer, not the program
        print(GRAY if thinking else "", end="")
        for token in self.answer(y, ids, limit, thinking):
            count += 1
            if token == model.end_think:
                print(NORMAL, end="\n\n", flush=True)
                part, shown, thinking = [], "", False
            else:
                part.append(token)
                text = self.tok.decode(part, skip_special_tokens=False).lstrip("\n")
                if not text.endswith("\ufffd"):  # wait for the rest of a multi-token character
                    print(text[len(shown):], end="", flush=True)
                    shown = text
            if stopped:
                break
        else:
            ended = count < limit
        done = time.perf_counter()
        signal.signal(signal.SIGINT, previous)
        # Earlier answers stay in the context without their thoughts, as in the chat template of the model.
        if not args.no_think:
            part = [] if thinking else self.encode(self.tok.decode(part, skip_special_tokens=False).strip())
        self.turns.append(user + self.encode(model.past) + part + self.encode("<|im_end|>\n"))
        print(NORMAL)
        if stopped:
            say("[Stopped]", "[停止しました]")
        elif not ended:
            say(f"[The answer reached the limit of {limit} tokens]", f"[上限の {limit} トークンに達したため、途中で終わりました]")
        speed = count / (done - ready)
        say(f"[prompt: {len(ids)} tokens ({self.engine.reused} already in the context), {ready - begin:.2f} s; answer: {count} tokens, {speed:.1f} tok/s]",
            f"[入力 {len(ids)} トークン（{self.engine.reused} トークンは前回の続き）、{ready - begin:.2f} 秒。生成 {count} トークン、{speed:.1f} tok/s]")


def main():
    usual = ", ".join(f"{m.usual.temperature:g} for {m.name}" + (f" or {m.direct.temperature:g} with --no-think" if m.direct != m.usual else "") for m in MODELS.values())
    p = argparse.ArgumentParser()
    p.add_argument("question", nargs="*")
    p.add_argument("--model", choices=MODELS, default=DEFAULT)
    p.add_argument("--no-think", action="store_true")
    p.add_argument("--max-tokens", type=int, help="default: until the context is full")
    p.add_argument("--context", type=int, default=4096)
    p.add_argument("--temperature", type=float, help=f"default: {usual}. 0: always the most likely token")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--draft", action="store_true", help="LFM3-1.7B only: guess with the draft model DFlash2. Faster, needs more memory")
    args = p.parse_args()
    model = MODELS[args.model]
    if args.draft and not model.draft:
        p.error("--draft is for LFM3-1.7B only")
    draft = model.local / "draft.gguf" if args.draft else None
    option = "" if args.model == DEFAULT else f" {args.model}"
    for path in model.local / "model.gguf", model.local / "tokenizer.json", model.build / "engine.dll", *([draft] if draft else []), *([model.local / "guess.gguf"] if model.guess else []):
        if not path.is_file():
            raise SystemExit(f"{path.relative_to(ROOT).as_posix()} is missing: python download.py{' --draft' if path == draft else option}")
    if model.guess:
        engine = qwen35.Engine(model.local / "model.gguf", model.local / "guess.gguf", args.context, build=model.build)
    else:
        engine = lfm3.Engine(model.local / "model.gguf", context=args.context, draft_model=draft, build=model.build)
    chat = Chat(engine, Tokenizer.from_file(str(model.local / "tokenizer.json")), model, args)
    if args.question:
        chat.ask(" ".join(args.question))
    else:
        say("An empty line ends the program, /new starts a new conversation, Ctrl+C stops an answer.", "空行で終了、/new で新しい会話、Ctrl+C で回答を止めます。")
        while True:
            print("\n> ", end="", flush=True)
            try:
                question = sys.stdin.readline().strip()
            except KeyboardInterrupt:
                break
            if not question:
                break
            if question == "/new":
                chat.turns = []
            else:
                chat.ask(question)
    engine.close()


if __name__ == "__main__":
    main()
