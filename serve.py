"""python serve.py [MODEL] [--port N] [--log FILE]: answers questions about text and pictures on the NPU, on 127.0.0.1.

MODEL: h2o, or pplx
h2o: H2O-Lightning-4B for its shim, h2o_lightning_shim.py: the routes of vLLM that the shim uses.
The shim asks every question of a request on its own, all at once. Those about the same pictures are read together: their common text once, then the questions.
A question for a box is a reading and a reply with four coordinates. Only these replies are served, always with temperature 0.
pplx: pplx-decider-flash-v1.2 with the requests and the responses of the package of the model. The pictures are data: URLs.
    POST /v1/decide: a request or a list of them. ?temperature=N: instead of that of the model
    POST /v1/logits: a list of requests -> the logits of the options of every question
--log: for h2o, a line of JSON for every answer"""
import argparse
from collections import OrderedDict
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
from pathlib import Path
import queue
import sys
import threading
import time
from urllib.parse import parse_qs, urlsplit

import numpy as np

from models import MODELS

sys.path.insert(1, str(Path(__file__).resolve().parent / "engine"))
from boxes import Box, Follow, key_of
from h2o import Language, Pictures, Prompts, log_softmax
import pplx
from vision import Viewer

NAME, CONTEXT = "h2oai/h2o-lightning-4b", 4096
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"                             # the answers that a question can have
GATHER, QUIET = .03, .004                                          # seconds: how long to wait for more questions, and for the next one


class Item:
    """A question. form: of the reply, or None for a reading"""
    def __init__(self, ids, pictures, form=None, most=1, opening=()):
        self.ids, self.pictures, self.form, self.most, self.opening = ids, pictures, form, most, opening
        self.digest = hashlib.sha256(np.asarray(ids, "<i8").tobytes()).hexdigest()
        self.key = self.digest, pictures.name
        self.ready, self.error, self.result = threading.Event(), None, None
        self.seconds = 0.0

    def finish(self, result=None, error=None):
        if not self.ready.is_set():
            self.result, self.error = result, error
            self.ready.set()


class Reader:
    def __init__(self, log=None):
        model = MODELS["h2o"]
        self.prompts = Prompts(model.local / "tokenizer.json")
        self.language = Language(self.prompts.pad, model.local / "model.gguf", model.build, CONTEXT)
        self.follow, self.forms = Follow(self.prompts.tokenizer), {}
        self.letters = {c: self.prompts.encode(c)[0] for c in LETTERS}
        self.done = OrderedDict()                                  # the last readings
        self.npu, self.lock, self.count = threading.Lock(), threading.Lock(), threading.Lock()
        self.view = Viewer(model.local / "vision.safetensors", model.build, self.npu)
        self.coming, self.queue = 0, queue.Queue()                 # coming: requests whose question is not in the queue yet
        self.log = open(log, "a", encoding="utf-8") if log else None
        self.stats = dict(reads=0, groups=0, read_seconds=0.0, replies=0, reply_tokens=0, reply_runs=0, reply_seconds=0.0)
        threading.Thread(target=self.work, daemon=True).start()

    def add(self, **numbers):
        for name, value in numbers.items():
            self.stats[name] += value

    def see(self, picture):
        """The rows of a picture"""
        with self.lock:
            return self.view(picture)

    def ask(self, body, **more):
        """Lets work() answer it. Returns the item"""
        with self.count:
            self.coming += 1
        try:
            item = self.item(body, more)
            self.queue.put(item)
        finally:
            with self.count:
                self.coming -= 1
        item.ready.wait()
        if item.error:
            raise item.error
        return item

    def tokens(self, body):
        """The tokens and the pictures of a request"""
        if "messages" not in body:
            prompt = body["prompt"]
            return self.prompts.encode(prompt) if isinstance(prompt, str) else [int(i) for i in prompt], []
        with self.lock:
            return self.prompts.chat(body["messages"], (body.get("mm_processor_kwargs") or {}).get("max_pixels"))

    def item(self, body, more):
        ids, pictures = self.tokens(body)
        if not ids or len(ids) + more.get("most", 1) > CONTEXT:
            raise ValueError(f"the context has {CONTEXT} tokens; the prompt has {len(ids)}")
        rows = [self.see(p) for p in pictures]
        name, grids = tuple(p[:3] for p in pictures), [(h // 32, w // 32) for _, w, h, _ in pictures]
        return Item(ids, Pictures(name, grids, np.concatenate(rows) if len(rows) > 1 else rows[0] if rows else None), **more)

    def work(self):
        while True:
            items, end = [self.queue.get()], time.perf_counter() + GATHER
            while time.perf_counter() < end:                       # what belongs together comes within a few ms
                try:
                    items.append(self.queue.get(timeout=QUIET))
                except queue.Empty:
                    if not self.coming:
                        break
            groups = {}
            for x in items:
                if not x.form:
                    groups.setdefault(x.pictures.name, {}).setdefault(x.key, []).append(x)
            for x in items:
                if x.form:
                    self.run(groups.pop(x.pictures.name, {}), x)
            for group in groups.values():
                self.run(group)

    def run(self, group, reply=None):
        """Readings about the same pictures, {key: items}, and a reply at the same time"""
        waiting = [x for xs in group.values() for x in xs] + ([reply] if reply else [])
        try:
            self.answer(group, reply, waiting[0].pictures)
        except Exception as e:
            logging.exception("reading")
            for x in waiting:
                x.finish(error=e)

    def answer(self, group, reply, pictures):
        begin, new = time.perf_counter(), [xs[0] for key, xs in group.items() if key not in self.done]

        def deliver(seconds):
            for key, xs in group.items():
                for x in xs:
                    x.seconds = seconds
                    x.finish(self.done[key])
            while len(self.done) > 64:
                self.done.popitem(last=False)

        def asking():
            out = yield from self.language.asking([x.ids for x in new], pictures)
            for x, row in zip(new, out):
                self.done[x.key] = row.copy()
            seconds = time.perf_counter() - begin
            self.add(reads=len(new), groups=1, read_seconds=seconds)
            deliver(seconds)

        def writing():
            out = yield from self.language.writing(reply.ids, pictures, reply.form, reply.most, reply.opening, self.follow)
            reply.seconds = time.perf_counter() - begin
            self.add(replies=1, reply_tokens=len(out), reply_runs=self.language.runs, reply_seconds=reply.seconds)
            reply.finish(out)

        if not new:
            deliver(0.0)
        with self.npu:
            self.language.together(*([asking] if new else []), *([writing] if reply else []))

    def write(self, item, **more):
        if self.log:
            line = dict(n=len(item.ids), ids_sha=item.digest, images=[[name, [w, h]] for name, w, h in item.pictures.name], **more, seconds=round(item.seconds, 4))
            with self.lock:
                self.log.write(json.dumps(line) + "\n")
                self.log.flush()

    def box(self, body):
        """A reply with coordinates, in the form of vLLM: the text without the token that ends it, the log-probabilities with it"""
        form = body.get("response_format") or {}
        key = key_of((form.get("json_schema") or {}).get("schema")) if form.get("type") == "json_schema" else None
        if key is None or "messages" not in body:
            raise ValueError("the replies served here are those with the schemas of the questions for a box")
        if float(body.get("temperature", 1)) != 0 or int(body.get("n", 1)) != 1 or body.get("stream"):
            raise ValueError("one reply with temperature 0, not streamed")
        if key not in self.forms:
            self.forms[key] = Box(key, self.prompts.tokenizer, self.language.vocabulary)
        item = self.ask(body, form=self.forms[key], most=int(body.get("max_tokens") or 32), opening=self.prompts.encode(f'{{"{key}": ['))
        many, steps = int(body.get("top_logprobs") or 0), []
        for token, ids, p in item.result:
            best = [dict(token=self.prompts.decode([int(ids[i])]), logprob=float(p[i])) for i in np.argsort(-p, kind="stable")[:many]]
            steps.append(dict(token=self.prompts.decode([token]), logprob=float(p.max()), top_logprobs=best))
        tokens = [token for token, *_ in item.result]
        self.write(item, token_ids=tokens, logprobs=[round(s["logprob"], 4) for s in steps])
        ended = tokens[-1] in Box.STOPS
        return self.completion(len(item.ids), len(tokens), self.prompts.decode(tokens[:-1] if ended else tokens), "stop" if ended else "length", steps if body.get("logprobs") else None)

    def reading(self, body):
        """The next token: the log-probabilities of the best ones, of those in logprob_token_ids, or of the letters in structured_outputs"""
        item = self.ask(body)
        choices, ids = (body.get("structured_outputs") or {}).get("choice"), body.get("logprob_token_ids")
        if choices and ids is None:
            if not all(c in self.letters for c in choices):
                raise ValueError("the choices have to be letters from A to Z")
            p = log_softmax(self.language.logits(item.result, [self.letters[c] for c in choices]))
            top = sorted((dict(token=c, logprob=float(v)) for c, v in zip(choices, p)), key=lambda t: -t["logprob"])
        else:
            p = log_softmax(self.language.logits(item.result))
            best = np.argsort(-p)[:max(1, int(body.get("top_logprobs") or 1))] if ids is None else ids
            top = [dict(token=self.prompts.decode([int(i)]) if ids is None else f"token_id:{i}", logprob=float(p[i])) for i in best]
        self.write(item, top=top)
        if "messages" not in body:
            return dict(choices=[dict(index=0, text="", logprobs=dict(top_logprobs=[{t["token"]: t["logprob"] for t in top}]), finish_reason="length")], usage=self.usage(len(item.ids), 1))
        best = max(top, key=lambda t: t["logprob"])
        return self.completion(len(item.ids), 1, best["token"], "length", [dict(best, top_logprobs=top)])

    @staticmethod
    def usage(prompt, reply):
        return dict(prompt_tokens=prompt, completion_tokens=reply, total_tokens=prompt + reply)

    def completion(self, prompt, reply, text, reason, steps):
        choice = dict(index=0, finish_reason=reason, message=dict(role="assistant", content=text), logprobs=None if steps is None else dict(content=steps))
        return dict(id="h2o", object="chat.completion", model=NAME, usage=self.usage(prompt, reply), choices=[choice])

    def handle(self, path, query, body):
        if path == "/health":
            return dict(status="ok")
        if path == "/stats":
            return dict(self.stats, image_seconds=self.view.seconds, image_npu_seconds=self.view.npu_seconds, recovered=self.language.recovered)
        if path.startswith("/v1/models"):
            return dict(object="list", data=[dict(id=NAME, object="model", max_model_len=131072)])  # what the shim expects
        if path == "/tokenize":
            ids = self.tokens(body)[0]
            return dict(tokens=ids, count=len(ids), max_model_len=131072)
        if path == "/detokenize":
            return dict(prompt=self.prompts.decode(body["tokens"]))
        if path in ("/v1/chat/completions", "/v1/completions"):
            return self.box(body) if body.get("response_format") or int(body.get("max_tokens", 1)) > 1 else self.reading(body)
        raise ValueError(f"there is no {path} here")


class Decisions:
    """The routes for pplx-decider-flash-v1.2"""
    def __init__(self, log=None):
        model = MODELS["pplx"]
        self.decider, self.lock = pplx.Decider(model.local, model.build), threading.Lock()

    def handle(self, path, query, body):
        if path == "/health":
            return dict(status="ok", model=MODELS["pplx"].name, max_length=pplx.CONTEXT)
        if path == "/v1/decide":
            with self.lock:
                return self.decider.decide(body, *query.get("temperature", [])[:1])
        if path == "/v1/logits":
            with self.lock:
                return self.decider.logits(body)
        raise ValueError(f"there is no {path} here")


class Handler(BaseHTTPRequestHandler):
    protocol_version, disable_nagle_algorithm, reader = "HTTP/1.1", True, None

    def log_message(self, *_):
        pass

    def do_GET(self):
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            url = urlsplit(self.path)
            status, out = 200, self.reader.handle(url.path, parse_qs(url.query), body)
        except (ValueError, KeyError) as e:
            status = getattr(e, "status", 400)
            out = dict(error=dict(type=type(e).__name__, message=f"missing: {e}" if isinstance(e, KeyError) else str(e), code=status))
        except Exception as e:
            logging.exception("request")
            status, out = 500, dict(error=dict(type=type(e).__name__, message=f"{type(e).__name__}: {e}", code=500))
        data = json.dumps(out).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    do_POST = do_GET


class Server(ThreadingHTTPServer):
    daemon_threads, request_queue_size = True, 64


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", nargs="?", choices=("h2o", "pplx"), default="h2o")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--log")
    args = p.parse_args()
    logging.basicConfig(format="%(asctime)s %(message)s")
    begin = time.perf_counter()
    Handler.reader = (Decisions if args.model == "pplx" else Reader)(args.log)
    with Server(("127.0.0.1", args.port), Handler) as server:
        print(f"ready after {time.perf_counter() - begin:.1f} s: http://127.0.0.1:{args.port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
