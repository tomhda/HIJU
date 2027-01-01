"""The replies to questions for a box: {"bbox_2d": [x1, y1, x2, y2]} with integers from 0 to 1000, as JSON with spaces where they are allowed."""
SPACES, DIGITS = b" \t\n\r", b"0123456789"
KEYS = "bbox_2d", "box_2d"


def key_of(schema):
    """The key of a JSON schema for a box, or None"""
    numbers = dict(type="array", items=dict(type="integer", minimum=0, maximum=1000), minItems=4, maxItems=4)
    return next((k for k in KEYS if schema == dict(type="object", properties={k: numbers}, required=[k], additionalProperties=False)), None)


class Box:
    """The form of a reply. A state is (part, bytes of it so far); the parts are texts, or None for a number."""
    STOPS = 248044, 248046                                         # <|endoftext|>, <|im_end|>
    start = 0, b""

    def __init__(self, key, tokenizer, vocabulary):
        self.parts = [b"{", f'"{key}"'.encode(), b":", b"[", *[None, b","] * 3, None, b"]", b"}"]
        self.end = len(self.parts), b""
        plain = [*range(33, 127), *range(161, 173), *range(174, 256)]  # the bytes that stand for themselves in the vocabulary
        byte = {chr(b): b for b in plain} | {chr(256 + i): b for i, b in enumerate(b for b in range(256) if b not in plain)}
        special, used = set(tokenizer.get_added_tokens_decoder()), set(b"".join(p or b"" for p in self.parts) + DIGITS + SPACES)
        self.tokens = {i: bytes(byte[x] for x in text) for text, i in tokenizer.get_vocab().items()
                       if i < vocabulary and i not in special and text and all(byte.get(x) in used for x in text)}
        self.known = {}

    def feed(self, state, text):
        """The state behind some bytes, or None if they do not fit"""
        for byte in text:
            (part, done), byte = state, bytes([byte])
            if part == len(self.parts):
                return None
            if self.parts[part] is None and (done or byte not in SPACES):
                if byte in DIGITS:
                    if done == b"0" or int(done + byte) > 1000:
                        return None
                    state = part, done + byte
                    continue
                if not done:
                    return None
                part, done = part + 1, b""                         # the number is complete
            if not done and part and byte in SPACES:
                state = part, done
                continue
            want = self.parts[part]
            if want is None or byte != want[len(done):len(done) + 1]:
                return None
            state = (part, done + byte) if len(done) + 1 < len(want) else (part + 1, b"")
        return state

    def allowed(self, state):
        if state not in self.known:
            self.known[state] = list(self.STOPS) if state == self.end else sorted(i for i, text in self.tokens.items() if self.feed(state, text) is not None)
        return self.known[state]

    def next(self, state, token):
        return state if token in self.STOPS else self.feed(state, self.tokens[token])


class Follow:
    """The most likely next token of a reply like {"bbox_2d": [12, 345, 67, 890]}, where every digit is a token"""
    def __init__(self, tokenizer):
        self.digit = {str(d): tokenizer.token_to_id(str(d)) for d in range(10)}
        self.number = {v: k for k, v in self.digit.items()}
        self.comma, self.close, self.space = (tokenizer.encode(x, add_special_tokens=False).ids[0] for x in (",", "]}", " "))

    def __call__(self, tokens, opening=7):
        """opening: tokens in front of the first number"""
        last = tokens[-1]
        if last == self.comma:
            return self.space
        if last == self.close:
            return Box.STOPS[1]
        numbers = [""]
        for t in tokens[opening:]:
            if t in self.number:
                numbers[-1] += self.number[t]
            elif t == self.comma:
                numbers.append("")
        now, behind = numbers[-1], self.close if len(numbers) == 4 else self.comma
        before = numbers[-3] if len(numbers) >= 3 else ""          # the same edge on the other side
        if now == "100":
            return self.digit["0"]
        if len(now) >= 3:
            return behind
        if before.startswith(now) and len(before) > len(now):
            return self.digit[before[len(now)]]
        if len(now) == 2:
            return behind
        return self.digit["0" if now else "1"]
