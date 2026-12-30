"""Compare the NPU engine with the official transformers layers (float32, same weights) at every position.

Usage: python check_model.py [qwen3]
qwen3: Qwen3-1.7B. Otherwise LFM3-1.7B

The errors are those of all logits and of the 50 largest ones.
The prompts are read once token by token and once in batches. The batches start with a detour from which the engine goes back.
The answers also go through follow() as guesses, up to 32 tokens at a time: the token it draws at every position is compared.
A context of 4,000 tokens is read 100 tokens at a time and compared after each part and for 40 generated tokens."""
import gc, json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "engine"))
import gguf
import numpy as np
import torch
from tokenizers import Tokenizer
from lfm3 import Engine
from models import MODELS

EVERY, CONTEXT, PART, TOP = 8, 4000, 100, 50
NAME = "qwen3" if "qwen3" in sys.argv[1:] else "lfm3"
MODEL = MODELS[NAME]
tok = Tokenizer.from_file(str(MODEL.local / "tokenizer.json"))
chat = lambda s: f"{MODEL.start}<|im_start|>user\n{s}<|im_end|>\n<|im_start|>assistant\n"
table = "\n".join(f"品番{i:03d}: 在庫{(i * 37) % 91}個、単価{(i * 113) % 900 + 100}円" for i in range(1, 31))
prompts = {
    "ja": (chat("雨の日に傘を忘れた友人へ送る、短い文章を書いてください。"), 64),
    "en": (chat("Explain why the sky is blue in two sentences."), 64),
    "code": (chat("Write a Python function that returns the n-th Fibonacci number."), 64),
    "long": (chat(f"次の表から品番017の在庫数を答えてください。\n{table}"), 40),
}


def run_engine():
    engine, runs = Engine(MODEL.local / "model.gguf", context=4096, build=MODEL.build), {}
    for name, (text, count) in prompts.items():
        engine.reset()
        ids, tops, kept = tok.encode(text, add_special_tokens=False).ids, [], {}
        prompt = len(ids)
        while True:
            y = engine.step(ids[len(tops)])
            if len(tops) % EVERY == 0:
                kept[len(tops)] = y.copy()
            tops.append(int(y.argmax()))
            if len(tops) == len(ids):
                if tops[-1] in MODEL.stops or len(ids) == prompt + count:
                    break
                ids.append(tops[-1])
        engine.reset()
        engine.read(ids[:prompt // 2])
        engine.prompt(ids[prompt // 3:prompt // 2])
        batch = {prompt - 1: engine.read(ids[:prompt]).copy()} | {prompt + n: engine.step(i).copy() for n, i in enumerate(ids[prompt:])}
        engine.reset()
        engine.read(ids[:prompt])
        drawn = []
        while prompt + len(drawn) < len(ids):
            at = prompt + len(drawn)
            drawn += engine.follow(ids[at], ids[at + 1:at + 32])
        runs[name] = (prompt, ids, tops, kept, batch, drawn)
        print(name, prompt, len(ids) - prompt, repr(tok.decode(ids[prompt:], skip_special_tokens=False))[:160], flush=True)
    source = (ROOT / "engine/engine.cpp").read_text(encoding="utf-8")
    ids = tok.encode(chat(f"Explain this program.\n{source}"), add_special_tokens=False).ids[:CONTEXT]
    batch = {n - 1: engine.read(ids[:n]).copy() for n in range(PART, CONTEXT + 1, PART)}
    for _ in range(40):
        ids.append(int(batch[len(ids) - 1].argmax()))
        batch[len(ids) - 1] = engine.step(ids[-1]).copy()
    runs["context"] = (CONTEXT, ids, [], {}, batch, [])
    engine.close()
    return runs


def lfm3():
    """What compare() needs: the number of layers, layer(l) with the names of its weights, inputs(h) for the layers, and the last norm."""
    from transformers.models.lfm3 import modeling_lfm3 as hf
    from transformers.models.lfm3.configuration_lfm3 import Lfm3Config
    kinds = ["conv" if l < 2 or l % 2 else "sliding_attention" if l % 4 == 0 else "full_attention" for l in range(24)]
    cfg = Lfm3Config(vocab_size=128000, hidden_size=2048, intermediate_size=7680, num_hidden_layers=24, num_attention_heads=16,
                     num_key_value_heads=4, head_dim=128, conv_L_cache=7, layer_types=kinds, sliding_window=256, norm_eps=1e-5,
                     rope_parameters={"full_attention": {"rope_type": "proportional", "partial_rotary_factor": 0.5, "rope_theta": 1e6},
                                      "sliding_attention": {"rope_type": "default", "rope_theta": 1e4}})
    cfg._attn_implementation = "eager"
    rotary = hf.Lfm3RotaryEmbedding(cfg)

    def layer(l):
        names = {"operator_norm": "attn_norm", "post_operator_norm": "post_attention_norm", "ffn_norm": "ffn_norm", "post_ffn_norm": "post_ffw_norm",
                 "feed_forward.w1": "ffn_gate", "feed_forward.w3": "ffn_up", "feed_forward.w2": "ffn_down"}
        names |= ({"conv.conv": "shortconv.conv", "conv.in_proj": "shortconv.in_proj", "conv.out_proj": "shortconv.out_proj"} if kinds[l] == "conv" else
                  {"self_attn.q_norm": "attn_q_norm", "self_attn.k_norm": "attn_k_norm", "self_attn.o_proj": "attn_output", "self_attn.g_proj": "attn_gate",
                   **{f"self_attn.{c}_proj": f"attn_{c}" for c in "qkv"}})
        return hf.Lfm3DecoderLayer(cfg, l), names

    def inputs(h):
        n = h.shape[1]
        where = torch.arange(n)[None]
        far = torch.arange(n)[:, None] - torch.arange(n)[None]
        kinds_of = {"conv": dict(attention_mask=None, position_embeddings=None)}
        for k, w in (("full_attention", n), ("sliding_attention", 256)):
            mask = torch.zeros(n, n).masked_fill((far < 0) | (far >= w), -torch.inf)[None, None]
            kinds_of[k] = dict(attention_mask=mask, position_embeddings=rotary(h, where, k))
        return lambda l: kinds_of[kinds[l]]
    return len(kinds), layer, inputs, hf.Lfm3RMSNorm(2048, 1e-5)


def qwen3():
    from transformers.models.qwen3 import modeling_qwen3 as hf
    from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
    cfg = Qwen3Config(vocab_size=151936, hidden_size=2048, intermediate_size=6144, num_hidden_layers=28, num_attention_heads=16,
                      num_key_value_heads=8, head_dim=128, rms_norm_eps=1e-6, rope_parameters={"rope_type": "default", "rope_theta": 1e6},
                      max_position_embeddings=40960, use_sliding_window=False, tie_word_embeddings=True)
    cfg._attn_implementation = "eager"
    rotary = hf.Qwen3RotaryEmbedding(cfg)
    names = {"input_layernorm": "attn_norm", "post_attention_layernorm": "ffn_norm", "mlp.gate_proj": "ffn_gate", "mlp.up_proj": "ffn_up", "mlp.down_proj": "ffn_down",
             "self_attn.q_norm": "attn_q_norm", "self_attn.k_norm": "attn_k_norm", "self_attn.o_proj": "attn_output", **{f"self_attn.{c}_proj": f"attn_{c}" for c in "qkv"}}

    def inputs(h):
        n = h.shape[1]
        extra = dict(attention_mask=torch.full((n, n), -torch.inf).triu(1)[None, None], position_embeddings=rotary(h, torch.arange(n)[None]))
        return lambda l: extra
    return 28, lambda l: (hf.Qwen3DecoderLayer(cfg, l), names), inputs, hf.Qwen3RMSNorm(2048, 1e-6)


@torch.inference_mode()
def compare(runs):
    file = gguf.GGUFReader(MODEL.local / "model.gguf")
    tensors = {t.name: t for t in file.tensors}
    get = lambda n: torch.from_numpy(np.array(gguf.dequantize(tensors[n].data, tensors[n].tensor_type), np.float32))
    count, make, inputs, norm = {"lfm3": lfm3, "qwen3": qwen3}[NAME]()
    table = get("token_embd.weight")
    states = {name: table[ids][None] for name, (_, ids, *_) in runs.items()}
    extra = {name: inputs(h) for name, h in states.items()}
    for l in range(count):
        with torch.device("meta"):
            layer, names = make(l)
        sd = {f"{a}.weight": get(f"blk.{l}.{b}.weight") for a, b in names.items()}
        if "conv.conv.weight" in sd:
            sd["conv.conv.weight"] = sd["conv.conv.weight"][:, None]
        layer.load_state_dict(sd, assign=True)  # strict: every weight of the official layer must be filled
        layer.eval()
        for name in states:
            states[name] = layer(states[name], **extra[name](l))
        del layer, sd
        gc.collect()
    norm.weight = torch.nn.Parameter(get("output_norm.weight"))
    report = {}
    for name, (prompt, ids, tops, kept, batch, drawn) in runs.items():
        h = norm(states[name][0])
        same, missed, errors, batch_missed, batch_errors, top_errors, drawn_missed = 0, [], [], [], [], [], []
        for i in range(0, len(ids), 64):
            y = h[i:i + 64] @ table.T
            best = y.topk(TOP)
            for j in range(len(y)):
                at = i + j
                if tops and int(best.indices[j, 0]) == tops[at]:
                    same += 1
                elif tops:
                    missed.append((at, round(float(best.values[j, 0] - y[j, tops[at]]), 4)))
                if 0 <= at - prompt < len(drawn) and drawn[at - prompt] != int(best.indices[j, 0]):
                    drawn_missed.append((at, round(float(best.values[j, 0] - y[j, drawn[at - prompt]]), 4)))
                d = y[j].numpy()
                if at in kept:
                    errors.append(float(np.linalg.norm(kept[at] - d) / np.linalg.norm(d)))
                if at in batch:
                    b = batch[at]
                    batch_errors.append(float(np.linalg.norm(b - d) / np.linalg.norm(d)))
                    top = best.indices[j].numpy()
                    top_errors.append(float(np.linalg.norm(b[top] - d[top]) / np.linalg.norm(d[top])))
                    if b.argmax() != d.argmax():
                        batch_missed.append((at, round(float(d.max() - d[b.argmax()]), 4)))
        single = dict(positions=len(ids), same=same, missed=missed, logits_l2=[float(np.median(errors)), max(errors)]) if tops else {}
        if drawn:
            single["follow"] = dict(positions=len(drawn), same=len(drawn) - len(drawn_missed), missed=drawn_missed)
        report[name] = dict(prompt=prompt, **single,
                            batch=dict(positions=len(batch), same=len(batch) - len(batch_missed), missed=batch_missed,
                                       logits_l2=[float(np.median(batch_errors)), max(batch_errors)],
                                       top_l2=[float(np.median(top_errors)), max(top_errors)]))
        print(name, json.dumps(report[name]), flush=True)
    return report


if __name__ == "__main__":
    t = time.time()
    runs = run_engine()
    print("engine", round(time.time() - t, 1), "s", flush=True)
    report = compare(runs)
    print("reference", round(time.time() - t, 1), "s")
    (MODEL.build / "check_model.json").write_text(json.dumps(report, indent=1))
