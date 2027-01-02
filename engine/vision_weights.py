"""The weights of the vision tower for the NPU (vision.safetensors) from those of the model. convert.py calls make().

The products on the NPU have numbers of 8 bits, and 8 neighbours share an exponent. Three things keep the errors small:
- Every reader of the residual stream is a LayerNorm. So its mean is taken away wherever something is added to it, and an orthogonal matrix may mix its channels.
  find_order() puts channels together that are large in the same places, 8 by 8, and mixes them. Elsewhere only the order changes, or the scale.
- rounded() chooses the numbers so that their errors cancel on real inputs: GPTQ for blocks of 8 numbers with one exponent.
- The biases take what is left of the mean."""
import json
from pathlib import Path

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file
import torch

from vision import DIM, LAYERS, RUNS, Tower, bfloat16, bfp16, halves, patches_of

LOG2E = 1.4426950409
NORMED = "kRope", "kTurn", "kGelu"                                 # passes with a LayerNorm in front: their weights have a factor of 32
DAMP = 0.01
PARTS = range(4)                                                   # of 4,096 numbers


def without_mean(x, axis):
    return x - x.mean(axis, keepdims=True)


def norm(x):
    return x / np.sqrt((x ** 2).mean(1, keepdims=True) + 1e-6)


def squares(x):                                                    # the mean of every column
    return (x.astype(np.float64) ** 2).mean(0)


class Model:
    """The vision tower of the model in float32. layer() and ends() give {pass: (weights [1024][1024], bias [1024])}, see npu/vision/passes.py"""
    def __init__(self, folder):
        self.folder, self.tensors = Path(folder), {}
        files = json.loads((self.folder / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
        for file in sorted({f for name, f in files.items() if "visual." in name}):
            with safe_open(self.folder / file, "pt") as f:
                for name in f.keys():
                    if "visual." in name:
                        self.tensors[name.split("visual.")[1]] = f.get_tensor(name).float()

    def layer(self, i):
        w, out = lambda name: self.tensors[f"blocks.{i}.{name}"], {}
        products = [("q", "attn.qkv", 0, 1, 0.125 * LOG2E), ("k", "attn.qkv", 1, 1, 1), ("v", "attn.qkv", 2, 1, 1), *((f"up{p}", "mlp.linear_fc1", p, 2, 1) for p in PARTS)]
        for name, source, part, n, scale in products:              # with the LayerNorm in front of them
            weights, bias = (w(f"{source}.{kind}")[part * DIM:][:DIM] for kind in ("weight", "bias"))
            bias, weights = bias + weights @ w(f"norm{n}.bias"), weights * w(f"norm{n}.weight")
            out[name] = without_mean(weights, 1) * scale, bias * scale
        out["o"] = without_mean(w("attn.proj.weight"), 0), without_mean(w("attn.proj.bias"), 0)
        down, bias = without_mean(w("mlp.linear_fc2.weight"), 0), without_mean(w("mlp.linear_fc2.bias"), 0)
        for p in PARTS:
            out[f"down{p}"] = down[:, p * DIM:][:, :DIM], bias if p == 3 else torch.zeros(DIM)
        return out

    def ends(self):
        """The product of the patches, whose numbers are (byte - 128) / 128, and those of the merger"""
        w, out = self.tensors.__getitem__, {}
        weights = w("patch_embed.proj.weight").sum(2).reshape(DIM, 768) / 127.5
        bias = w("patch_embed.proj.bias") + weights.sum(1) * 0.5
        out["p"] = torch.cat([without_mean(weights * 128, 0), torch.zeros(DIM, 256)], 1), bias - bias.mean()
        out["n"] = 32 * torch.eye(DIM), torch.zeros(DIM)
        weights, bias = w("merger.linear_fc1.weight").reshape(4, DIM, 4, DIM), w("merger.linear_fc1.bias").reshape(4, DIM)
        bias, weights = bias + (weights @ w("merger.norm.bias")).sum(2), without_mean(weights * w("merger.norm.weight"), 3)
        out |= {f"a{p}{j}": (weights[p, :, j], bias[p]) for p in PARTS for j in range(4)}
        weights, bias = torch.zeros(3072, 4096), torch.zeros(3072)
        weights[:2560], bias[:2560] = w("merger.linear_fc2.weight"), w("merger.linear_fc2.bias")
        out |= {f"b{r}{p}": (weights[r * DIM:][:DIM, p * DIM:][:, :DIM], bias[r * DIM:][:DIM]) for r in range(3) for p in PARTS}
        return out

    def positions(self):
        return without_mean(self.tensors["pos_embed.weight"], 1)

    def inputs(self, picture):
        """What the layers and the merger read, [25][patch][1024], from transformers"""
        from transformers import AutoConfig
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel
        config = AutoConfig.from_pretrained(self.folder).vision_config
        config._attn_implementation = "sdpa"
        model, out = Qwen3_5VisionModel(config).eval(), []
        model.load_state_dict(self.tensors, strict=False)
        model = model.float()
        for block in model.blocks:
            block.register_forward_pre_hook(lambda _, x: out.append(x[0].numpy().copy()))
        model.merger.register_forward_pre_hook(lambda _, x: out.append(x[0].numpy().copy()))
        x, (rows, columns) = torch.from_numpy(picture.copy()).permute(2, 0, 1).float() / 127.5 - 1, (n // 16 for n in picture.shape[:2])
        x = x.reshape(3, rows // 2, 2, 16, columns // 2, 2, 16).permute(1, 4, 2, 5, 0, 3, 6).reshape(rows * columns, 3, 1, 16, 16)
        with torch.no_grad():
            model(x.expand(-1, -1, 2, -1, -1).reshape(rows * columns, -1), grid_thw=torch.tensor([[1, rows, columns]]))
        return out


class Order:
    """stream: the matrix of the residual stream. mlp: the order of the 4,096 hidden numbers of every layer and of the merger. value: of the values, inside of each head.
    merger, scale: of the normed patches in the merger"""
    def __init__(self, stream, mlp, value, merger, scale):
        self.stream, self.scale = torch.from_numpy(stream), torch.from_numpy(scale)
        self.mlp, self.value, self.merger = [m.reshape(4, DIM) for m in mlp], value, merger

    def layer(self, w, i):
        mix, mlp, value = self.stream, self.mlp[i], self.value[i]
        up, down = torch.cat([w[f"up{p}"][0] for p in PARTS]), torch.cat([w[f"down{p}"][0] for p in PARTS], 1)
        bias, out = torch.cat([w[f"up{p}"][1] for p in PARTS]), {}
        for p in PARTS:
            out[f"up{p}"] = up[mlp[p]] @ mix, bias[mlp[p]]
            out[f"down{p}"] = mix.T @ down[:, mlp[p]], mix.T @ w[f"down{p}"][1]
        out["q"], out["k"] = ((w[n][0] @ mix, w[n][1]) for n in "qk")
        out["v"] = w["v"][0][value] @ mix, w["v"][1][value]
        out["o"] = mix.T @ w["o"][0][:, value], mix.T @ w["o"][1]
        return out

    def ends(self, w):
        mix, mlp, merger, scale = self.stream, self.mlp[LAYERS], self.merger, self.scale
        out = dict(p=(mix.T @ w["p"][0], mix.T @ w["p"][1]), n=(32 * (mix * scale[:, None])[merger], w["n"][1]))
        bias = torch.cat([w[f"a{p}0"][1] for p in PARTS])
        for j in range(4):
            weights = torch.cat([w[f"a{p}{j}"][0] for p in PARTS])
            out |= {f"a{p}{j}": ((weights[mlp[p]] / scale)[:, merger], bias[mlp[p]]) for p in PARTS}
        for r in range(3):
            weights = torch.cat([w[f"b{r}{p}"][0] for p in PARTS], 1)
            out |= {f"b{r}{p}": (weights[:, mlp[p]], w[f"b{r}{p}"][1]) for p in PARTS}
        return out


def save(path, layers, ends, positions):
    """layers: a function of the number. The file: weights [pass with weights][32 cores]{256 bytes of bias, weights}, the layers first; positions [48 x 48][1024]"""
    out = []

    def put(weights, bias, scale=1):
        b = bfloat16(bias.numpy().reshape(8, 1, 128).repeat(4, 1)).view(np.uint8).reshape(32, 256)
        blocks = bfp16((weights.numpy() * scale).reshape(8, 8, 2, 8, 4, 32, 8).transpose(0, 4, 1, 5, 2, 3, 6))[:, ::-1]  # [8 columns][rows 2 to 5][8][32][2][8][9]
        out.append(np.concatenate([b, blocks.reshape(32, -1)], 1))

    for i in range(LAYERS):
        w = layers(i)
        for p in RUNS["even"](8):
            if p.op != "kAttention":
                put(*w[p.name], 32 if p.op in NORMED else 1)
    for p in RUNS["embed"](8) + RUNS["merge"](8):
        put(*ends[p.name])
    save_file(dict(weights=np.stack(out), positions=positions.numpy()), path)


class Probe(Tower):
    """The tower one run after the other, with its arrays"""
    def begin(self, height, width):
        self._set(height // 16, width // 16)

    def step(self, i, even=False):
        """Run i: 0 the patches, 1 to 24 the layers, 25 the merger. even: read arrays 0, also in a layer that reads the others"""
        codes, weights = self.jobs
        self.run(codes[1:2] if even else codes[i:i + 1], weights[i:i + 1])
        self._good(self.dll.vision_sync(self.handle, 0, 1)), self._good(self.dll.vision_sync(self.handle, 1, 1))

    def give(self, x):
        """The residual stream, in the order of the NPU"""
        size = self.shape.units * 32768
        self.array(0)[:] = bfp16(x.reshape(-1, 2, 8, 128, 8).transpose(0, 3, 1, 2, 4)).reshape(-1)
        self.c[:size] = halves(x).view(np.uint8).reshape(-1)
        self._good(self.dll.vision_sync(self.handle, 0, 0)), self._good(self.dll.vision_sync(self.handle, 1, 0))

    def get(self, i, part=0, units=None):
        """An array of B, or the array `part` of so many units inside of it"""
        size = (units or self.shape.units) * 18432
        return patches_of(self.b[i * -(-self.shape.units // 64) * 64 * 18432:][part * size:][:size])

    def sum(self, i):
        """An array of C"""
        size = self.shape.units * 32768
        x = self.c[i * size:][:size].view(np.uint16).reshape(8, self.shape.units, 16, 2, 8, 8)
        return (x.astype(np.uint32) << 16).view(np.float32).transpose(1, 3, 4, 0, 2, 5).reshape(-1, DIM)


def find_order(model, tower, picture):
    """The sizes of all numbers come from runs of the layers, each with the exact input. tower: with the weights in the order of the model"""
    inputs = [without_mean(x, 1) for x in model.inputs(picture)]
    tower.begin(*picture.shape[:2])
    tower.put(picture)
    total = lambda w, *names: sum((w[n][0].numpy().astype(np.float64) ** 2).sum(0) for n in names)
    stream, readers, mlp, value = [], [], [], []
    for i in range(LAYERS):
        x, w = inputs[i][tower.shape.order], model.layer(i)
        tower.give(x)
        tower.step(1 + i, even=True)
        stream += [squares(norm(x)), squares(norm(tower.sum(1)))]
        readers += [total(w, "q", "k", "v"), total(w, *(f"up{p}" for p in PARTS))]
        mlp.append(np.argsort(-np.concatenate([squares(tower.get(5 + p)) for p in PARTS])))
        value.append((np.argsort(-squares(tower.get(4)).reshape(16, 64), 1) + np.arange(16)[:, None] * 64).reshape(-1))
    w, x = model.ends(), norm(inputs[LAYERS])
    stream.append(squares(x)), readers.append(total(w, *(f"a{p}{j}" for p in PARTS for j in range(4))))
    x = torch.from_numpy(x).reshape(-1, 4, DIM)
    hidden = [torch.nn.functional.gelu(sum(x[:, j] @ w[f"a{p}{j}"][0].T for j in range(4)) + w[f"a{p}0"][1]).numpy() for p in PARTS]
    mlp.append(np.argsort(-np.concatenate([squares(h) for h in hidden])))
    scale = (readers[-1] / np.maximum(stream[-1], 1e-12)) ** .25
    return Order(mixing(search(np.array(stream), np.array(readers))), mlp, value, np.argsort(-stream[-1] * scale ** 2), exact(scale))


def search(stream, readers, steps=400000, seed=0):
    """Groups of 8 channels with a small sum of products of their sums: simulated annealing. stream: mean squares [reader][channel], readers: squares of their weights"""
    a, g = stream / (stream * readers).sum(1, keepdims=True), readers
    cost = lambda q: (a[:, q].sum(-1) * g[:, q].sum(-1)).sum(0)
    rng = np.random.default_rng(seed)
    groups = rng.permutation(a.shape[1]).reshape(-1, 8)
    costs = cost(groups)
    heat = costs.sum() / len(groups) * .02
    picks, luck = rng.integers(0, [len(groups), len(groups), 8, 8], (steps, 4)), -np.log(rng.random(steps))
    for step in range(steps):
        i, j, k, l = picks[step]
        if i == j:
            continue
        new = groups[[i, j]].copy()
        new[0, k], new[1, l] = new[1, l], new[0, k]
        now = cost(new)
        if now.sum() - costs[i] - costs[j] < luck[step] * heat * (1 - step / steps) ** 2:
            (groups[i], groups[j]), (costs[i], costs[j]) = new, now
    return groups


def mixing(groups):
    """An orthogonal matrix: a Hadamard matrix for each group"""
    h = np.ones((1, 1))
    while len(h) < 8:
        h = np.block([[h, h], [h, -h]])
    out = np.zeros((DIM, DIM), np.float32)
    for k, group in enumerate(groups):
        out[group, 8 * k:8 * k + 8] = h / 8 ** .5
    return out


def exact(scale):
    """The next scales with which the weights of the LayerNorm of the merger, 32 scale / sqrt(8), have no rounding error"""
    weights = scale.astype(np.float64) * 32 / 8 ** .5
    step = np.exp2(np.floor(np.log2(weights)) - 6)
    return (np.round(weights / step) * step * 8 ** .5 / 32).astype(np.float32)


class Moments:
    """Of the inputs of the products: x x', and x"""
    def __init__(self):
        self.sums = {}

    def add(self, name, x):
        x = torch.from_numpy(np.ascontiguousarray(x))
        products, sums, count = self.sums.setdefault(name, [torch.zeros(x.shape[1], x.shape[1]), torch.zeros(x.shape[1]), 0])
        products.addmm_(x.T, x)
        sums += x.sum(0)
        self.sums[name][2] = count + len(x)

    def __getitem__(self, name):
        products, sums, count = self.sums[name]
        return products / count, sums / count


def statistics(tower, pictures, rows=1500):
    """The moments of the layers and of the merger, from runs on the NPU. All pictures have the same size."""
    out, rng = [Moments() for _ in range(LAYERS + 1)], np.random.default_rng(0)
    tower.begin(*pictures[0].shape[:2])
    shape = tower.shape
    for picture in pictures:
        tower.put(picture)
        tower.step(0)
        for i in range(LAYERS):
            pick = np.sort(rng.permutation(4 * shape.tokens)[:rows])
            x = tower.get(10 * (i % 2))[pick]
            tower.step(1 + i)
            out[i].add("x", norm(x)), out[i].add("y", norm(tower.get(9)[pick])), out[i].add("a", tower.get(4)[pick])
            out[i].add("h", np.concatenate([tower.get(5 + p)[pick] for p in PARTS], 1))
        out[LAYERS].add("x", norm(tower.get(0)))
        tower.step(LAYERS + 1)
        out[LAYERS].add("n", tower.get(1)[np.argsort(shape.order)].reshape(-1, 4 * DIM))
        out[LAYERS].add("h", np.concatenate([tower.get(2, p, shape.merged)[:shape.tokens] for p in PARTS], 1))
    return out


def rounded(weights, bias, moments):
    """Numbers near `weights` that the NPU has, and the bias for them"""
    products, mean = moments
    n, spread = weights.shape[1], products - torch.outer(mean, mean)
    sizes = spread.diagonal().clone()
    order = (sizes.reshape(-1, 8).sum(1).argsort(descending=True)[:, None] * 8 + torch.arange(8)).reshape(-1)
    spread = spread[order][:, order].double()
    spread.diagonal().add_(DAMP * sizes.mean().item() + 1e-12)
    inverse = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(spread)), upper=True).float()
    left, done = weights[:, order].clone(), torch.empty_like(weights)
    for i in range(0, n, 8):
        part = left[:, i:i + 8].clone()
        most = part.abs().amax(1).clamp_min(1e-30)
        step = torch.exp2(torch.floor(torch.log2(most)) - 6)
        step = torch.where(torch.round(most / step) > 127, step * 2, step)
        errors = torch.empty_like(part)
        for c in range(8):
            near = torch.clamp(torch.round(part[:, c] / step), -127, 127) * step
            done[:, i + c], errors[:, c] = near, (part[:, c] - near) / inverse[i + c, i + c]
            if c < 7:
                part[:, c + 1:] -= errors[:, c, None] * inverse[i + c, i + c + 1:i + 8]
        if i + 8 < n:
            left[:, i + 8:] -= errors @ inverse[i:i + 8, i + 8:]
    out = torch.empty_like(done)
    out[:, order] = done
    return out, bias + (weights - out) @ mean


def round_all(w, moments, rows):
    """rows: (products side by side, the moments of their input). Only the last one in a row has the bias, but for the merger, where all have it"""
    out = {}
    for names, source in rows:
        weights, bias = rounded(torch.cat([w[n][0] for n in names], 1), w[names[-1]][1], moments[source])
        for k, n in enumerate(names):
            out[n] = weights[:, k * DIM:][:, :DIM].clone(), bias if k == len(names) - 1 or n[0] in "ab" else torch.zeros(DIM)
    return out


def make(folder, pictures, out, build, first=None, say=print):
    """folder: the model. pictures: [height][width][3] bytes of typical pictures, all of the same size. first: the one for find_order(), or pictures[0]. out: the file.
    build: the folder with the kernels"""
    out = Path(out)
    model, draft = Model(folder), out.with_suffix(".draft")
    first = pictures[0] if first is None else first

    def probe(layers, ends, positions, use):
        save(draft, layers, ends, positions)
        tower = Probe(draft, build)
        try:
            return use(tower)
        finally:
            tower.close()
            draft.unlink()

    say("the order of the channels")
    order = probe(model.layer, model.ends(), model.positions(), lambda tower: find_order(model, tower, first))
    layer, ends, positions = lambda i: order.layer(model.layer(i), i), order.ends(model.ends()), model.positions() @ order.stream
    say("the inputs of the products")
    moments = probe(layer, ends, positions, lambda tower: statistics(tower, pictures))
    say("the numbers of the products")
    rows = [(["q"], "x"), (["k"], "x"), (["v"], "x"), (["o"], "a"), *(([f"up{p}"], "y") for p in PARTS), ([f"down{p}" for p in PARTS], "h")]
    layers = [round_all(layer(i), moments[i], rows) for i in range(LAYERS)]
    rows = [(["n"], "x"), *(([f"a{p}{j}" for j in range(4)], "n") for p in PARTS), *(([f"b{r}{p}" for p in PARTS], "h") for r in range(3))]
    new = round_all(ends, moments[LAYERS], rows)
    new["n"] = new["n"][0], new["n"][1] / 32                       # its weights have the factor of the LayerNorm
    save(out, layers.__getitem__, new | dict(p=ends["p"]), positions)
