# H2O-Lightning-4B

[Usage](../README.md) · [Benchmarks](benchmarks.md#h2o-lightning-4b) · [How it works](how-it-works.md#h2o-lightning-4b) · [日本語](ja/h2o-lightning-4b.md)

[H2O-Lightning-4B](https://huggingface.co/h2oai/h2o-lightning-4b) answers yes/no, choice, score and bounding box questions about text and images. [`serve.py`](../serve.py) runs the model on the NPU, and the official `h2o_lightning_shim.py` provides the API.

## Convert the model

After the [setup](../README.md#setup) of HIJU, convert the official weights on your PC. This needs about 25 GB of free disk space, and text and images for the calibration of the quantization.

```powershell
.venv\Scripts\python -m pip install -r requirements-check.txt -r requirements-h2o.txt
.venv\Scripts\python download.py h2o
.venv\Scripts\hf download h2oai/h2o-lightning-4b --revision ab3244739a970d21ab67125825efe3d20b111675 --local-dir local/h2o-lightning-4b
git clone -c core.longpaths=true --depth 1 --branch b13024 https://github.com/ggml-org/llama.cpp local/llama.cpp
```

Extract `llama-b13024-bin-win-vulkan-x64.zip` from the [llama.cpp release](https://github.com/ggml-org/llama.cpp/releases/tag/b13024) to `local/llama-b13024`. Then convert the weights, which takes about 15 minutes:

```powershell
.venv\Scripts\python convert.py local/h2o-lightning-4b --text calibration.txt --llama local/llama.cpp local/llama-b13024 --pictures screenshots
```

- `calibration.txt`: at least 40,000 tokens of text similar to your requests.
- `screenshots`: a folder of images similar to those in your requests. We used 12 screenshots that are not part of the benchmarks.

## Start the server

```powershell
.venv\Scripts\python serve.py
```

When it prints `ready`, start the shim in a second terminal:

```powershell
$env:SHIM_ATTENTION_MODE = "causal"
.venv\Scripts\python local/h2o-lightning-4b/h2o_lightning_shim.py
```

## Send a request

```python
import base64, json, urllib.request

with open("screen.png", "rb") as f:
    screen = "data:image/png;base64," + base64.b64encode(f.read()).decode()
request = {
    "state": {"screen": screen},
    "questions": {
        "login": {"type": "noul", "instructions": "Is a sign-in form visible in `screen`?", "criteria": {"true": "yes", "false": "no"}},
        "search": {"type": "box", "instructions": "the main search box in `screen`"},
    },
}
call = urllib.request.Request("http://127.0.0.1:8741/v1/systemone", json.dumps(request).encode(), {"Content-Type": "application/json"})
with urllib.request.urlopen(call) as reply:
    print(json.dumps(json.load(reply)["answers"], indent=2))
```

`noul` is the yes/no question type of the API.

The [model card](https://huggingface.co/h2oai/h2o-lightning-4b#the-api) describes the API.

## Limits

- Attention is causal. The official default is two-way attention.
- The state and one question must fit in 4,096 tokens. A 1280×800 image takes 1,000 tokens.
- The prebuilt files support the common screen sizes in [`configs/h2o.toml`](../configs/h2o.toml). The server rejects an image of any other size with HTTP 422. The model scales an image to multiples of 32 pixels and, with the default settings, to at most 1,638,400 pixels. To add a size, install the [build tools](../README.md#build-from-source) and run, for example, `build.py h2o 1536x736`.
