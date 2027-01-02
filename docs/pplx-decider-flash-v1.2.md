# pplx-decider-flash-v1.2

[Usage](../README.md) · [Benchmarks](benchmarks.md#pplx-decider-flash-v12) · [How it works](how-it-works.md#pplx-decider-flash-v12) · [日本語](ja/pplx-decider-flash-v1.2.md)

[pplx-decider-flash-v1.2](https://huggingface.co/perplexity-ai/pplx-decider-flash-v1.2) answers yes/no, choice and score questions about text and images. [`serve.py`](../serve.py) runs the model on the NPU and accepts the requests of the official `pplx_decider` package over HTTP.

## Convert the model

After the [setup](../README.md#setup) of HIJU, convert the official weights on your PC. This needs about 25 GB of free disk space, and text and images for the calibration of the quantization.

```powershell
.venv\Scripts\python -m pip install -r requirements-check.txt -r requirements-h2o.txt
.venv\Scripts\python download.py pplx
.venv\Scripts\hf download perplexity-ai/pplx-decider-flash-v1.2 --revision 281b36bf3a1107754a1c9ad5ae30851ac83579c3 --local-dir local/pplx-decider-flash-v1.2
git clone -c core.longpaths=true --depth 1 --branch b13024 https://github.com/ggml-org/llama.cpp local/llama.cpp
```

Extract `llama-b13024-bin-win-vulkan-x64.zip` from the [llama.cpp release](https://github.com/ggml-org/llama.cpp/releases/tag/b13024) to `local/llama-b13024`. Then convert the weights, which takes about 15 minutes:

```powershell
.venv\Scripts\python convert.py local/pplx-decider-flash-v1.2 --text calibration.txt --llama local/llama.cpp local/llama-b13024 --pictures screenshots
```

- `calibration.txt`: at least 40,000 tokens of text similar to your requests.
- `screenshots`: a folder of images similar to those in your requests. We used 12 screenshots that are not part of the benchmarks.

## Start the server

```powershell
.venv\Scripts\python serve.py pplx
```

It is ready when it prints `ready` and its address.

## Send a request

```python
import base64, json, urllib.request

with open("screen.png", "rb") as f:
    screen = "data:image/png;base64," + base64.b64encode(f.read()).decode()
request = {
    "state": "The image is a screenshot of a web page.",
    "images": [screen],
    "questions": {
        "login": {"type": "noul", "instructions": "Is a sign-in form visible?"},
        "page": {
            "type": "choice",
            "instructions": "What kind of page is this?",
            "criteria": {"article": "An article to read", "results": "A list of search results", "other": "Any other page"},
        },
    },
}
call = urllib.request.Request("http://127.0.0.1:8000/v1/decide", json.dumps(request).encode(), {"Content-Type": "application/json"})
with urllib.request.urlopen(call) as reply:
    print(json.dumps(json.load(reply)["answers"], indent=2))
```

`noul` is the yes/no question type. Its answer is the probability of "yes".

| Route | Body | Response |
|---|---|---|
| `POST /v1/decide` | A request or a list of requests | The same as from `Decider.decide()`. `?temperature=1.0` replaces the temperature of the model, 1.554 |
| `POST /v1/logits` | A list of requests | The logits of the options of each question, before the temperature |
| `GET /health` | – | The name of the model and the maximum length of a request |

The [model card](https://huggingface.co/perplexity-ai/pplx-decider-flash-v1.2#request-schema) describes the requests and the responses. It recommends one question per request unless the questions are parts of one decision.

In Python, `Decider` in [`engine/pplx.py`](../engine/pplx.py) has the methods `decide()` and `logits()` without the server.

## Limits

- The state, the images and the questions of a request must fit in 4,096 tokens. The official default is 262,144. A 1280×800 image takes 1,000 tokens. The questions of a longer request are divided into several sequences with the same state and images. If a single question does not fit, the server responds with HTTP 422.
- Images must be `data:` URLs.
- The prebuilt files support the common screen sizes in [`configs/pplx.toml`](../configs/pplx.toml). The server rejects an image of any other size with HTTP 400. The model scales an image to multiples of 32 pixels and to at most 1,638,400 pixels. To add a size, install the [build tools](../README.md#build-from-source) and run, for example, `build.py pplx 1536x736`.
