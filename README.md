# HIJU

HIJU (飛鷲, "soaring eagle") is a language model inference engine for AMD Ryzen AI NPUs (XDNA 2). It loads Q4_0 GGUF files directly and supports these models:

- Language models: [LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF), [Qwen3-1.7B](https://huggingface.co/unsloth/Qwen3-1.7B-GGUF), [Qwen3.5-4B](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF)
- Decision models: [H2O-Lightning-4B](https://huggingface.co/h2oai/h2o-lightning-4b), [pplx-decider-flash-v1.2](https://huggingface.co/perplexity-ai/pplx-decider-flash-v1.2)

[日本語](docs/ja/README.md) · [Benchmarks](docs/benchmarks.md) · [How it works](docs/how-it-works.md)

## Performance

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/performance-dark.svg">
  <img alt="Decode and prefill speed of HIJU, Artlite and FastFlowLM with LFM3-1.7B, Qwen3-1.7B and Qwen3.5-4B, and response times with H2O-Lightning-4B and pplx-decider-flash-v1.2. docs/benchmarks.md has the numbers." src="docs/images/performance.svg">
</picture>

We measured on a Ryzen AI 7 PRO 350 with the NPU in Performance mode, and the decision models in Default mode. Decode is the speed of a 200-token summary of the prompt. With Qwen3.5-4B, HIJU uses the multi-token prediction (MTP) layer of the model. The comparison uses FastFlowLM 1.0.18, [Artlite](https://github.com/artlite-project/artlite) 7fdc7cc with LFM3-1.7B and 0cb971a with Qwen3.5-4B, and our ports of [H2O-Lightning-4B](https://github.com/tomhda/h2o-lightning-4b-ryzen-ai-npu) and [pplx-decider-flash-v1.2](https://github.com/tomhda/pplx-decider-flash-v1.2-ryzen-ai-npu) with Ryzen AI Software 1.9.0. pplx-decider-flash-v1.2 has no bounding box questions.

Text that repeats the prompt is generated faster: LFM3-1.7B corrects the typos in a 416-token text at 536 tokens/s, or 638 with DFlash2.

Accuracy is close to the original BF16 models. LFM3-1.7B answers 559 of 1,508 JMMLU questions correctly (original: 537). Of 1,105 questions about screenshots, H2O-Lightning-4B answers 1,083 correctly (original: 1,086) and pplx-decider-flash-v1.2 1,072 (original: 1,074).

[Benchmarks](docs/benchmarks.md) has the results for other prompt lengths and tasks, the CPU load and the measurement settings.

## Requirements

- Windows 11 on a processor with an XDNA 2 NPU. Tested on a Ryzen AI 7 PRO 350 with 32 GB of memory and NPU driver 32.0.20102.4480.
- 64-bit Python 3.12.
- [Microsoft Visual C++ Redistributable](https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist) (x64).

## Setup

```powershell
git clone https://github.com/tomhda/HIJU.git
cd HIJU
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python download.py
```

`download.py` fetches the weights, the tokenizer and the prebuilt NPU kernels and `engine.dll` from the [releases](https://github.com/tomhda/HIJU/releases). To compile them yourself, see [Build from source](#build-from-source).

| Model | Command | Download | Free memory |
|---|---|---:|---:|
| LFM3-1.7B | `download.py` | 1.1 GB | 4.5 GB |
| LFM3-1.7B with the draft model [DFlash2](https://huggingface.co/LiquidAI/LFM3-1.7B-DFlash2-GGUF) | `download.py --draft` | 1.3 GB | 5.1 GB |
| Qwen3-1.7B | `download.py qwen3` | 1.1 GB | 5.5 GB |
| Qwen3.5-4B | `download.py qwen3.5` | 3.0 GB | 8.0 GB |
| H2O-Lightning-4B | [Convert the weights](docs/h2o-lightning-4b.md) | 9.3 GB | 9.5 GB |
| pplx-decider-flash-v1.2 | [Convert the weights](docs/pplx-decider-flash-v1.2.md) | 9.1 GB | 5.9 GB |

The memory is for the default context of 4,096 tokens.

## Usage

```powershell
.venv\Scripts\python chat.py "Why is the sky blue?"
```

For Qwen3-1.7B, add `--model qwen3`, and for Qwen3.5-4B `--model qwen3.5`. Without a question, `chat.py` starts an interactive conversation.

| Input or option | Effect |
|---|---|
| `/new` | Start a new conversation |
| Ctrl+C | Stop the answer |
| Empty line | Exit |
| `--model` | `lfm3` (default), `qwen3` or `qwen3.5` |
| `--no-think` | Disable reasoning |
| `--draft` | LFM3-1.7B only: speculative decoding with DFlash2. Faster decode, 0.6 GB more memory and about twice the CPU load. Not used where it is expected to be slower, such as in a long context |
| `--context` | Context length in tokens (default 4096). Up to 9,472 with Qwen3-1.7B and 4,096 with Qwen3.5-4B |
| `--max-tokens` | Maximum length of an answer, including the reasoning (default: until the context is full) |
| `--temperature` | Sampling temperature. Default 0.1 for LFM3-1.7B; for Qwen3-1.7B 0.6 and for Qwen3.5-4B 1.0, or 0.7 with `--no-think`. 0 selects greedy decoding |

When a conversation no longer fits in the context, the oldest questions and answers are removed.

### Python

```python
import sys
sys.path.insert(0, "engine")
from lfm3 import Engine
from tokenizers import Tokenizer

tokenizer = Tokenizer.from_file("local/tokenizer.json")
prompt = "<|startoftext|><|im_start|>user\nWhat is the capital of Japan?<|im_end|>\n<|im_start|>assistant\n<think></think>"
engine = Engine(context=4096)
logits = engine.read(tokenizer.encode(prompt, add_special_tokens=False).ids)
answer = []
while (token := int(logits.argmax())) != 124900:  # <|im_end|>
    answer.append(token)
    logits = engine.step(token)
print(tokenizer.decode(answer))
engine.close()
```

`read()` takes the whole context and processes only the tokens that follow the part already held by the engine. `step()` appends one token.

For Qwen3-1.7B, create the engine with `Engine("local/qwen3/model.gguf", build="build/qwen3")`. For Qwen3.5-4B, import `Engine` from `qwen35`: `engine.follow(token, engine.guesses(token))` appends a token, verifies the prediction for the next one and returns the one or two tokens that follow. [`configs/`](configs) contains the dimensions, the special tokens and the chat template of each model.

### Questions about text and images

`serve.py` is an HTTP server for the decision models. See [H2O-Lightning-4B](docs/h2o-lightning-4b.md) and [pplx-decider-flash-v1.2](docs/pplx-decider-flash-v1.2.md).

## Build from source

The build needs [Build Tools for Visual Studio](https://visualstudio.microsoft.com/downloads/) with the "Desktop development with C++" workload, and a folder whose path has only ASCII characters and no spaces.

```powershell
.venv\Scripts\python -m pip install -r requirements-build.txt
.venv\Scripts\python build.py
```

`requirements-build.txt` installs the compilers for the NPU, [mlir-aie](https://github.com/Xilinx/mlir-aie) 1.5.0 and [Peano](https://github.com/Xilinx/llvm-aie) (634 MB to download, 1.8 GB installed). `build.py` fetches the [XRT](https://github.com/Xilinx/XRT) SDK (71 MB) and replaces the files in `build/` in about 50 seconds. `build.py qwen3` writes the files for Qwen3-1.7B to `build/qwen3/`, and `build.py qwen3.5`, `build.py h2o` and `build.py pplx` do the same for the other models. The argument is the name of a file in [`configs/`](configs): see [Model configurations](docs/how-it-works.md#model-configurations).

## License

The code is available under the [MIT License](LICENSE). [NOTICE](NOTICE) lists the third-party code in the prebuilt files. The weights, the draft model and the tokenizer of LFM3-1.7B are distributed by Liquid AI under the [LFM Open License v1.0](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/main/LICENSE). [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) and its GGUF file by Unsloth are available under the Apache License 2.0. The same license applies to [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B), its [GGUF file](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF) by Unsloth and the [GGUF file of its MTP layer](https://huggingface.co/ggml-org/Qwen3.5-4B-GGUF) by ggml-org, and to two models based on Qwen3.5-4B: [H2O-Lightning-4B](https://huggingface.co/h2oai/h2o-lightning-4b) by H2O.ai and [pplx-decider-flash-v1.2](https://huggingface.co/perplexity-ai/pplx-decider-flash-v1.2) by Perplexity.
