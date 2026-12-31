# HIJU

HIJU (飛鷲, "soaring eagle") is a language model inference engine for AMD Ryzen AI NPUs (XDNA 2). It currently supports [LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF), [Qwen3-1.7B](https://huggingface.co/unsloth/Qwen3-1.7B-GGUF) and [Qwen3.5-4B](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF), and loads Q4_0 GGUF files directly.

[日本語](docs/ja/README.md) · [How it works](docs/how-it-works.md)

## Performance

### LFM3-1.7B

We ran the benchmarks on a Ryzen AI 7 PRO 350 with integrated Radeon 860M graphics. The NPU ran in Performance mode. All configurations except FastFlowLM used the same Q4_0 GGUF file.

**Prefill**

Each cell shows the time to process the prompt and the corresponding input tokens per second. HIJU and Artlite results are medians of six runs per input length, and FastFlowLM results are medians of nine.

| Tokens | HIJU<br>NPU | [Artlite](https://github.com/artlite-project/artlite) 7fdc7cc<br>NPU | FastFlowLM 1.0.18<br>NPU | llama.cpp b13721<br>CPU | llama.cpp b13721<br>integrated GPU (Vulkan) |
|---:|---:|---:|---:|---:|---:|
| 128 | 56 ms<br>2,290 tok/s | **40 ms**<br>3,200 tok/s | 71 ms<br>1,790 tok/s | 517 ms<br>248 tok/s | 192 ms<br>667 tok/s |
| 512 | 93 ms<br>5,510 tok/s | **78 ms**<br>6,540 tok/s | 83 ms<br>6,170 tok/s | 1,919 ms<br>267 tok/s | 592 ms<br>865 tok/s |
| 1,024 | 141 ms<br>7,270 tok/s | 138 ms<br>7,410 tok/s | **131 ms**<br>7,800 tok/s | 3,880 ms<br>264 tok/s | 1,171 ms<br>874 tok/s |
| 3,500 | **448 ms**<br>7,820 tok/s | 480 ms<br>7,290 tok/s | 476 ms<br>7,350 tok/s |  |  |

**End-to-end time and decode speed**

The first line in each cell includes both prompt processing and generation. The second line measures generation alone. For example, HIJU with DFlash2 took 1.54 seconds to produce a 200-token summary of a 512-token document, with a decode speed of 138 tokens/s.

| Prompt | Answer | HIJU | HIJU<br>+ DFlash2 | Artlite 7fdc7cc | FastFlowLM 1.0.18 | FastFlowLM 1.0.18<br>+ DSpark |
|---|---|---:|---:|---:|---:|---:|
| Question, 17–26 tokens | Explanation, 200 tokens | 2.46 s<br>82 tok/s | **1.69 s**<br>120 tok/s | 3.31 s<br>61 tok/s | 4.71 s<br>44 tok/s | 5.41 s<br>38 tok/s |
| Document, 512 tokens | Summary, 200 tokens | 2.35 s<br>89 tok/s | **1.54 s**<br>138 tok/s | 2.50 s<br>82 tok/s | 4.57 s<br>44 tok/s | 5.11 s<br>40 tok/s |
| Document, 1,024 tokens | Summary, 200 tokens | 2.23 s<br>95 tok/s | **1.75 s**<br>125 tok/s | 2.88 s<br>73 tok/s | 4.69 s<br>44 tok/s | 5.83 s<br>35 tok/s |
| Document, 3,500 tokens | Summary, 200 tokens | **2.61 s**<br>92 tok/s | 2.91 s<br>82 tok/s | 3.27 s<br>72 tok/s | 5.26 s<br>41 tok/s | 5.35 s<br>41 tok/s |
| Typo correction, 416 tokens | 380 tokens | 0.79 s<br>536 tok/s | **0.68 s**<br>638 tok/s | 2.23 s<br>176 tok/s | 8.64 s<br>44 tok/s | 10.74 s<br>36 tok/s |
| Attribute rename, 986 tokens | 900 tokens | **0.98 s**<br>1,070 tok/s | **0.99 s**<br>1,060 tok/s | 4.73 s<br>196 tok/s | 21.31 s<br>42 tok/s | 14.89 s<br>61 tok/s |

The code task asked the model to rename the Python attribute `last` to `previous`. Both HIJU configurations copied the input verbatim until they reached the 900-token limit. The times of 0.98 and 0.99 seconds measure how quickly HIJU reproduced that code.

**Measurement settings**

- Each prompt ran twice with HIJU and Artlite. All runs used greedy decoding, with reasoning disabled and no repetition penalty. For answers shorter than 200 tokens, we used the measured decode speed to estimate the time for 200 output tokens.
- [`--draft`](#usage) enables speculative decoding with DFlash2. Average CPU usage was 0.5 cores for HIJU alone, 1.4 with DFlash2 and 0.1 for Artlite.
- The HIJU + DFlash2 column used DFlash2 for every answer. When `chat.py` expects DFlash2 to be slower, as in the 3,500-token summary, it generates the answer in the same way as HIJU alone.
- FastFlowLM ran `lfm3:1.7b` or `lfm3-dspark:1.7b` with DSpark, with three runs per prompt. The second table shows the medians. Timings came from the API responses.
- HIJU, Artlite and FastFlowLM were measured in separate sessions on the same PC.

### Qwen3-1.7B

These benchmarks ran on the same processor, with the NPU in Performance mode. HIJU and FastFlowLM were measured in separate sessions. HIJU loaded a Q4_0 GGUF file, and FastFlowLM loaded its own file for `qwen3:1.7b`.

**Prefill**

Each cell shows the time to process the prompt and the corresponding input tokens per second.

| Tokens | HIJU<br>NPU | FastFlowLM 1.0.18<br>NPU |
|---:|---:|---:|
| 23–33 | **37 ms**<br>760 tok/s | 527 ms<br>55 tok/s |
| 128 | **69 ms**<br>1,850 tok/s | 551 ms<br>234 tok/s |
| 512 | **112 ms**<br>4,560 tok/s | 852 ms<br>602 tok/s |
| 1,024 | **190 ms**<br>5,390 tok/s | 1,184 ms<br>866 tok/s |
| 3,000 | **581 ms**<br>5,160 tok/s | 2,184 ms<br>1,370 tok/s |

**End-to-end time and decode speed**

The first line in each cell includes both prompt processing and generation. The second line measures generation alone.

| Prompt | Answer | HIJU | FastFlowLM 1.0.18 |
|---|---|---:|---:|
| Question, 23–33 tokens | Explanation, 200 tokens | **2.69 s**<br>75 tok/s | 4.73 s<br>47 tok/s |
| Document, 128 tokens | Summary, 200 tokens | **2.73 s**<br>75 tok/s | 5.01 s<br>46 tok/s |
| Document, 512 tokens | Summary, 200 tokens | **2.85 s**<br>73 tok/s | 5.31 s<br>45 tok/s |
| Document, 1,024 tokens | Summary, 200 tokens | **3.07 s**<br>69 tok/s | 5.92 s<br>42 tok/s |
| Document, 3,000 tokens | Summary, 200 tokens | **4.04 s**<br>58 tok/s | 7.96 s<br>34 tok/s |

Each value in both tables is the median of four runs, two with an English and two with a Japanese prompt. We used greedy decoding, disabled reasoning and did not predict tokens. Average CPU usage of HIJU during decode was 0.2 to 0.3 cores.

### Qwen3.5-4B

These benchmarks ran on the same processor, with the NPU in Performance mode. HIJU, Artlite and FastFlowLM were measured in separate sessions. HIJU and Artlite loaded the same Q4_0 GGUF file, and FastFlowLM loaded its own file for `qwen3.5:4b`. HIJU used the multi-token prediction (MTP) layer of the model for speculative decoding.

**Prefill**

Each cell shows the time to process the prompt and the corresponding input tokens per second.

| Tokens | HIJU<br>NPU | Artlite 0cb971a<br>NPU | FastFlowLM 1.0.18<br>NPU |
|---:|---:|---:|---:|
| 23–25 | 181 ms<br>133 tok/s | **91 ms**<br>263 tok/s | 193 ms<br>124 tok/s |
| 128 | 183 ms<br>700 tok/s | **123 ms**<br>1,040 tok/s | 166 ms<br>769 tok/s |
| 512 | 228 ms<br>2,250 tok/s | 264 ms<br>1,940 tok/s | **206 ms**<br>2,480 tok/s |
| 1,024 | **395 ms**<br>2,590 tok/s | 448 ms<br>2,290 tok/s | 520 ms<br>1,970 tok/s |
| 3,000 | **1,205 ms**<br>2,490 tok/s | 1,349 ms<br>2,220 tok/s | 1,307 ms<br>2,300 tok/s |

**End-to-end time and decode speed**

The first line in each cell includes both prompt processing and generation. The second line measures generation alone.

| Prompt | Answer | HIJU | Artlite 0cb971a | FastFlowLM 1.0.18 |
|---|---|---:|---:|---:|
| Question, 23–25 tokens | Explanation, 200 tokens | **4.60 s**<br>45 tok/s | 7.32 s<br>28 tok/s | 9.80 s<br>21 tok/s |
| Document, 128 tokens | Summary, 200 tokens | **4.56 s**<br>46 tok/s | 5.83 s<br>35 tok/s | 9.88 s<br>21 tok/s |
| Document, 512 tokens | Summary, 200 tokens | **4.51 s**<br>47 tok/s | 6.25 s<br>33 tok/s | 9.49 s<br>22 tok/s |
| Document, 1,024 tokens | Summary, 200 tokens | **4.69 s**<br>47 tok/s | 6.18 s<br>35 tok/s | 10.26 s<br>21 tok/s |
| Document, 3,000 tokens | Summary, 200 tokens | **5.53 s**<br>46 tok/s | 7.47 s<br>33 tok/s | 11.31 s<br>20 tok/s |

- Each value is the mean of an English and a Japanese prompt. Every prompt ran once, except for the questions with Artlite, which ran twice. We used greedy decoding and disabled reasoning.
- Artlite predicted tokens from the context. It did not start with the MTP file of this model.
- FastFlowLM also has `qwen3.5-dflash2:4b`, a version with a draft model. It did not complete the benchmark on our PC because of NPU timeouts.
- Average CPU usage of HIJU during decode was 0.2 to 0.3 cores.

[Performance by input length and task, including CPU usage](docs/how-it-works.md#performance) · [Accuracy against transformers](docs/how-it-works.md#accuracy)

## Requirements

- Windows 11 on a processor with an XDNA 2 NPU. Tested on a Ryzen AI 7 PRO 350 with 32 GB of memory and NPU driver 32.0.20102.4480.
- With the default context of 4,096 tokens, about 4.5 GB of free memory for LFM3-1.7B, 5.5 GB for Qwen3-1.7B and 8.0 GB for Qwen3.5-4B. `--draft` needs 0.6 GB more.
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

`download.py` fetches the weights and the tokenizer (1.1 GB) and the prebuilt NPU kernels and `engine.dll` from the [releases](https://github.com/tomhda/HIJU/releases). To compile them yourself, see [Build from source](#build-from-source).

To use speculative decoding, also download the draft model [LFM3-1.7B-DFlash2](https://huggingface.co/LiquidAI/LFM3-1.7B-DFlash2-GGUF) (Q4_0, 232 MB):

```powershell
.venv\Scripts\python download.py --draft
```

For Qwen3-1.7B, download its weights, tokenizer and prebuilt files (1.1 GB):

```powershell
.venv\Scripts\python download.py qwen3
```

For Qwen3.5-4B, download its weights, MTP layer, tokenizer and prebuilt files (3.0 GB):

```powershell
.venv\Scripts\python download.py qwen3.5
```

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

### Accuracy check

```powershell
.venv\Scripts\python -m pip install -r requirements-check.txt
.venv\Scripts\python check_model.py
```

`check_model.py qwen3` checks Qwen3-1.7B, and `check_model.py qwen3.5` checks Qwen3.5-4B.

## Build from source

The build needs [Build Tools for Visual Studio](https://visualstudio.microsoft.com/downloads/) with the "Desktop development with C++" workload, and a folder whose path has only ASCII characters and no spaces.

```powershell
.venv\Scripts\python -m pip install -r requirements-build.txt
.venv\Scripts\python build.py
```

`requirements-build.txt` installs the compilers for the NPU, [mlir-aie](https://github.com/Xilinx/mlir-aie) 1.5.0 and [Peano](https://github.com/Xilinx/llvm-aie) (634 MB to download, 1.8 GB installed). `build.py` fetches the [XRT](https://github.com/Xilinx/XRT) SDK (71 MB) and replaces the files in `build/` in about 50 seconds. `build.py qwen3` writes the files for Qwen3-1.7B to `build/qwen3/`, and `build.py qwen3.5` those for Qwen3.5-4B to `build/qwen3.5/`. The argument is the name of a file in [`configs/`](configs): see [Model configurations](docs/how-it-works.md#model-configurations).

## License

The code is available under the [MIT License](LICENSE). [NOTICE](NOTICE) lists the third-party code in the prebuilt files. The weights, the draft model and the tokenizer of LFM3-1.7B are distributed by Liquid AI under the [LFM Open License v1.0](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/main/LICENSE). [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) and its GGUF file by Unsloth are available under the Apache License 2.0. The same license applies to [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B), its [GGUF file](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF) by Unsloth and the [GGUF file of its MTP layer](https://huggingface.co/ggml-org/Qwen3.5-4B-GGUF) by ggml-org.
