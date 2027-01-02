# Benchmarks

[Usage](../README.md) · [How it works](how-it-works.md) · [日本語](ja/benchmarks.md)

We ran the benchmarks on a Ryzen AI 7 PRO 350 with integrated Radeon 860M graphics and 32 GB of memory, with Windows 11 and NPU driver 32.0.20102.4480. Unless stated otherwise, the NPU ran in Performance mode. HIJU, Artlite and FastFlowLM were measured in separate sessions.

## Performance

### LFM3-1.7B

All configurations except FastFlowLM used the same Q4_0 GGUF file.

**Prefill**

Each cell shows the time to process the prompt and the corresponding input tokens per second. Prefill starts when the engine receives the input tokens and ends when the logits for the first output token are ready. HIJU and Artlite results are medians of six runs per input length, and FastFlowLM results are medians of nine.

| Tokens | HIJU<br>NPU | HIJU + DFlash2<br>NPU | [Artlite](https://github.com/artlite-project/artlite) 7fdc7cc<br>NPU | FastFlowLM 1.0.18<br>NPU | llama.cpp b13721<br>CPU | llama.cpp b13721<br>integrated GPU (Vulkan) |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 56 ms<br>2,290 tok/s | 56 ms<br>2,280 tok/s | **40 ms**<br>3,200 tok/s | 71 ms<br>1,790 tok/s | 517 ms<br>248 tok/s | 192 ms<br>667 tok/s |
| 512 | 93 ms<br>5,510 tok/s | 92 ms<br>5,540 tok/s | **78 ms**<br>6,540 tok/s | 83 ms<br>6,170 tok/s | 1,919 ms<br>267 tok/s | 592 ms<br>865 tok/s |
| 1,024 | 141 ms<br>7,270 tok/s | 170 ms<br>6,020 tok/s | 138 ms<br>7,410 tok/s | **131 ms**<br>7,800 tok/s | 3,880 ms<br>264 tok/s | 1,171 ms<br>874 tok/s |
| 3,500 | **448 ms**<br>7,820 tok/s | 452 ms<br>7,750 tok/s | 480 ms<br>7,290 tok/s | 476 ms<br>7,350 tok/s |  |  |

With DFlash2 and 1,024 tokens, three of the six runs took 194–211 ms and the others 145–146 ms.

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

**CPU load (cores)**

CPU load is the process CPU time divided by elapsed time across prefill and generation. A value of 0.5 means the process used half a CPU core on average.

| Task (input tokens) | HIJU | HIJU + DFlash2 | Artlite 7fdc7cc |
|---|---:|---:|---:|
| Short question (17–26) | 0.26 | 1.04 | 0.11 |
| Summary (512) | 0.44 | 1.20 | 0.13 |
| Summary (1,024) | 0.54 | 1.50 | 0.14 |
| Summary (3,500) | 0.62 | 1.93 | 0.12 |
| Typo correction (416) | 1.00 | 1.55 | 0.14 |
| Attribute rename (986) | 1.83 | 1.67 | 0.14 |

**Measurement settings**

- Each prompt ran twice with HIJU and Artlite. All runs used greedy decoding, with reasoning disabled and no repetition penalty. For answers shorter than 200 tokens, we used the measured decode speed to estimate the time for 200 output tokens.
- The HIJU + DFlash2 column used speculative decoding with DFlash2 (`--draft`) for every answer. When `chat.py` expects DFlash2 to be slower, as in the 3,500-token summary, it generates the answer in the same way as HIJU alone.
- FastFlowLM ran `lfm3:1.7b` or `lfm3-dspark:1.7b` with DSpark, with three runs per prompt. The second table shows the medians. Timings came from the API responses.

**Speculative decoding with DFlash2**

We ran the same 42 prompts once with DFlash2 and once without it on HIJU v0.1.0, using the default sampling settings in `chat.py` and a limit of 400 output tokens per answer. For each category, decode speed in tokens/s is the total number of generated tokens divided by total generation time. Parentheses show the lowest and highest speeds for individual answers.

| Answer | Questions | Without DFlash2 | With DFlash2 | Tokens per forward pass with DFlash2 |
|---|---:|---:|---:|---:|
| Explanations in Japanese | 8 | 80 (78–82) | 99 (81–116) | 2.60 |
| Explanations in English | 4 | 79 (75–82) | 137 (126–174) | 3.59 |
| Code | 4 | 81 (78–84) | 191 (170–249) | 5.11 |
| Summaries, prompts of 492–1,006 tokens | 3 | 85 (80–93) | 124 (122–126) | 3.58 |
| Corrections, prompts of 416–986 tokens | 3 | 238 (145–465) | 552 (484–729) | 15.59 |
| Questions in Japanese, reasoning enabled | 4 | 78 (75–81) | 139 (134–143) | 3.60 |
| GSM8K, reasoning enabled | 8 | 97 (88–113) | 238 (171–394) | 6.19 |
| MT-Bench, reasoning enabled | 8 | 80 (76–84) | 133 (114–179) | 3.56 |
| All | 42 | 87 | 149 | 3.96 |

- The CPU load is 0.5 cores without and 1.1 cores with DFlash2.
- The number of tokens emitted per forward pass depends on the task. With DFlash2, the engine averaged 2.60 tokens per pass for Japanese explanations and 5.11 for code.

**Conversations**

We followed a prompt of about 725 tokens with two short questions. On the second and third turns, `Engine.read()` reused the shared conversation history and processed only 24–39 new tokens per turn.

| Reasoning | Turn | Tokens in the context | Tokens processed | Time (s) |
|---|---:|---:|---:|---:|
| Disabled | 1 | 726 | 726 | 0.12 |
| Disabled | 2 | 785 | 25 | 0.04 |
| Disabled | 3 | 844 | 24 | 0.04 |
| Enabled | 1 | 725 | 725 | 0.12 |
| Enabled | 2 | 764 | 39 | 0.05 |
| Enabled | 3 | 802 | 38 | 0.05 |

**Memory**

Loading the model with a context length of 4,096 reduced the free physical memory of the PC by 4.51 GB (10⁹ bytes).

### Qwen3-1.7B

HIJU loaded a Q4_0 GGUF file, and FastFlowLM loaded its own file for `qwen3:1.7b`.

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

HIJU and Artlite loaded the same Q4_0 GGUF file, and FastFlowLM loaded its own file for `qwen3.5:4b`. HIJU used the multi-token prediction (MTP) layer of the model for speculative decoding.

**Prefill**

Each cell shows the time to process the prompt and the corresponding input tokens per second.

| Tokens | HIJU<br>NPU | Artlite 0cb971a<br>NPU | FastFlowLM 1.0.18<br>NPU |
|---:|---:|---:|---:|
| 23–25 | 181 ms<br>133 tok/s | **83 ms**<br>288 tok/s | 193 ms<br>124 tok/s |
| 128 | 183 ms<br>700 tok/s | **120 ms**<br>1,070 tok/s | 166 ms<br>769 tok/s |
| 512 | 228 ms<br>2,250 tok/s | 261 ms<br>1,960 tok/s | **206 ms**<br>2,480 tok/s |
| 1,024 | **395 ms**<br>2,590 tok/s | 450 ms<br>2,280 tok/s | 520 ms<br>1,970 tok/s |
| 3,000 | **1,205 ms**<br>2,490 tok/s | 1,293 ms<br>2,320 tok/s | 1,307 ms<br>2,300 tok/s |

**End-to-end time and decode speed**

The first line in each cell includes both prompt processing and generation. The second line measures generation alone.

| Prompt | Answer | HIJU | Artlite 0cb971a | FastFlowLM 1.0.18 |
|---|---|---:|---:|---:|
| Question, 23–25 tokens | Explanation, 200 tokens | **4.60 s**<br>45 tok/s | 6.73 s<br>30 tok/s | 9.80 s<br>21 tok/s |
| Document, 128 tokens | Summary, 200 tokens | **4.56 s**<br>46 tok/s | 5.90 s<br>35 tok/s | 9.88 s<br>21 tok/s |
| Document, 512 tokens | Summary, 200 tokens | **4.51 s**<br>47 tok/s | 6.30 s<br>33 tok/s | 9.49 s<br>22 tok/s |
| Document, 1,024 tokens | Summary, 200 tokens | **4.69 s**<br>47 tok/s | 6.20 s<br>35 tok/s | 10.26 s<br>21 tok/s |
| Document, 3,000 tokens | Summary, 200 tokens | **5.53 s**<br>46 tok/s | 7.01 s<br>35 tok/s | 11.31 s<br>20 tok/s |

- Each value is the mean of an English and a Japanese prompt, with greedy decoding and reasoning disabled.
- Artlite predicted tokens from the context. It did not start with the MTP file of this model.
- FastFlowLM also has `qwen3.5-dflash2:4b`, a version with a draft model. It did not complete the benchmark on our PC because of NPU timeouts.

**Runs and CPU load of HIJU**

This table has the same prompts and answers of 200 tokens. A run includes the prediction of the MTP layer.

| Input tokens | Tokens per run | Time per run (ms) | Decode speed (tok/s) | CPU load in prefill (cores) | CPU load in decode (cores) |
|---|---:|---:|---:|---:|---:|
| Question (23–25) | 1.73 | 38.2 | 45 | 3.0 | 0.27 |
| Summary (128) | 1.73 | 37.9 | 46 | 2.2 | 0.27 |
| Summary (512) | 1.78 | 38.0 | 47 | 4.4 | 0.28 |
| Summary (1,024) | 1.78 | 38.2 | 47 | 5.2 | 0.26 |
| Summary (3,000) | 1.81 | 39.1 | 46 | 5.8 | 0.24 |

With context reuse, the first token of the answer to a short follow-up question took 0.21 to 0.23 s after conversations of 512 to 3,000 tokens. Without reuse, it took 0.34 s after 512 tokens and 1.39 s after 3,000. For these measurements, the NPU was in Default mode.

Loading the model with a context length of 4,096 reduced the free physical memory by 8.0 GB.

### H2O-Lightning-4B

The requests went through the official API server of the model, the shim, and the NPU was in Default mode. The comparison is our [port of the model](https://github.com/tomhda/h2o-lightning-4b-ryzen-ai-npu) that uses Ryzen AI Software 1.9.0.

**Response time**

| Request | HIJU | Ryzen AI Software |
|---|---:|---:|
| 12 questions about a 1280×800 screenshot | **0.85 s** | 4.96 s |
| 3 or 4 bounding boxes in a 1280×800 or 1920×1080 screenshot | **3.99 s** | 16.9 s |

Each value is the median time per request for screenshots of 11 public web pages. The port ran in its mode 5 for the questions and with its default settings for the boxes.

**Response time of HIJU by request and screenshot**

| Request | Median time (s) |
|---|---:|
| 12 questions, web pages, 1280×800 | 0.85 |
| 12 questions, web pages, 1920×1080 | 2.68 |
| 12 questions, office and IT tools | 0.94 |
| 3 or 4 bounding boxes, web pages, 1280×800 | 3.47 |
| 3 or 4 bounding boxes, web pages, 1920×1080 | 4.27 |

Of the 0.85 s for 12 questions, the vision encoder took 0.19 s and the prefill 0.59 s.

The model scales a screenshot of 1920×1080 to 1696×960. If the highest probability of an answer is below 0.80, the shim asks again with the image at 1920×1088. This second pass is included in the times.

The vision encoder took these times for an image, including the work of the CPU:

| Image size | Tokens | Time (ms) |
|---|---:|---:|
| 1280×800 | 1,000 | 166 |
| 1536×736 | 1,104 | 197 |
| 1568×736 | 1,127 | 201 |
| 1536×768 | 1,152 | 204 |
| 1696×960 | 1,590 | 317 |
| 1920×1088 | 2,040 | 415 |

`serve.py` reduced the free physical memory by 9.5 GB.

### pplx-decider-flash-v1.2

The NPU was in Default mode. The comparison is our [port of the model](https://github.com/tomhda/pplx-decider-flash-v1.2-ryzen-ai-npu) that uses Ryzen AI Software 1.9.0, with its fast prefill option.

**Response time**

| Request | HIJU | Ryzen AI Software |
|---|---:|---:|
| 12 questions about a 1280×800 screenshot | **0.87 s** | 3.12 s |
| 12 questions about a 1920×1080 screenshot | **1.26 s** | 5.46 s |

Each value is the median time of `decide()` for screenshots of 11 public web pages. It includes the vision encoder. The requests have 1,545 tokens with a 1280×800 and 2,135 with a 1920×1080 screenshot.

Of the 0.87 s, the vision encoder took 0.17 s and the language model 0.69 s. For the larger screenshots, it was 0.34 s and 0.90 s.

**Response time of HIJU with one question per request**

The [model card](https://huggingface.co/perplexity-ai/pplx-decider-flash-v1.2#when-to-group-questions) recommends this by default. The vision encoder runs only for the first request about an image.

| Requests | One request, median (s) | 12 requests about a screenshot, median (s) |
|---|---:|---:|
| Text only, about 105 tokens | 0.16 | – |
| Web pages, 1280×800 | 0.50 | 6.23 |
| Web pages, 1920×1080 | 0.70 | 8.90 |
| Office and IT tools | 0.50 | 6.35 |

With all 12 questions in one request, the median for the screenshots of office and IT tools was 0.93 s.

`serve.py pplx` reduced the free physical memory by 5.9 GB.

## Accuracy

To check a model on your PC:

```powershell
.venv\Scripts\python -m pip install -r requirements-check.txt
.venv\Scripts\python check_model.py
```

For Qwen3-1.7B, run `check_model.py qwen3`, and for Qwen3.5-4B `check_model.py qwen3.5`.

### LFM3-1.7B

[`check_model.py`](../check_model.py) compares the logits with the LFM3 layers of transformers, computed in float32 with the weights of the same GGUF file. It uses four prompts of 19 to 442 tokens with 232 tokens generated greedily after them, and a context of 4,000 tokens with 40 generated tokens.

| Processing | Positions | Same argmax | Relative L2 error of the 50 largest logits | Relative L2 error of all logits |
|---|---|---:|---:|---:|
| Decode only | 232 generated tokens | 232 / 232 | | |
| Decode only | All 744 positions | 736 / 744 | | 0.21–0.24 (every 8th position) |
| `Engine.follow()` | 232 generated tokens, passed as predictions | 232 / 232 | | |
| Prefill, then decode | 195 positions from the end of the prompts with 19–30 tokens | 195 / 195 | 0.0010 | 0.23 |
| Prefill, then decode | 41 positions from the end of the prompt with 442 tokens | 41 / 41 | 0.0052 | 0.21 |
| Prefill, 100 tokens at a time | Every 100th position up to 4,000, and 40 generated tokens | 78 / 80 | 0.0055 | 0.15 |

Errors are medians per prompt. Most of the error of all logits comes from the approximation of the logits that are not recomputed. It uses 2-bit weights of the output layer, and 4-bit weights in `Engine.follow()` and at the end of a prefill with 66 tokens or more.

Prefill with more than 64 tokens is less accurate than with up to 64 tokens, because the inputs of its matrix products have 8-bit mantissas. The largest error of the 50 largest logits is 0.010 with the 442-token prompt and 0.025 in the context of 4,000 tokens.

The prefill test first processes other tokens and returns to a saved state, which covers context reuse. All 8 differences with decode only are in the 442-token prompt. The reference logits of the two tokens differ by at most 0.40, and by at most 0.089 at the two positions in the context of 4,000 tokens. In that prompt, rounding only the inputs of matrix products to bfloat16 in transformers changes the argmax at 7 positions, with a median relative L2 error of 0.0039.

### Qwen3-1.7B

`check_model.py qwen3` runs the same comparison with the Qwen3 layers of transformers and four prompts of 19 to 621 tokens.

| Processing | Positions | Same argmax | Relative L2 error of the 50 largest logits | Relative L2 error of all logits |
|---|---|---:|---:|---:|
| Decode only | 232 generated tokens | 232 / 232 | | |
| Decode only | All 921 positions | 918 / 921 | | 0.24–0.41 (every 8th position) |
| `Engine.follow()` | 232 generated tokens, passed as predictions | 232 / 232 | | |
| Prefill, then decode | 195 positions from the end of the prompts with 19–29 tokens | 195 / 195 | 0.0044–0.0063 | 0.23 |
| Prefill, then decode | 41 positions from the end of the prompt with 621 tokens | 41 / 41 | 0.025 | 0.24 |
| Prefill, 100 tokens at a time | Every 100th position up to 4,000, and 40 generated tokens | 80 / 80 | 0.0068 | 0.20 |

At the three positions with a different argmax, the reference logits of the two tokens differ by at most 0.0031. The largest error of the 50 largest logits is 0.052 with the 621-token prompt and 0.060 in the context of 4,000 tokens.

### Qwen3.5-4B

`check_model.py qwen3.5` uses the Qwen3.5 layers of transformers and four prompts of 19 to 590 tokens. The reference has the Q5_K and Q4_1 weights of the GGUF file. The predictions of the MTP layer are not used, and `Engine.follow()` receives one token of the answer at a time as the prediction.

| Processing | Positions | Same argmax | Relative L2 error of the 50 largest logits | Relative L2 error of all logits |
|---|---|---:|---:|---:|
| Decode only | 232 generated tokens | 232 / 232 |  |  |
| Decode only | All 886 positions | 876 / 886 |  | 0.28–0.38 (every 8th position) |
| `Engine.follow()` | 232 generated tokens, passed as predictions | 230 / 232 |  |  |
| Prefill, then decode | 195 positions from the end of the prompts with 19–25 tokens | 194 / 195 | 0.0028–0.0041 | 0.27–0.29 |
| Prefill, then decode | 41 positions from the end of the prompt with 590 tokens | 41 / 41 | 0.006 | 0.30 |
| Prefill, 100 tokens at a time | Every 100th position up to 4,000, and 40 generated tokens | 78 / 80 | 0.008 | 0.32 |

At 12 of the 14 positions with a different argmax, the reference logits of the two tokens differ by at most 0.73. The differences at the other two are 1.3 and 3.3. Both are spaces behind a colon in the table of the 590-token prompt, where the logits are sensitive to rounding. In six runs of transformers with simulated rounding errors of a similar size, the argmax changed at 9 to 18 of the first 556 positions of this prompt. It changed at these two positions in five and two of the runs.

The largest error of the 50 largest logits is 0.016 with the 590-token prompt and 0.34 in the context of 4,000 tokens.

### H2O-Lightning-4B

The test set has 12 questions for each of 100 screenshots: 11 public web pages in two sizes, and 78 unpublished screenshots of office and IT tools. 1,105 of the 1,200 questions have a defined correct answer. BF16 is the official model in PyTorch on the CPU. The port is [h2o-lightning-4b-ryzen-ai-npu](https://github.com/tomhda/h2o-lightning-4b-ryzen-ai-npu) with Ryzen AI Software 1.9.0. All configurations use causal attention.

| Correct answers | HIJU | Port | BF16 |
|---|---:|---:|---:|
| Web pages, 1280×800 | 123 / 126 | 121 / 126 | 124 / 126 |
| Web pages, 1920×1080 | 123 / 126 | 121 / 126 | 123 / 126 |
| Office and IT tools | 837 / 853 | 839 / 853 | 839 / 853 |
| All | 1,083 / 1,105 | 1,081 / 1,105 | 1,086 / 1,105 |

HIJU gave the same answer as BF16 to 1,181 of the 1,200 questions.

The bounding box test has 76 questions about the 22 screenshots of web pages: 54 about visible elements and 22 about elements that are not there. The reference boxes were drawn by hand. An answer without a box counts as an IoU of 0. The Brier score measures the probability that the element is visible; lower is better.

| | HIJU | Port | BF16 |
|---|---:|---:|---:|
| IoU ≥ 0.5 | 49 / 54 | 50 / 54 | 50 / 54 |
| Mean IoU | 0.847 | 0.845 | 0.859 |
| Brier score | 0.019 | 0.033 | 0.020 |

The next table compares the output of the vision encoder with a float32 computation for one screenshot of each size.

| Image size | Relative L2 error per token, median | 90th percentile |
|---|---:|---:|
| 1280×800 | 4.4% | 9.9% |
| 1536×736 | 4.8% | 15.3% |
| 1568×736 | 5.4% | 22.8% |
| 1696×960 | 7.9% | 27.4% |

### pplx-decider-flash-v1.2

The test set has the same screenshots and 1,105 questions as that of [H2O-Lightning-4B](#h2o-lightning-4b-1). BF16 is the official model in PyTorch on the CPU. The port is [pplx-decider-flash-v1.2-ryzen-ai-npu](https://github.com/tomhda/pplx-decider-flash-v1.2-ryzen-ai-npu) with Ryzen AI Software 1.9.0.

With the 12 questions about a screenshot in one request:

| Correct answers | HIJU | Port | BF16 |
|---|---:|---:|---:|
| Web pages, 1280×800 | 126 / 126 | 124 / 126 | 126 / 126 |
| Web pages, 1920×1080 | 126 / 126 | 126 / 126 | 126 / 126 |
| Office and IT tools | 820 / 853 | 808 / 853 | 822 / 853 |
| All | 1,072 / 1,105 | 1,058 / 1,105 | 1,074 / 1,105 |

HIJU gave the same answer as BF16 to 1,181 of the 1,200 questions. In half of the questions, no probability differed by more than 0.006.

With one question per request:

| Correct answers | HIJU | Port |
|---|---:|---:|
| Web pages, 1280×800 | 124 / 126 | 125 / 126 |
| Web pages, 1920×1080 | 125 / 126 | 123 / 126 |
| Office and IT tools | 834 / 853 | 828 / 853 |
| All | 1,083 / 1,105 | 1,076 / 1,105 |

### Benchmarks with LFM3-1.7B

The table compares the number of correct answers with the original model without quantization: the BF16 weights of LFM3-1.7B, computed by transformers in float32. Greedy decoding, no repetition penalty, reasoning disabled.

| Benchmark | Questions | Original model | HIJU | Difference (95% confidence interval) |
|---|---:|---:|---:|---:|
| JMMLU | 1,508 | 537 (35.6%) | 559 (37.1%) | +1.5 points (−0.4 to +3.3) |
| GSM8K | 150 | 116 (77.3%) | 115 (76.7%) | −0.7 points (−6.4 to +5.1) |

- **JMMLU**: every fifth of the 7,536 test questions, without examples. The answer is the choice from A to D with the largest logit. On all 7,536 questions, HIJU answers 2,904 correctly (38.5%).
- **GSM8K**: the first 150 test questions. The last number of an answer of up to 512 tokens is graded.

Neither difference is statistically significant. The lower end of the interval for JMMLU is −0.4 points. The interval for GSM8K is wide because of the small number of questions.

**With DFlash2.** `Engine.follow()` computes the tokens of the answer instead of `Engine.step()`. The predictions do not affect which tokens are drawn. The two programs round differently, so the answers can differ.

| Benchmark | Answers | Without DFlash2 | With DFlash2 | Difference (95% confidence interval) |
|---|---:|---:|---:|---:|
| JMMLU | 1,508 | 559 (37.1%) | 559 (37.1%) | 0 |
| GSM8K | 150 | 115 (76.7%) | 114 (76.0%) | −0.7 points (−3.6 to +2.3) |
| GSM8K, reasoning enabled | 300 | 283 (94.3%) | 275 (91.7%) | −2.7 points (−5.7 to +0.4) |

- **JMMLU** only uses the logits after the prompt, which are the same.
- **GSM8K with reasoning** uses the default sampling settings of `chat.py`, two random seeds for each of the 150 questions and up to 3,000 tokens per answer. The reasoning did not end within this limit in 6 answers without and 13 answers with DFlash2. They count as wrong.

The differences are not statistically significant. At 10,306 positions of answers with reasoning, the average total variation distance between the sampling probabilities and those of a float32 computation with the same weights is 0.0022 for `Engine.step()` and 0.0015 for `Engine.follow()`.
