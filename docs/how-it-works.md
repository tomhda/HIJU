# How HIJU works

[Usage](../README.md) · [日本語](ja/how-it-works.md)

This page describes HIJU with LFM3-1.7B. [Qwen3-1.7B](#qwen3-17b), [Qwen3.5-4B](#qwen35-4b) and [H2O-Lightning-4B](#h2o-lightning-4b) describe the differences with the other models.

## Division of work

LFM3-1.7B has 24 layers: 13 with a short convolution (kernel size 7) and 11 with attention.

| Device | Work |
|---|---|
| NPU | All matrix products and SiLU gates of the 24 layers, and a 2-bit output layer |
| NPU, decode and prefill with up to 64 tokens | RMSNorm, residual additions and short convolutions |
| NPU, decode | Attention with RoPE |
| NPU, prefill with more than 64 tokens | Attention |
| CPU (AVX-512) | Embedding lookup, the KV cache, and the recomputation of the largest logits |
| CPU, prefill with up to 64 tokens | Attention with RoPE |
| CPU, prefill with more than 64 tokens | RMSNorm, residual additions, short convolutions and RoPE |

In decode, one NPU run is a complete forward pass for two consecutive tokens. In prefill with up to 64 tokens, a run covers everything from the output of one attention layer to the input of the next, and a forward pass for 32 tokens takes 12 runs. Prefill with more than 64 tokens takes 3 runs per layer for 128 or 256 tokens.

## Files

| Path | Contents |
|---|---|
| [`npu/decode.cc`](../npu/decode.cc) | AIE2P kernels for decode |
| [`npu/prompt.cc`](../npu/prompt.cc) | AIE2P kernels for prefill with up to 64 tokens |
| [`npu/prefill.cc`](../npu/prefill.cc) | AIE2P kernels for prefill with more than 64 tokens |
| [`npu/product.py`](../npu/product.py), [`npu/prefill_product.py`](../npu/prefill_product.py), [`npu/prefill_chain.py`](../npu/prefill_chain.py) | Generate the assembly of the prefill matrix products from modulo schedules |
| [`npu/simd.h`](../npu/simd.h), [`npu/pair.h`](../npu/pair.h), [`npu/weights.h`](../npu/weights.h), [`npu/layout.h`](../npu/layout.h) | Operations and data layouts shared by the kernels and the host |
| [`configs/`](../configs) | Layer sequence, dimensions, files, special tokens and chat template of each model |
| [`npu/shape.py`](../npu/shape.py) | Derives the constants of the kernels and the engine and the sizes of the instruction streams from a configuration |
| [`npu/model.h`](../npu/model.h) | Dimensions in the units of the kernels |
| [`npu/decode_graph.py`](../npu/decode_graph.py), [`npu/prompt_graph.py`](../npu/prompt_graph.py), [`npu/prefill_graph.py`](../npu/prefill_graph.py) | Core placement, data movement and instruction streams (mlir-aie) |
| [`engine/engine.cpp`](../engine/engine.cpp) | GGUF loader, weight layout, XRT runs, attention |
| [`engine/prefill.h`](../engine/prefill.h) | Host side of the prefill with more than 64 tokens |
| [`engine/draft.h`](../engine/draft.h) | Host side of the draft model |
| [`engine/check.h`](../engine/check.h) | Checks of the NPU results |
| [`engine/lfm3.py`](../engine/lfm3.py) | Python binding |
| [`npu/qwen35/`](../npu/qwen35), [`npu/qwen35_shape.py`](../npu/qwen35_shape.py) | AIE2P kernels, data movement and instruction streams for Qwen3.5-4B |
| [`engine/qwen35.cpp`](../engine/qwen35.cpp), [`engine/qwen35_prefill.h`](../engine/qwen35_prefill.h), [`engine/qwen35_weights.h`](../engine/qwen35_weights.h), [`engine/qwen35.py`](../engine/qwen35.py) | Host side and Python binding for Qwen3.5-4B |
| [`npu/vision/`](../npu/vision), [`engine/vision.cpp`](../engine/vision.cpp), [`engine/vision.py`](../engine/vision.py) | NPU programs, host side and Python binding for the vision encoder of H2O-Lightning-4B |
| [`engine/h2o.py`](../engine/h2o.py), [`engine/boxes.py`](../engine/boxes.py), [`serve.py`](../serve.py) | Several questions in one prefill, bounding boxes and the HTTP server for H2O-Lightning-4B |
| [`convert.py`](../convert.py), [`engine/vision_weights.py`](../engine/vision_weights.py) | Quantization of H2O-Lightning-4B |

## Decode

Decode uses 32 cores: two sets of 16 cores compute one token each, for two consecutive tokens. One run covers all 24 layers and the output layer.

- Each of the two MM2S channels of a shim tile sends weights to the two cores with the same rows, one in each set. The 16 cores of a set divide the rows of every matrix in units of 32. Each weight stream starts at a multiple of 512 KB.
- The weight stream also carries descriptions of the next operations, normalization weights and convolution states. A single xclbin therefore runs every layer.
- In each set, four neighboring cores collect their results through shared memory. One memory tile joins the four groups and broadcasts them to all cores of the set and to the host. Every core keeps the complete residual stream and builds the input of the next product itself.
- The short convolution of the second token needs the new state of the first one. The two cores with the same rows are vertical neighbors and pass this state through shared memory.
- Each of the 16 streams alternates between the weights of a layer and its keys and values. The instruction stream repeats the same transfers for every pair of an attention layer over the whole context and one with a sliding window, and advances the addresses. The weights are in one buffer of 916 MB.
- The host writes marks into the result buffer and continues as soon as the NPU has overwritten them. When the results of the last layer have arrived, it verifies them and updates the KV cache and the convolution states while the NPU computes the output layer.

### Attention

- In each set of 16 cores, four cores share one of the 4 key and value heads. Each reads every fourth block of 32 positions and computes all four query heads for them.
- The cores compute the RMSNorm of the queries and keys, RoPE, softmax and the sigmoid of the gates. For the current tokens, they use float32 keys and values.
- The KV cache is the one that the prefill with more than 64 tokens reads. Keys and values are each the sum of two bfp16 values, and a block of 32 positions takes 18,432 bytes. The host converts new keys and values to this format after each run.
- The host updates the length of the transfers in the instruction stream every 128 tokens. In layers with a sliding window, the cores read from the multiple of 128 positions before the start of the window and set the weights outside the window to 0.

### Two tokens at once

`Engine.step()` uses the same weights to process the current token and a prediction for the next token in parallel. If the prediction is correct, the next call returns the logits already computed for that token. Otherwise, the engine overwrites the predicted token’s KV cache entries and convolution state as it processes the actual token.

The prediction looks for the last 3 tokens, then for the last 2 and the last one, in the tokens seen so far, and takes the token that followed the most recent match. The search covers the prompt, the generated tokens and earlier contexts. If recent predictions were right too rarely to save time, the engine computes a single token.

The logits of two tokens computed at once differ from those of single tokens by rounding. The keys and values of the first of the two tokens are float32 values in the same run, but rounded to bfp16 in later runs. A wrong prediction does not affect later logits. [`check_two.py`](../check_two.py) verifies this.

### Repeated text

`Engine.follow()` verifies up to 31 predicted tokens in one forward pass. `chat.py` uses it for answers that repeat parts of the context, such as a corrected text or program: `Copies` looks for the last 4 or more tokens in the context and predicts the tokens that followed them.

- The forward pass uses the prefill program for 32 tokens, which also returns the residual after the last layer.
- The output layer for these tokens is quantized to 4 bits and takes 3 more runs of the same program. The CPU recomputes the largest logits with the Q6_K weights. The weights for these runs take 216 MB.
- The CPU draws a token at every position with repetition penalty, top-k and temperature, from the logits after the preceding tokens. The predictions are accepted up to the first one that differs from the drawn token. The KV cache and the convolution states continue from the last accepted token.
- The number of predictions depends on how many were right recently. If they are not expected to save time, `chat.py` uses `Engine.step()`.

### Draft model

With `--draft`, `chat.py` uses speculative decoding with [DFlash2](https://huggingface.co/LiquidAI/LFM3-1.7B-DFlash2), a draft model with 5 layers that predicts a block of 15 tokens in one forward pass. Its inputs are the residuals after layers 2, 6, 10, 18 and 22 of LFM3-1.7B, counted from 0.

- The matrix products, convolutions, feed-forward blocks and RMSNorm of the draft model run on the NPU, in the same xclbin as the forward pass of `Engine.follow()`. The attention runs on the CPU.
- A prediction consists of 6 NPU runs, with the attention between them. Each run returns the values that the next one needs to the host. Another program can use the NPU between two runs, and the core memories lose their contents then.
- `Engine.guesses()` arranges the 15 most probable predictions as a tree. `Engine.follow()` verifies all branches in one forward pass and accepts the longest one that matches the drawn tokens.
- Prefill with up to 64 tokens and `Engine.follow()` extract the residuals on the NPU. Prefill with more than 64 tokens takes them from the CPU, which holds the residual stream there.
- `chat.py` uses the predictions from repeated text instead when they have recently been right more often.
- When `Engine.step()` is expected to be faster than DFlash2, `chat.py` generates the rest of the answer with `Engine.step()`. A prediction and its verification take longer with more tokens in the context, because the CPU computes the attention. The estimate uses the context length and the number of predictions that were recently right. With the average of 2.6 correct predictions, the threshold is about 3,200 tokens. `chat.py` decides again for the next question.

The accepted tokens do not depend on the predictions: they are the ones that `Engine.follow()` returns without predictions. [`check_draft.py`](../check_draft.py) verifies this.

### Output layer

The NPU computes the logits of the whole vocabulary with an output layer quantized to 2 bits. The CPU then recomputes at least the 512 largest ones with the Q6_K weights of the GGUF file and a float32 input. If the 50th largest recomputed value minus 4 times the error (root mean square) is below the smallest candidate, the CPU also recomputes the logits down to that value. The other logits remain approximations from the 2-bit weights. The logits of control tokens such as `<|im_end|>` are always recomputed.

The output layer takes 74 MB of transfers per forward pass, a quarter of what one byte per value would take.

## Prefill

HIJU processes the prompt to compute the logits for the first output token. Rounding errors near the end of the prompt have the greatest effect on these logits, so HIJU uses a higher-precision path for the final tokens.

- **Without DFlash2**, HIJU uses `Engine.step()` for the last token when there are at most 65 new tokens. For longer inputs, it processes the last 32 tokens together using the same path as `Engine.follow()`.
- **With DFlash2**, HIJU always uses the latter path for the last 32 tokens, or for all new tokens if there are fewer than 32.

The number of tokens left before this final group determines which of the following two NPU programs runs. Each uses all 32 cores.

### More than 64 tokens

The program processes chunks of 128 tokens. A layer takes three runs:

1. The input projection of the short convolution, or the projections to queries, keys, values and gates
2. The output projection of the short convolution, or the attention with its output projection
3. The feed-forward block

- Two vertically adjacent cores form a pair, share a weight stream and compute 64 tokens each. Each core expands the 4-bit weights of 32 rows to bfp16 values that include the scales. The other core reads them through shared memory.
- The two pairs of a column receive the same weight stream. In a run with two chunks, each pair computes one of them with the same weights. In a run with one chunk, each pair uses its half of the stream.
- The matrix products of 256 columns, 16 in total, form a single modulo-scheduled instruction sequence without idle cycles between them. Memory tiles keep the inputs and send them again for every group of rows.
- Each pair computes the attention of one query head. It reads the keys and values from host memory in blocks of 32 positions. The host writes the number of blocks into the instruction stream before each run. Layers with a sliding window start at the first block of the window.
- Between two runs, the CPU computes RMSNorm, the residual additions, the short convolutions, RoPE and the sigmoid of the attention gates, and converts the next inputs to bfp16.
- Up to 4 runs at different steps are in progress. The CPU prepares the next step of one while the NPU computes another. With more than 256 tokens, a run contains up to two chunks.
- The last layer, a short convolution, only has to leave the states after the last 6 tokens. Runs that do not contain these tokens end with the keys and values of layer 22, or with its output if the draft model needs it. The results do not change.
- The weights for this program take 809 MB in addition to those of the other programs.

### Up to 64 tokens

Two vertically adjacent cores form a pair, and each weight transfer serves 32 tokens.

- The weights arrive in the memory of the lower core. Both cores read them from there through shared memory, and each computes 16 tokens.
- A core keeps only its own rows of the residual stream and the current input of the product.
- After every 512 columns, two stages of memory tiles join the inputs from the 16 pairs and broadcast them to the 16 cores that work on the same tokens.
- Weights are stored in blocks of 32 rows × 256 columns (4,608 bytes) with 4-bit values and bfloat16 scales. The load instructions of the core expand the values to 8 bits. This layout takes 816 MB in addition to the decode weights.
- Two batches of 32 tokens are processed concurrently, one NPU run apart. While the NPU computes one batch, the CPU computes the attention of the other. The results are bit-identical to processing one batch at a time.

## Model configurations

`configs/<model>.toml` describes a model. [`npu/shape.py`](../npu/shape.py) derives the constants of the kernels and the engine and the sizes of the instruction streams from it, and `build.py` compiles the kernels and `engine.dll` for this model. The dimensions are compile-time constants, because the kernels fill the 16 KB of program memory of a core almost completely. When `engine.dll` loads a model, it compares its own sizes with those of the instruction streams.

`shape.py` accepts these dimensions:

| | `lfm3` | `qwen3` |
|---|---|---|
| Layers | Up to 24: one or more short convolutions, then attention layers followed by one short convolution each. The attention alternates between the whole context and the sliding window. The first and the last attention cover the whole context | 3 to 64, all with attention over the whole context |
| `hidden_size` | 2,048 | 1,024 or 2,048 |
| `intermediate_size` | Multiple of 512, up to 7,680 | Multiple of 512, up to 7,680, or up to 7,168 with Q4_1 weights |
| Query heads / key and value heads | 16 / 4 with 128 dimensions | 16 / 8 with 128 dimensions |
| `vocab_size` | Multiple of 128, up to 161,280 | Multiple of 128, up to 184,320 |
| Sliding window, convolution length | 256, 7 | – |

The draft model requires the dimensions of LFM3-1.7B. The third architecture, `qwen35`, only accepts the dimensions of Qwen3.5-4B. [`configs/h2o.toml`](../configs/h2o.toml) uses it for the language model of H2O-Lightning-4B and lists the image sizes of the vision encoder under `[vision]`.

[`configs/qwen3-0.6b.toml`](../configs/qwen3-0.6b.toml) describes Qwen3-0.6B. The release has no prebuilt files for it: `download.py qwen3-0.6b` downloads the weights, and `build.py qwen3-0.6b` builds the kernels and `engine.dll`.

## Qwen3-1.7B

Qwen3-1.7B has 28 layers, all with attention over the whole context. The two prefill programs, the predictions from the context and the output layer are those described above. A forward pass takes 28 runs in prefill with up to 64 tokens.

### Attention in decode

- Two cores share one of the 8 key and value heads. Each reads every other block of 32 positions and computes both query heads for them. A block of 32 positions takes 13,824 bytes.
- The addresses in the instruction stream limit the context to 9,472 tokens.
- In many heads, most of the attention goes to the first token. The engine therefore uses float32 keys and values for the first token and subtracts the key of the second token from all keys, which does not change the attention weights but makes the values smaller. In prefill with more than 64 tokens, the CPU computes the contribution of the first token.
- A key is the sum of two bfp16 values, and a value is a single one. With a single bfp16 value for the keys as well, the relative L2 error of the attention with its output projection was 0.014 instead of 0.004.

### Q4_1 weights

The GGUF file stores `ffn_down` of the first three layers as Q4_1, whose values have an offset for every 32 columns. The engine computes the product of the offsets from the sums of 32 inputs, as 512 additional columns with the format of the Q4_0 weights.

## Qwen3.5-4B

The language model of Qwen3.5-4B has 32 layers and a hidden size of 2,560. Every fourth layer has attention over the whole context. The other 24 layers have a Gated DeltaNet, a linear attention with a state of 32 × 128 × 128 values in each layer. HIJU has separate NPU programs for this model.

| Device | Work |
|---|---|
| NPU | Matrix products, SiLU gates, the states of the Gated DeltaNets, attention, and the 2-bit output layer |
| NPU, decode | RMSNorm, residual additions, the convolutions in front of the Gated DeltaNets, and RoPE |
| CPU (AVX-512) | Embedding lookup, the KV cache, and the recomputation of the largest logits |
| CPU, decode | The input projection of the MTP layer |
| CPU, prefill | RMSNorm, residual additions, convolutions, RoPE, and the coefficients of the state updates |

### Decode

- As with the other models, one run computes two consecutive tokens with 16 cores each and covers all layers and the output layer.
- In each set, eight cores compute the Gated DeltaNets and the other eight the attention. The matrix products, the feed-forward blocks and the output layer run on all 16. A program with both the Gated DeltaNet and the attention would not fit in the 16 KB of program memory of a core.
- The states are float32 values and take 50 MB. They are part of the weight streams, and the cores write them back in the same run. While a core computes the products of a state with the new keys and queries, it adds the update of the previous run. A run therefore reads and writes every state only once, also for two tokens.
- The host tells the cores how many tokens of the previous run were accepted. The update of a rejected token is left out.
- Two cores share one of the 4 key and value heads. Each reads every other block of 32 positions and computes all four query heads for them. A block takes 27,648 bytes.

### Multi-token prediction

Qwen3.5-4B includes a multi-token prediction (MTP) layer that predicts the token after the next one. HIJU always uses it. The layer has attention and a feed-forward block, and shares the output layer with the model.

- `Engine.guesses()` returns one prediction. `Engine.follow()` computes it together with the current token and accepts it if it matches the drawn token.
- The layer runs on the NPU in the xclbin for decode. The CPU computes its input, a projection from the embedding of the next token and the last residual. A prediction takes 4 ms.
- Prefill also computes the keys and values of this layer, so its predictions use the whole prompt.
- After a rejected prediction, the engine removes its keys and values. A wrong prediction does not affect later logits.

### Prefill

- The program processes units of 256 tokens. A layer takes four runs: the input projections, the state updates or the attention, the output projection, and the feed-forward block. Up to 4 units at different steps are in progress.
- The NPU updates the states for 8 tokens at a time. The CPU computes 8 × 8 matrices that turn the products of the state before these tokens into the outputs of all 8 tokens and the new state.
- A run always computes a full unit. Prompts of 9 to 256 tokens therefore take about the same time. Decode processes the last two tokens, and all tokens of shorter prompts.

### Weights with more than 4 bits

The GGUF file stores the output projections of the Gated DeltaNets as Q5_K and `ffn_down` of the first four layers as Q4_1. The engine represents each of these matrices as the sum of two 4-bit matrices. For the Q5_K matrices, the relative L2 error of this approximation is 0.004.

## H2O-Lightning-4B

[H2O-Lightning-4B](https://huggingface.co/h2oai/h2o-lightning-4b) is based on Qwen3.5-4B. It answers a question with the probabilities of the possible answers or with a bounding box. HIJU uses its [programs for Qwen3.5-4B](#qwen35-4b) for the language model and a separate NPU program for the vision encoder.

| Device | Work |
|---|---|
| NPU | The whole vision encoder, and the same work in the language model as with Qwen3.5-4B |
| CPU | Scaling of the image and order of its patches, the logits of the possible answers, and the JSON grammar of bounding boxes |

The official shim builds the prompts and sends each question of a request separately. [`serve.py`](../serve.py) provides the parts of the vLLM API that the shim uses, and processes the questions that arrive together in one prefill.

### Vision encoder

The vision encoder has 24 layers with a hidden size of 1,024. It divides an image into patches of 16×16 pixels, and its merger turns 2×2 patches into one token. An image of 1280×800 pixels has 4,000 patches and 1,000 tokens.

- An image takes 26 runs of one xclbin: the patch embedding, the 24 layers and the merger. All intermediate results stay in buffers of the NPU.
- In a matrix product, a core holds the weights of 128 rows and 256 columns, and all patches pass through it. The four cores of a column add their sums over the cascade.
- The attention covers all patches. For the first 4,096 queries, every core reads all keys. The remaining queries are processed 1,024 at a time, and the four cores of a column share the keys.
- The instruction streams depend on the number of patches. `build.py` generates them for each image size.

The weights, queries, keys and values are bfp16. [`engine/vision_weights.py`](../engine/vision_weights.py) reduces the quantization error in three ways:

- All layers read the residual stream through a LayerNorm, so an orthogonal matrix can mix its channels without changing the result. The script groups channels that are large at the same patches by eight and multiplies each group by a Hadamard matrix.
- The weights are rounded with GPTQ, adapted to groups of eight values with a shared exponent. The statistics come from the calibration images.
- The biases compensate the mean of the remaining error.

### Several questions in one prefill

The prompts of a request start with the same text and image. The engine processes this shared prefix once.

- The rest of each prompt is padded to a multiple of 8 tokens, and the questions are packed into the same units of 256 tokens.
- The attention of a question covers the shared prefix and the tokens of this question.
- The states of the Gated DeltaNets after the prefix stay unchanged in memory. For each question, the cores add the updates of its own preceding tokens.
- The CPU computes the logits of the possible answers from the last residual and the Q6_K rows of the output layer. The output layer on the NPU is not used.
- The engine keeps the last three prefixes. Later questions about the same image start after the prefix.

A question can have up to 88 tokens after the prefix. If one is longer, the questions are processed one at a time.

### Bounding boxes

The shim requests a JSON object such as `{"bbox_2d": [120, 48, 310, 96]}` with coordinates from 0 to 1,000, and the probability that the element is visible. Both prompts are processed in the same prefill.

- The engine copies the shared prefix to the context of the decoder and processes the rest of the prompt together with the constant start of the answer, `{"bbox_2d": [`. The decode program of Qwen3.5-4B generates the numbers.
- Only tokens that continue a valid object are candidates.
- A run computes two tokens. The second one is a prediction from the numbers so far and the syntax of the object, and is discarded if it is wrong. The MTP layer is not used.

### Quantization

`convert.py` quantizes the language model to Q4_0 with llama.cpp and an importance matrix from 80 chunks of 512 tokens. The output projections of the Gated DeltaNets are Q5_K, and the small projections for their coefficients α and β are Q8_0.

## Context reuse

`Engine.read()` compares its argument with the tokens in the context and processes only the tokens after the common prefix. If the context continues differently, the engine returns to the end of the previous `read()`.

The KV cache needs no copy for this, because entries before the restored position stay valid. A short convolution depends on the previous 6 tokens. `read()` therefore saves the convolution states of the 13 layers (0.7 MB) and writes them back when it returns.

Qwen3-1.7B has no convolution, so `read()` returns to the end of the common prefix.

The states of the Gated DeltaNets in Qwen3.5-4B cannot go back to an earlier position. The engine keeps the states at the end of the last prefill, and `read()` returns to this position or starts again. In prompts with more than 256 tokens, prefill stops before the tokens that open the answer, because they are not part of the context of the next question.

The chat templates of all models remove the reasoning from earlier answers. With reasoning enabled, the engine processes the previous answer again without it.

## Error detection

After a failed memory access, the NPU can return wrong results while XRT reports success. The engine therefore verifies the results during inference with Freivalds' algorithm: for a matrix product y = W x, it compares a sum of the elements of y with random signs with the product of x and the same sum of the rows of W, which is computed when the model is loaded. One dot product on the CPU verifies all rows of a group.

| Results | Verified part | Largest error in normal operation | Limit |
|---|---|---:|---:|
| Prefill with more than 64 tokens: projections and the output of the feed-forward block | Last 128 tokens: all 16 groups of rows for 4 tokens. Other chunks: one group for one token | 0.060 | 0.15 |
| Prefill with more than 64 tokens: gated values of the feed-forward block | 240 of 7,680 channels, computed on the CPU | 0.081 | 0.2 |
| Prefill with more than 64 tokens: attention | The heads of one key and value head for one token, computed on the CPU | 0.098 | 0.25 |
| Prefill with up to 64 tokens: input projection of the attention layers | All rows for one token | 0.0001 (Qwen3-1.7B: 0.0055) | 0.03 |
| Decode: input projection of the attention layers | All rows | 0.008 | 0.03 |
| Decode: attention | The query heads of one key and value head in one layer, computed on the CPU | 0.0002 (Qwen3-1.7B: 0.030) | 0.1 |
| Decode: output projection of the attention | All rows of the same layer | 0.006 (Qwen3-1.7B: 0.009) | 0.03 |
| Output layer | All rows | 0.010 | 0.04 |
| Output layer of `Engine.follow()` | All rows for one token | 0.006 | 0.02 |
| Qwen3.5-4B, prefill: keys and values of the attention layers | All rows for one token of each unit | 0.048 | 0.12 |
| Qwen3.5-4B, decode: keys and values of the attention layers | All rows | 0.011 | 0.03 |
| Qwen3.5-4B, output layer | All rows | 0.007 | 0.04 |

Errors are relative to the typical size of the sum. The largest values of prefill and `Engine.follow()` come from 8,096 prompts of JMMLU, GSM8K and other questions with LFM3-1.7B. Those of decode and the output layer come from 5,400 runs with contexts of up to 3,600 tokens. The values for Qwen3-1.7B come from 21,168 comparisons in decode and 18,004 in prefill, with contexts of up to 3,500 tokens.

In decode, the attention and its output projection are compared for one layer in every run. The layer and the key and value head change from run to run. With Qwen3-1.7B, this comparison takes 0.05 ms per token with 100 tokens in the context and 0.25 ms with 3,500.

If an error exceeds its limit or a run fails, `Engine` opens the NPU again, processes the tokens in the context again and repeats the call, up to twice. `Engine.recovered` counts these recoveries.

In a test that shifted the weights of one pair of cores in decode, the first forward pass detected all 32 cases. After recovery, the next 24 tokens were identical to those without the error in every case. In a test that overwrote the keys and values in the memory of the NPU, the engine found the error in the first run when all layers were affected. When only one layer was affected, it took 3 to 9 runs in three cases with LFM3-1.7B, and 28 and 38 runs in two cases with Qwen3-1.7B. A recovery took 2.3 s, or 14 s after a timeout of the NPU. The verification adds 6% to the prefill time with 512 tokens and at most 2% with 128, 1,024 and 3,500 tokens. In decode, the projections of the short convolutions and the feed-forward blocks are not verified. With Qwen3.5-4B, the products and states of the Gated DeltaNets, the attention and the feed-forward blocks are not verified directly, and a recovery takes about 5 s. The same applies to the language model of H2O-Lightning-4B. The results of its vision encoder are not verified; only a failed run leads to a recovery. In prefill with up to 64 tokens, the verified projection is the last matrix product of each NPU run; the other products of the run are not verified. In longer prompts, an error that affects a single pair and only tokens before the last 128 can remain undetected.

## Numerics

- The engine reads the Q4_0 weights of the GGUF file without requantization. Their scales are exactly representable in bfloat16.
- The output layer for the NPU is quantized from Q6_K to four levels (−1.5, −0.5, 0.5, 1.5) times a scale for every 64 values, which is their root mean square. The recomputation on the CPU uses the Q6_K values unchanged.
- Decode converts a 4-bit weight `q` to the bfloat16 value `128 + q` by combining it with `0x4300`. A correction from the sum of the inputs removes the offset.
- Decode rounds the inputs of matrix products to bfloat16. Prefill with up to 64 tokens represents them as the sum of two bfp16 values, which share an exponent among 8 values and have 8-bit mantissas. Prefill with more than 64 tokens uses one bfp16 value, and the core rounds the products of the 4-bit weights and their scales to bfp16. All of them accumulate in float32.
- The scales of the 4-bit weights are bfloat16 values with 8 significant bits. Almost all scales in the GGUF file of LFM3-1.7B fit in this format. Those of Qwen3-1.7B and Qwen3.5-4B have up to 11 significant bits and are rounded.
- The attention on the NPU uses bfp16 for queries, keys, values and attention weights. In the values, 8 consecutive positions share an exponent. In decode, the keys and values of LFM3-1.7B and the keys of Qwen3-1.7B are sums of two bfp16 values. The exponential function of the softmax and the sigmoid of the feed-forward gates use a float32 polynomial in decode, and bfloat16 instructions of the core in prefill with more than 64 tokens.
- Products of two float32 values are split into high and low bfloat16 parts.

When it loads LFM3-1.7B or Qwen3-1.7B, the engine compares every stage of the first NPU run of prefill with up to 64 tokens, every stage of some layers in decode, and the output layer with a float32 computation on the CPU. With LFM3-1.7B, it compares 7 of the 24 layers. It stops with an error if the relative L2 error reaches 0.01, or 0.1 for the attention with its output projection. It also runs both prefill programs with the same 96 tokens and compares the values of the last attention layer, with a limit of 0.1.

## Accuracy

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
| `Engine.follow()` | 232 generated tokens, passed as predictions | 231 / 232 |  |  |
| Prefill, then decode | 195 positions from the end of the prompts with 19–25 tokens | 194 / 195 | 0.0026–0.0041 | 0.27–0.29 |
| Prefill, then decode | 41 positions from the end of the prompt with 590 tokens | 41 / 41 | 0.006 | 0.30 |
| Prefill, 100 tokens at a time | Every 100th position up to 4,000, and 40 generated tokens | 79 / 80 | 0.007 | 0.32 |

At 10 of the 12 positions with a different argmax, the reference logits of the two tokens differ by at most 0.73. The differences at the other two are 1.3 and 3.3. Both are spaces behind a colon in the table of the 590-token prompt, where the logits are sensitive to rounding. In six runs of transformers with simulated rounding errors of a similar size, the argmax changed at 9 to 18 of the first 556 positions of this prompt. It changed at these two positions in five and two of the runs.

The largest error of the 50 largest logits is 0.016 with the 590-token prompt and 0.32 in the context of 4,000 tokens.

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

## Performance

We ran LFM3-1.7B on a Ryzen AI 7 PRO 350 with 32 GB of memory, Windows 11 and NPU driver 32.0.20102.4480. The NPU ran in Performance mode.

### Comparison

All three configurations used the same Q4_0 GGUF file and a 4,096-token context. The [README](../README.md#performance) also reports the total time from the start of prompt processing to the end of generation.

**Prefill time (ms)**

Prefill starts when the engine receives the input tokens and ends when the logits for the first output token are ready. Each value is the median of six measurements at that input length. Each of the two rounds began with a warm-up and included three timed runs.

| Input tokens | HIJU | HIJU + DFlash2 | Artlite 7fdc7cc |
|---|---:|---:|---:|
| 128 | 56.0 | 56.1 | 40.0 |
| 512 | 93.0 | 92.4 | 78.3 |
| 1,024 | 140.8 | 170.1 | 138.2 |
| 3,500 | 447.7 | 451.8 | 480.1 |

With DFlash2 and 1,024 tokens, three of the six measurements were 194–211 ms and the others 145–146 ms.

**Decode speed (tok/s)**

Decode speed counts tokens generated per second after prefill. Each prompt ran twice with greedy decoding, reasoning disabled and no repetition penalty. Questions and summaries had a limit of 200 output tokens. Text correction produced 380 tokens and the code task reached the 900-token limit.

| Task (input tokens) | HIJU | HIJU + DFlash2 | Artlite 7fdc7cc |
|---|---:|---:|---:|
| Short question (17–26) | 82 | 120 | 61 |
| Summary (512) | 89 | 138 | 82 |
| Summary (1,024) | 95 | 125 | 73 |
| Summary (3,500) | 92 | 82 | 72 |
| Typo correction (416) | 536 | 638 | 176 |
| Attribute rename (986) | 1,070 | 1,060 | 196 |

The code task asked the model to rename the Python attribute `last` to `previous`. All three configurations copied the input verbatim until they reached the 900-token limit. This row measures the speed of reproducing existing code.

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

### Speculative decoding with DFlash2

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
- The draft model also processes the prompt before its first prediction. Prefill for 3,500 tokens took 447.7 ms with HIJU alone and 451.8 ms with DFlash2.

### Conversations

We followed a prompt of about 725 tokens with two short questions. On the second and third turns, `Engine.read()` reused the shared conversation history and processed only 24–39 new tokens per turn.

| Reasoning | Turn | Tokens in the context | Tokens processed | Time (s) |
|---|---:|---:|---:|---:|
| Disabled | 1 | 726 | 726 | 0.12 |
| Disabled | 2 | 785 | 25 | 0.04 |
| Disabled | 3 | 844 | 24 | 0.04 |
| Enabled | 1 | 725 | 725 | 0.12 |
| Enabled | 2 | 764 | 39 | 0.05 |
| Enabled | 3 | 802 | 38 | 0.05 |

### Memory

Loading the model with a context length of 4,096 reduced the free physical memory of the PC by 4.51 GB (10⁹ bytes).

### Qwen3.5-4B

The table shows the prompts of the [README](../README.md#qwen35-4b) with an answer of 200 tokens. Each value is the mean of an English and a Japanese prompt. A run includes the prediction of the MTP layer.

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

The [README](../README.md#h2o-lightning-4b) describes the requests. The NPU was in Default mode, and all times include the official shim.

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
