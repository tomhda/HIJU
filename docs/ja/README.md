# HIJU

HIJU（飛鷲）は、AMD Ryzen AI NPU（XDNA 2）向けに独自開発した言語モデル推論エンジンです。現在は[LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF)、[Qwen3-1.7B](https://huggingface.co/unsloth/Qwen3-1.7B-GGUF)、[Qwen3.5-4B](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF)に対応し、GGUF形式（Q4_0）のモデルを直接読み込めます。

[English](../../README.md) · [仕組み](how-it-works.md)

## 性能

### LFM3-1.7B

Ryzen AI 7 PRO 350（内蔵 GPU は Radeon 860M）で測定した。NPU の電源モードは Performance。FastFlowLM を除くすべての構成で同じ Q4_0 形式の GGUF ファイルを使用した。

**入力処理（prefill）**

上段は入力処理にかかった時間、下段は 1 秒あたりの入力トークン数。HIJU と Artlite は各入力長で 6 回、FastFlowLM は 9 回測定した中央値を示す。

| トークン数 | HIJU<br>NPU | [Artlite](https://github.com/artlite-project/artlite) 7fdc7cc<br>NPU | FastFlowLM 1.0.18<br>NPU | llama.cpp b13721<br>CPU | llama.cpp b13721<br>内蔵 GPU（Vulkan） |
|---:|---:|---:|---:|---:|---:|
| 128 | 56 ms<br>2,290 tok/s | **40 ms**<br>3,200 tok/s | 71 ms<br>1,790 tok/s | 517 ms<br>248 tok/s | 192 ms<br>667 tok/s |
| 512 | 93 ms<br>5,510 tok/s | **78 ms**<br>6,540 tok/s | 83 ms<br>6,170 tok/s | 1,919 ms<br>267 tok/s | 592 ms<br>865 tok/s |
| 1,024 | 141 ms<br>7,270 tok/s | 138 ms<br>7,410 tok/s | **131 ms**<br>7,800 tok/s | 3,880 ms<br>264 tok/s | 1,171 ms<br>874 tok/s |
| 3,500 | **448 ms**<br>7,820 tok/s | 480 ms<br>7,290 tok/s | 476 ms<br>7,350 tok/s |  |  |

**入力から生成完了までの時間と生成速度**

各欄の上段は入力処理を含む合計時間、下段は生成中の速度を示す。DFlash2 を使って 512 トークンの文書を 200 トークンに要約した場合、合計時間は平均 1.54 秒、生成速度は 138 トークン/秒だった。

| プロンプト | 回答 | HIJU | HIJU<br>+ DFlash2 | Artlite 7fdc7cc | FastFlowLM 1.0.18 | FastFlowLM 1.0.18<br>+ DSpark |
|---|---|---:|---:|---:|---:|---:|
| 17〜26 トークンの質問 | 説明文 200 トークン | 2.46 秒<br>82 tok/s | **1.69 秒**<br>120 tok/s | 3.31 秒<br>61 tok/s | 4.71 秒<br>44 tok/s | 5.41 秒<br>38 tok/s |
| 512 トークンの文書 | 要約 200 トークン | 2.35 秒<br>89 tok/s | **1.54 秒**<br>138 tok/s | 2.50 秒<br>82 tok/s | 4.57 秒<br>44 tok/s | 5.11 秒<br>40 tok/s |
| 1,024 トークンの文書 | 要約 200 トークン | 2.23 秒<br>95 tok/s | **1.75 秒**<br>125 tok/s | 2.88 秒<br>73 tok/s | 4.69 秒<br>44 tok/s | 5.83 秒<br>35 tok/s |
| 3,500 トークンの文書 | 要約 200 トークン | **2.61 秒**<br>92 tok/s | 2.91 秒<br>82 tok/s | 3.27 秒<br>72 tok/s | 5.26 秒<br>41 tok/s | 5.35 秒<br>41 tok/s |
| 誤字修正（416 トークン） | 380 トークン | 0.79 秒<br>536 tok/s | **0.68 秒**<br>638 tok/s | 2.23 秒<br>176 tok/s | 8.64 秒<br>44 tok/s | 10.74 秒<br>36 tok/s |
| コードの属性名変更（986 トークン） | 900 トークン | **0.98 秒**<br>1,070 tok/s | **0.99 秒**<br>1,060 tok/s | 4.73 秒<br>196 tok/s | 21.31 秒<br>42 tok/s | 14.89 秒<br>61 tok/s |

コードの課題では、Python の属性名 `last` を `previous` に変更するよう指示した。HIJU はどちらの設定でも、出力上限の 900 トークンまで入力のコードをそのまま返した。表の 0.98 秒と 0.99 秒は、コードを書き写すのにかかった時間を示す。

**測定条件**

- HIJU と Artlite は各プロンプトを 2 回ずつ実行した。すべて temperature 0 で実行し、思考モードと繰り返しペナルティを無効にした。回答が 200 トークン未満で終了した場合は、生成速度をもとに 200 トークン分の所要時間に換算した。
- HIJU では [`--draft`](#使い方) で DFlash2 を使った投機的デコードを有効にできる。平均 CPU 負荷は HIJU 単体で 0.5 コア、DFlash2 併用時で 1.4 コア、Artlite で 0.1 コアだった。
- 「HIJU + DFlash2」の列は、すべての回答で DFlash2 を使って測定した。`chat.py` は、3,500 トークンの要約のように DFlash2 を使わない方が速いと見込まれる場合、HIJU 単体と同じ方法で生成する。
- FastFlowLM は `lfm3:1.7b`、DSpark 併用時は `lfm3-dspark:1.7b` を使用した。2 つ目の表は各プロンプトを 3 回実行した中央値を示す。時間は API の応答に含まれる値から算出した。
- HIJU、Artlite、FastFlowLM は、同じ PC で別の時間帯に測定した。

### Qwen3-1.7B

同じ PC で、HIJU と FastFlowLM を別の時間帯に測定した。NPU の電源モードは Performance。HIJU は Q4_0 形式の GGUF ファイル、FastFlowLM は `qwen3:1.7b` 用の独自形式のファイルを使用した。

**入力処理（prefill）**

上段は入力処理にかかった時間、下段は 1 秒あたりの入力トークン数。

| トークン数 | HIJU<br>NPU | FastFlowLM 1.0.18<br>NPU |
|---:|---:|---:|
| 23〜33 | **37 ms**<br>760 tok/s | 527 ms<br>55 tok/s |
| 128 | **69 ms**<br>1,850 tok/s | 551 ms<br>234 tok/s |
| 512 | **112 ms**<br>4,560 tok/s | 852 ms<br>602 tok/s |
| 1,024 | **190 ms**<br>5,390 tok/s | 1,184 ms<br>866 tok/s |
| 3,000 | **581 ms**<br>5,160 tok/s | 2,184 ms<br>1,370 tok/s |

**入力から生成完了までの時間と生成速度**

各欄の上段は入力処理を含む合計時間、下段は生成中の速度を示す。

| プロンプト | 回答 | HIJU | FastFlowLM 1.0.18 |
|---|---|---:|---:|
| 23〜33 トークンの質問 | 説明文 200 トークン | **2.69 秒**<br>75 tok/s | 4.73 秒<br>47 tok/s |
| 128 トークンの文書 | 要約 200 トークン | **2.73 秒**<br>75 tok/s | 5.01 秒<br>46 tok/s |
| 512 トークンの文書 | 要約 200 トークン | **2.85 秒**<br>73 tok/s | 5.31 秒<br>45 tok/s |
| 1,024 トークンの文書 | 要約 200 トークン | **3.07 秒**<br>69 tok/s | 5.92 秒<br>42 tok/s |
| 3,000 トークンの文書 | 要約 200 トークン | **4.04 秒**<br>58 tok/s | 7.96 秒<br>34 tok/s |

どちらの表も、英語と日本語のプロンプトを 2 回ずつ実行した 4 回の中央値。temperature 0 で実行し、思考モードとトークンの予測を無効にした。HIJU の生成中の平均 CPU 負荷は 0.2〜0.3 コアだった。

### Qwen3.5-4B

同じ PC で、HIJU、Artlite、FastFlowLM を別の時間帯に測定した。NPU の電源モードは Performance。HIJU と Artlite は同じ Q4_0 形式の GGUF ファイル、FastFlowLM は `qwen3.5:4b` 用の独自形式のファイルを使用した。HIJU は、モデルに付属する MTP（multi-token prediction）の層による投機的デコードを使う。

**入力処理（prefill）**

上段は入力処理にかかった時間、下段は 1 秒あたりの入力トークン数。

| トークン数 | HIJU<br>NPU | Artlite 0cb971a<br>NPU | FastFlowLM 1.0.18<br>NPU |
|---:|---:|---:|---:|
| 23〜25 | 181 ms<br>133 tok/s | **91 ms**<br>263 tok/s | 193 ms<br>124 tok/s |
| 128 | 183 ms<br>700 tok/s | **123 ms**<br>1,040 tok/s | 166 ms<br>769 tok/s |
| 512 | 228 ms<br>2,250 tok/s | 264 ms<br>1,940 tok/s | **206 ms**<br>2,480 tok/s |
| 1,024 | **395 ms**<br>2,590 tok/s | 448 ms<br>2,290 tok/s | 520 ms<br>1,970 tok/s |
| 3,000 | **1,205 ms**<br>2,490 tok/s | 1,349 ms<br>2,220 tok/s | 1,307 ms<br>2,300 tok/s |

**入力から生成完了までの時間と生成速度**

各欄の上段は入力処理を含む合計時間、下段は生成中の速度を示す。

| プロンプト | 回答 | HIJU | Artlite 0cb971a | FastFlowLM 1.0.18 |
|---|---|---:|---:|---:|
| 23〜25 トークンの質問 | 説明文 200 トークン | **4.60 秒**<br>45 tok/s | 7.32 秒<br>28 tok/s | 9.80 秒<br>21 tok/s |
| 128 トークンの文書 | 要約 200 トークン | **4.56 秒**<br>46 tok/s | 5.83 秒<br>35 tok/s | 9.88 秒<br>21 tok/s |
| 512 トークンの文書 | 要約 200 トークン | **4.51 秒**<br>47 tok/s | 6.25 秒<br>33 tok/s | 9.49 秒<br>22 tok/s |
| 1,024 トークンの文書 | 要約 200 トークン | **4.69 秒**<br>47 tok/s | 6.18 秒<br>35 tok/s | 10.26 秒<br>21 tok/s |
| 3,000 トークンの文書 | 要約 200 トークン | **5.53 秒**<br>46 tok/s | 7.47 秒<br>33 tok/s | 11.31 秒<br>20 tok/s |

- 表の値は、英語と日本語のプロンプトの平均。各プロンプトを 1 回ずつ実行した（Artlite の質問だけは 2 回ずつ）。temperature 0 で実行し、思考モードを無効にした。
- Artlite は、コンテキストからトークンを予測する設定で測定した。このモデルの MTP のファイルを指定すると起動しなかった。
- FastFlowLM には、ドラフトモデルを使う `qwen3.5-dflash2:4b` もある。この PC では NPU のタイムアウトで停止し、測定を完了できなかった。
- HIJU の生成中の平均 CPU 負荷は 0.2〜0.3 コアだった。

[入力長・タスク別の性能と CPU 負荷](how-it-works.md#性能) · [transformers との精度の比較](how-it-works.md#精度)

## 必要な環境

- XDNA 2 の NPU を搭載した Windows 11 の PC。Ryzen AI 7 PRO 350、メモリ 32 GB、NPU ドライバー 32.0.20102.4480 で検証している。
- 空きメモリ（コンテキスト長が既定の 4,096 トークンの場合）。LFM3-1.7B は約 4.5 GB、Qwen3-1.7B は約 5.5 GB、Qwen3.5-4B は約 8.0 GB。`--draft` を使う場合はさらに 0.6 GB。
- 64 ビット版の Python 3.12。
- [Microsoft Visual C++ 再頒布可能パッケージ](https://learn.microsoft.com/ja-jp/cpp/windows/latest-supported-vc-redist)（x64）。

## セットアップ

```powershell
git clone https://github.com/tomhda/HIJU.git
cd HIJU
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python download.py
```

`download.py` は、重みとトークナイザー（1.1 GB）と、ビルド済みの NPU カーネルと `engine.dll`（[リリース](https://github.com/tomhda/HIJU/releases)）を取得する。自分でコンパイルする手順は「[ソースからのビルド](#ソースからのビルド)」にある。

投機的デコードを使う場合は、ドラフトモデル [LFM3-1.7B-DFlash2](https://huggingface.co/LiquidAI/LFM3-1.7B-DFlash2-GGUF)（Q4_0、232 MB）も取得する。

```powershell
.venv\Scripts\python download.py --draft
```

Qwen3-1.7B を使う場合は、専用の重み、トークナイザー、ビルド済みファイル（計 1.1 GB）を取得する。

```powershell
.venv\Scripts\python download.py qwen3
```

Qwen3.5-4B を使う場合は、専用の重み、MTP の層、トークナイザー、ビルド済みファイル（計 3.0 GB）を取得する。

```powershell
.venv\Scripts\python download.py qwen3.5
```

## 使い方

```powershell
.venv\Scripts\python chat.py "空が青いのはなぜですか？"
```

Qwen3-1.7B は `--model qwen3`、Qwen3.5-4B は `--model qwen3.5` を付けて使う。質問を付けずに起動すると対話モードになる。

| 入力・オプション | 動作 |
|---|---|
| `/new` | 新しい会話を始める |
| Ctrl+C | 回答を止める |
| 空行 | 終了する |
| `--model` | `lfm3`（既定）、`qwen3`、`qwen3.5` |
| `--no-think` | 思考モードを無効にする |
| `--draft` | LFM3-1.7B 専用。DFlash2 による投機的デコードを使う。decode が速くなり、メモリが 0.6 GB 増え、CPU 負荷は約 2 倍になる。長いコンテキストなど、速くならないと見込まれる場合は使わない |
| `--context` | コンテキスト長（既定 4096）。上限は Qwen3-1.7B が 9,472、Qwen3.5-4B が 4,096 |
| `--max-tokens` | 思考を含む 1 回の回答の最大トークン数（既定はコンテキストの上限まで） |
| `--temperature` | サンプリングの temperature。既定は LFM3-1.7B が 0.1、Qwen3-1.7B が 0.6、Qwen3.5-4B が 1.0（Qwen の 2 つは `--no-think` では 0.7）。0 にすると、常に最も確率の高いトークンを選ぶ |

会話がコンテキストに収まらなくなると、古い質問と回答から順に外す。

### Python

```python
import sys
sys.path.insert(0, "engine")
from lfm3 import Engine
from tokenizers import Tokenizer

tokenizer = Tokenizer.from_file("local/tokenizer.json")
prompt = "<|startoftext|><|im_start|>user\n日本の首都はどこですか？<|im_end|>\n<|im_start|>assistant\n<think></think>"
engine = Engine(context=4096)
logits = engine.read(tokenizer.encode(prompt, add_special_tokens=False).ids)
answer = []
while (token := int(logits.argmax())) != 124900:  # <|im_end|>
    answer.append(token)
    logits = engine.step(token)
print(tokenizer.decode(answer))
engine.close()
```

`read()` はコンテキスト全体を受け取り、エンジンが保持している部分に続くトークンだけを処理する。`step()` は 1 トークンを追加する。

Qwen3-1.7B では `Engine("local/qwen3/model.gguf", build="build/qwen3")` とする。Qwen3.5-4B では `qwen35` から `Engine` を読み込む。`engine.follow(token, engine.guesses(token))` は、1 トークンを追加して次のトークンの予測を検証し、続く 1〜2 トークンを返す。モデルごとの寸法、特別なトークン、チャットテンプレートは [`configs/`](../../configs) にある。

### 精度の検証

```powershell
.venv\Scripts\python -m pip install -r requirements-check.txt
.venv\Scripts\python check_model.py
```

Qwen3-1.7B は `check_model.py qwen3`、Qwen3.5-4B は `check_model.py qwen3.5` で検証する。

## ソースからのビルド

ビルドには、「C++ によるデスクトップ開発」を含む [Build Tools for Visual Studio](https://visualstudio.microsoft.com/ja/downloads/) が必要。フォルダーのパスには、ASCII 文字だけを使い、空白を含めない。

```powershell
.venv\Scripts\python -m pip install -r requirements-build.txt
.venv\Scripts\python build.py
```

`requirements-build.txt` は、NPU 用のコンパイラである [mlir-aie](https://github.com/Xilinx/mlir-aie) 1.5.0 と [Peano](https://github.com/Xilinx/llvm-aie) をインストールする（ダウンロード 634 MB、インストール後 1.8 GB）。`build.py` は [XRT](https://github.com/Xilinx/XRT) の SDK（71 MB）を取得し、約 50 秒で `build/` のファイルを置き換える。`build.py qwen3` は Qwen3-1.7B 用のファイルを `build/qwen3/` に、`build.py qwen3.5` は Qwen3.5-4B 用のファイルを `build/qwen3.5/` に作る。引数は [`configs/`](../../configs) のファイル名で、設定の内容は[モデルの構成](how-it-works.md#モデルの構成)に示す。

## ライセンス

コードは [MIT License](../../LICENSE)。ビルド済みファイルに含まれる第三者のコードは [NOTICE](../../NOTICE) に示す。LFM3-1.7B の重み、ドラフトモデル、トークナイザーは、Liquid AI が [LFM Open License v1.0](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/main/LICENSE) で配布している。[Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) と、Unsloth が配布する GGUF のライセンスは Apache License 2.0。[Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B)、Unsloth が配布する [GGUF](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF)、ggml-org が配布する [MTP の層の GGUF](https://huggingface.co/ggml-org/Qwen3.5-4B-GGUF) も同じ。
