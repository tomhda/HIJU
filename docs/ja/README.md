# HIJU

HIJU（飛鷲）は、AMD Ryzen AI NPU（XDNA 2）向けに独自開発した言語モデル推論エンジンです。GGUF形式（Q4_0）のモデルを直接読み込みます。対応モデルは次のとおりです。

- 言語モデル: [LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF)、[Qwen3-1.7B](https://huggingface.co/unsloth/Qwen3-1.7B-GGUF)、[Qwen3.5-4B](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF)
- 判定モデル: [H2O-Lightning-4B](https://huggingface.co/h2oai/h2o-lightning-4b)、[pplx-decider-flash-v1.2](https://huggingface.co/perplexity-ai/pplx-decider-flash-v1.2)

[English](../../README.md) · [ベンチマーク](benchmarks.md) · [仕組み](how-it-works.md)

## 性能

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../images/performance-ja-dark.svg">
  <img alt="LFM3-1.7B、Qwen3-1.7B、Qwen3.5-4B での HIJU、Artlite、FastFlowLM の生成速度と prefill の速度、H2O-Lightning-4B と pplx-decider-flash-v1.2 の応答時間。数値は benchmarks.md に掲載。" src="../images/performance-ja.svg">
</picture>

Ryzen AI 7 PRO 350 で測定した。NPU の電源モードは、言語モデルでは Performance、判定モデルでは Default。生成速度は、入力を 200 トークンに要約したときの値。Qwen3.5-4B では、HIJU はモデルに付属する MTP（multi-token prediction）の層で投機的デコードを行う。比較対象は、FastFlowLM 1.0.18、[Artlite](https://github.com/artlite-project/artlite)（LFM3-1.7B は 7fdc7cc、Qwen3.5-4B は 0cb971a）、判定モデルでは Ryzen AI Software 1.9.0 を使う自作の移植版（[H2O-Lightning-4B](https://github.com/tomhda/h2o-lightning-4b-ryzen-ai-npu)、[pplx-decider-flash-v1.2](https://github.com/tomhda/pplx-decider-flash-v1.2-ryzen-ai-npu)）。pplx-decider-flash-v1.2 には、バウンディングボックスの質問がない。

入力と同じ文字列を含む回答は、さらに速く生成する。LFM3-1.7B で 416 トークンの文章の誤字を修正したときの生成速度は 536 トークン/秒、DFlash2 の使用時は 638 トークン/秒だった。

精度は、量子化していない元のモデル（BF16）に近い。LFM3-1.7B の JMMLU の正答数は 1,508 問中 559（元のモデルは 537）。スクリーンショットについての質問 1,105 問の正解数は、H2O-Lightning-4B が 1,083（元のモデルは 1,086）、pplx-decider-flash-v1.2 が 1,072（元のモデルは 1,074）。

ほかの入力長やタスクでの結果、CPU 負荷、測定条件は[ベンチマーク](benchmarks.md)に示す。

## 必要な環境

- XDNA 2 の NPU を搭載した Windows 11 の PC。Ryzen AI 7 PRO 350、メモリ 32 GB、NPU ドライバー 32.0.20102.4480 で検証している。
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

`download.py` は、重みとトークナイザー、[リリース](https://github.com/tomhda/HIJU/releases)にあるビルド済みの NPU カーネルと `engine.dll` を取得する。自分でコンパイルする手順は「[ソースからのビルド](#ソースからのビルド)」にある。

| モデル | コマンド | ダウンロード | 必要な空きメモリ |
|---|---|---:|---:|
| LFM3-1.7B | `download.py` | 1.1 GB | 4.5 GB |
| LFM3-1.7B とドラフトモデル [DFlash2](https://huggingface.co/LiquidAI/LFM3-1.7B-DFlash2-GGUF) | `download.py --draft` | 1.3 GB | 5.1 GB |
| Qwen3-1.7B | `download.py qwen3` | 1.1 GB | 5.5 GB |
| Qwen3.5-4B | `download.py qwen3.5` | 3.0 GB | 8.0 GB |
| H2O-Lightning-4B | [重みの変換](h2o-lightning-4b.md) | 9.3 GB | 9.5 GB |
| pplx-decider-flash-v1.2 | [重みの変換](pplx-decider-flash-v1.2.md) | 9.1 GB | 5.9 GB |

空きメモリは、コンテキスト長が既定の 4,096 トークンの場合の値。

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

### 文章や画像への質問

`serve.py` は、判定モデルを動かす HTTP サーバー。使い方は「[H2O-Lightning-4B](h2o-lightning-4b.md)」と「[pplx-decider-flash-v1.2](pplx-decider-flash-v1.2.md)」に示す。

## ソースからのビルド

ビルドには、「C++ によるデスクトップ開発」を含む [Build Tools for Visual Studio](https://visualstudio.microsoft.com/ja/downloads/) が必要。フォルダーのパスには、ASCII 文字だけを使い、空白を含めない。

```powershell
.venv\Scripts\python -m pip install -r requirements-build.txt
.venv\Scripts\python build.py
```

`requirements-build.txt` は、NPU 用のコンパイラである [mlir-aie](https://github.com/Xilinx/mlir-aie) 1.5.0 と [Peano](https://github.com/Xilinx/llvm-aie) をインストールする（ダウンロード 634 MB、インストール後 1.8 GB）。`build.py` は [XRT](https://github.com/Xilinx/XRT) の SDK（71 MB）を取得し、約 50 秒で `build/` のファイルを置き換える。`build.py qwen3` は Qwen3-1.7B 用のファイルを `build/qwen3/` に作る。`build.py qwen3.5`、`build.py h2o`、`build.py pplx` も同様。引数は [`configs/`](../../configs) のファイル名で、設定の内容は[モデルの構成](how-it-works.md#モデルの構成)に示す。

## ライセンス

コードは [MIT License](../../LICENSE)。ビルド済みファイルに含まれる第三者のコードは [NOTICE](../../NOTICE) に示す。LFM3-1.7B の重み、ドラフトモデル、トークナイザーは、Liquid AI が [LFM Open License v1.0](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/main/LICENSE) で配布している。[Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) と、Unsloth が配布する GGUF のライセンスは Apache License 2.0。[Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B)、Unsloth が配布する [GGUF](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF)、ggml-org が配布する [MTP の層の GGUF](https://huggingface.co/ggml-org/Qwen3.5-4B-GGUF)も同じ。Qwen3.5-4B をもとにした 2 つのモデル、H2O.ai の [H2O-Lightning-4B](https://huggingface.co/h2oai/h2o-lightning-4b) と Perplexity の [pplx-decider-flash-v1.2](https://huggingface.co/perplexity-ai/pplx-decider-flash-v1.2) も、Apache License 2.0 で配布されている。
