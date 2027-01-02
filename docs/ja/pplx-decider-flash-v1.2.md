# pplx-decider-flash-v1.2

[使い方](README.md) · [ベンチマーク](benchmarks.md#pplx-decider-flash-v12) · [仕組み](how-it-works.md#pplx-decider-flash-v12) · [English](../pplx-decider-flash-v1.2.md)

[pplx-decider-flash-v1.2](https://huggingface.co/perplexity-ai/pplx-decider-flash-v1.2) は、文章や画像について、はい／いいえ、選択肢、段階評価の質問に答える。[`serve.py`](../../serve.py) がモデルを NPU で動かし、公式の `pplx_decider` パッケージと同じ形式のリクエストを HTTP で受け付ける。

## モデルの変換

HIJU の[セットアップ](README.md#セットアップ)の後に、公式の重みを手元の PC で変換する。約 25 GB の空き容量と、量子化の較正に使う文章と画像が必要。

```powershell
.venv\Scripts\python -m pip install -r requirements-check.txt -r requirements-h2o.txt
.venv\Scripts\python download.py pplx
.venv\Scripts\hf download perplexity-ai/pplx-decider-flash-v1.2 --revision 281b36bf3a1107754a1c9ad5ae30851ac83579c3 --local-dir local/pplx-decider-flash-v1.2
git clone -c core.longpaths=true --depth 1 --branch b13024 https://github.com/ggml-org/llama.cpp local/llama.cpp
```

[llama.cpp のリリース](https://github.com/ggml-org/llama.cpp/releases/tag/b13024)の `llama-b13024-bin-win-vulkan-x64.zip` を `local/llama-b13024` に展開し、重みを変換する。変換には約 15 分かかる。

```powershell
.venv\Scripts\python convert.py local/pplx-decider-flash-v1.2 --text calibration.txt --llama local/llama.cpp local/llama-b13024 --pictures screenshots
```

- `calibration.txt`: 実際のリクエストに近い文章。40,000 トークン以上。
- `screenshots`: 実際のリクエストに近い画像のフォルダー。検証では、性能の測定に使っていないスクリーンショット 12 枚を使った。

## サーバーの起動

```powershell
.venv\Scripts\python serve.py pplx
```

`ready` とアドレスが表示されたら、リクエストを受け付ける。

## リクエストの例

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

`noul` は、はい／いいえで答える質問の種類。回答は「はい」の確率になる。

| 経路 | 本文 | 応答 |
|---|---|---|
| `POST /v1/decide` | リクエスト、またはそのリスト | `Decider.decide()` と同じ。`?temperature=1.0` を付けると、モデルの temperature（1.554）の代わりにその値を使う |
| `POST /v1/logits` | リクエストのリスト | 質問ごとの、選択肢の logits。temperature を適用する前の値 |
| `GET /health` | – | モデル名と、リクエストの最大の長さ |

リクエストと応答の仕様は[モデルカード](https://huggingface.co/perplexity-ai/pplx-decider-flash-v1.2#request-schema)にある。モデルカードは、1 つの判断を構成する質問でない限り、1 つのリクエストに 1 問だけを入れることを推奨している。

Python では、[`engine/pplx.py`](../../engine/pplx.py) の `Decider` の `decide()` と `logits()` を、サーバーなしで使える。

## 制限

- 1 つのリクエストの `state`、画像、質問の合計は 4,096 トークンまで。公式の既定値は 262,144。1280×800 の画像は 1,000 トークンになる。これを超えるリクエストの質問は、同じ `state` と画像を持つ複数の系列に分ける。1 問だけでも収まらない場合は、HTTP 422 を返す。
- 画像は `data:` URL で渡す。
- ビルド済みファイルは、[`configs/pplx.toml`](../../configs/pplx.toml) にある一般的な画面サイズに対応する。対応していないサイズの画像には、HTTP 400 を返す。モデルは画像を 32 ピクセルの倍数に縮小・拡大し、1,638,400 ピクセル以下にする。サイズを追加するには、[ビルド用のツール](README.md#ソースからのビルド)をインストールし、`build.py pplx 1536x736` のように実行する。
