# H2O-Lightning-4B

[使い方](README.md) · [ベンチマーク](benchmarks.md#h2o-lightning-4b) · [仕組み](how-it-works.md#h2o-lightning-4b) · [English](../h2o-lightning-4b.md)

[H2O-Lightning-4B](https://huggingface.co/h2oai/h2o-lightning-4b) は、文章や画像について、はい／いいえ、選択肢、段階評価、バウンディングボックスの質問に答える。[`serve.py`](../../serve.py) がモデルを NPU で動かし、公式の `h2o_lightning_shim.py` が API を提供する。

## モデルの変換

HIJU の[セットアップ](README.md#セットアップ)の後に、公式の重みを手元の PC で変換する。約 25 GB の空き容量と、量子化の較正に使う文章と画像が必要。

```powershell
.venv\Scripts\python -m pip install -r requirements-check.txt -r requirements-h2o.txt
.venv\Scripts\python download.py h2o
.venv\Scripts\hf download h2oai/h2o-lightning-4b --revision ab3244739a970d21ab67125825efe3d20b111675 --local-dir local/h2o-lightning-4b
git clone -c core.longpaths=true --depth 1 --branch b13024 https://github.com/ggml-org/llama.cpp local/llama.cpp
```

[llama.cpp のリリース](https://github.com/ggml-org/llama.cpp/releases/tag/b13024)の `llama-b13024-bin-win-vulkan-x64.zip` を `local/llama-b13024` に展開し、重みを変換する。変換には約 15 分かかる。

```powershell
.venv\Scripts\python convert.py local/h2o-lightning-4b --text calibration.txt --llama local/llama.cpp local/llama-b13024 --pictures screenshots
```

- `calibration.txt`: 実際のリクエストに近い文章。40,000 トークン以上。
- `screenshots`: 実際のリクエストに近い画像のフォルダー。検証では、性能の測定に使っていないスクリーンショット 12 枚を使った。

## サーバーの起動

```powershell
.venv\Scripts\python serve.py
```

`ready` と表示されたら、別のターミナルで shim を起動する。

```powershell
$env:SHIM_ATTENTION_MODE = "causal"
.venv\Scripts\python local/h2o-lightning-4b/h2o_lightning_shim.py
```

## リクエストの例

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

`noul` は、はい／いいえで答える質問の種類。API の仕様は[モデルカード](https://huggingface.co/h2oai/h2o-lightning-4b#the-api)にある。

## 制限

- Attention は causal。公式の既定値は two-way。
- `state` と質問 1 つの合計は 4,096 トークンまで。1280×800 の画像は 1,000 トークンになる。
- ビルド済みファイルは、[`configs/h2o.toml`](../../configs/h2o.toml) にある一般的な画面サイズに対応する。対応していないサイズの画像には、HTTP 422 を返す。モデルは画像を 32 ピクセルの倍数に縮小・拡大し、既定の設定では 1,638,400 ピクセル以下にする。サイズを追加するには、[ビルド用のツール](README.md#ソースからのビルド)をインストールし、`build.py h2o 1536x736` のように実行する。
