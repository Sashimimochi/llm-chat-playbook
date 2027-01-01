# LLM Chat Playbook

ローカルLLM（Ollama）をopencodeから使うためのサンプル環境です。

## 書籍版のコード

お持ちの書籍に合わせて、対応するリリースタグのサンプルコードを使ってください。
書籍公開時点のコードは専用タグで固定し、公開済みタグの付け替えは行いません。

- 『貧弱環境でもここまでやれるLocalLLM』（技術書典16）をお読みの方は、[`v1.0.0`](https://github.com/Sashimimochi/llm-chat-playbook/releases/tag/v1.0.0)を使ってください。
- 『貧弱環境でもここまでやれるLocalLLM2026』（技術書典21）をお読みの方は、[`v2.0.0`](https://github.com/Sashimimochi/llm-chat-playbook/releases/tag/v2.0.0)を使ってください。

取得は次のコマンドで行えます。

```bash
git clone --branch v1.0.0 https://github.com/Sashimimochi/llm-chat-playbook.git
```

```bash
git clone --branch v2.0.0 https://github.com/Sashimimochi/llm-chat-playbook.git
```

## Quick Start

DockerとDocker Composeが利用できる環境で、次を実行します。

```bash
make all
```

初回起動時は、`.env.example` に設定されたモデルをOllamaがダウンロードします。モデルの取得には時間とディスク容量が必要です。起動後、opencodeの画面が開きます。

停止は `make down` で行えます。

## Ollamaの設定

`.env` の `OLLAMA_INIT_MODELS` に、起動時に取得したいOllamaモデル名を空白区切りで指定します。初期値は `gemma4:e2b` と `gemma4:e4b` です。

## 画像入力

opencodeでは、画像を渡してモデルに読ませることができます。

- クリップボードの画像を `Ctrl+V` で貼り付ける
- `@画像ファイル.png` のようにファイルを指定する
- `opencode run -f 画像ファイル.png "この画像を説明して"` のように添付する

画像入力には、vision対応モデルが必要です。`opencode.json` では `gemma4:e2b` と `gemma4:e4b` に `modalities.input: ["text", "image"]` を宣言しています。テキスト専用モデルでは画像は読めません。

## Released Models

別のモデルを扱いたいときは、[Ollama Library](https://ollama.com/library) から選択してください。すべてのモデルが日本語に対応しているわけではありません。

## Special Thanks

- https://easy2.connpass.com/
