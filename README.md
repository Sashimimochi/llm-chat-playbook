# LLM Chat Playbook

ローカルLLM（Ollama）をopencodeから使うためのサンプル環境です。

## 書籍版のコード

手元の本に合うタグのサンプルコードを使ってください。
『ローカルLLM実践入門　ノートPCで始める自前生成AIアプリ開発』は『貧弱環境でもここまでやれるLocalLLM』の商業版で、中身は同じです。

- 『貧弱環境でもここまでやれるLocalLLM』（[技術書典](https://techbookfest.org/product/ehw1DzL9T4wn03CTd13VTA)・[BOOTH](https://booth.pm/ja/items/5851600)）を読んでいる方は[`v1.0.0`](https://github.com/Sashimimochi/llm-chat-playbook/releases/tag/v1.0.0)を使ってください。
- 『ローカルLLM実践入門　ノートPCで始める自前生成AIアプリ開発』（[インプレス](https://nextpublishing.jp/book/19822.html)）を読んでいる方も[`v1.0.0`](https://github.com/Sashimimochi/llm-chat-playbook/releases/tag/v1.0.0)を使ってください。
- 『貧弱環境でもここまでやれるLocalLLM2026』（[BOOTH](https://booth.pm/ja/items/9223196)・[技術書典](https://techbookfest.org/product/5baXWcg7VsZCqGfYaHLukj)）を読んでいる方は[`v2.0.0`](https://github.com/Sashimimochi/llm-chat-playbook/releases/tag/v2.0.0)を使ってください。

次のコマンドで取得できます。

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
