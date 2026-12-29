# 引き継ぎ: housho の rtx4090 ブランチ（RTX 4090 / WSL2）

この文書は、このリポジトリで作業を引き継ぐエージェント（Codex など）向けです。2026-12-29 時点の状態です。

## 1. これは何か

- **HOUSHO**（上流: https://github.com/shi3z/housho）は、エージェント向けの LLM 推論サーバーです。
  - 独自の CUDA エンジンと C++ サーバー `housho-serve` があり、扱うモデルは Muse Glimmer 1.5 30B です。
  - 会話をセッションとして GPU に保持したり、fork したりできます。エージェント実行 API も持っています。
- このマシン（RTX 4090 24GB、WSL2）では、`housho-serve` よりも **llama.cpp + DFlash（投機的デコード）** のほうが速いことが分かりました。
  - 1 本ずつの生成: 約 3.2 倍（41.6 → 132.2 tok/s）
  - 4 本同時の生成: 約 1.8 倍（147.7 → 267.9 tok/s）
- そこで **housho-gate** を作りました。HOUSHO の API はそのまま残し、モデルの計算は llama-server に任せる中継サーバーです。
- 作業はローカルブランチ **`rtx4090`** で行っています。上流の main は取り込み済みで、**push はしていません**。push はユーザーの明示的な指示があったときだけ行います。

## 2. いま動いているもの

| 何 | ポート | 公開 URL（Tailscale、nginx 経由） |
|---|---|---|
| チャット画面（`/`、`/chat`）、モニター（`/ui`）、API | 20560（web）と 20561（api） | https://yoshihiros-pc.tail2f7d14.ts.net/preview/housho-x5KG/ （`-api/` の URL でも同じ） |
| llama-server（内部用） | 20563 | なし |

起動したときのコマンド:

```
WEB_PORT=20560 setsid nohup bash benchmarks/rtx4090/gpu_session.sh scripts/serve_llamacpp_rtx4090.sh 20561 \
  > serve-data/gate-service.log 2>&1 < /dev/null &
```

- 止めるときは **プロセスグループ** に TERM を送ります: `kill -TERM -- -<PGID>`
  - PGID は `ps -eo pid,pgid,cmd | grep "gpu_session.sh scripts"` で確認します。2026-12-29 12:54 時点の値は 2576051 です。
  - `pgrep` が返す PID は PGID と一致しないことがあるので、必ず `ps` で確かめてください。
- 止めたあとは、ポート 20560 / 20561 / 20563 が空くまで待ってから再起動します。
  - `--cache-disk` を有効にしていると、llama-server は停止時に RAM キャッシュをディスクへ書き出すため、少し時間がかかります。
- 2 重起動は厳禁です。2 つ目の `gpu_session.sh` が終了すると、そのときに cron を元に戻してしまいます。

## 3. 必ず守ること（このマシンの事情）

- **GPU は共有資源です。** Windows 側では ComfyUI（`172.29.176.1:8188`）が動いています。また、`/home/hayas/workspace/movie-directer01/crontab` の cron も GPU を使います。
  - GPU を使う作業は、必ず `benchmarks/rtx4090/gpu_session.sh <コマンド>` を通して実行します。
  - このスクリプトは、ComfyUI のキューが空でなければ起動を拒否します。起動すると cron を `crontab.paused-housho` に退避し、ComfyUI のモデルを解放します。終了時には trap で cron を元に戻します。
  - サーバーが常駐している間は VRAM を約 23GB 使います。そのため、ほかの GPU 作業はできません。
- ローカル LLM を「使う」だけなら、`http://127.0.0.1:20391/v1`（ComfyUI LLM Wrapper）を使います。そのために Ollama や llama.cpp を直接起動してはいけません。
  - housho 自体の計測や運用は、ユーザーの依頼で行っている作業なので例外です。
- ポートの予約範囲は 20560–20569 です。テストでは 20565–20569 を使います。
- 返答は日本語で書きます。コミットメッセージとコード内のコメントは英語で書きます。
- 報告は Mattermost に日本語で投稿します（`~/.claude/scripts/mm-report.sh`）。画像を報告するときは、ファイルを添付します。
- タスクは beads（`bd`）で管理します。`bd create`、`bd update <id> --status in_progress`、`bd close <id> --reason ...` を使い、`bd edit` は使いません。メモは `--append-notes` で追記します。

## 4. 主なファイル

| ファイル | 内容 |
|---|---|
| `scripts/serve_llamacpp_rtx4090.sh` | llama-server と gate をまとめて起動します。llama-server の主なオプション: `--kv-unified --swa-full --spec-type draft-dflash --spec-draft-n-max 6 --cache-ram 16384 --cache-disk serve-data/kvcache --metrics` |
| `scripts/housho_gate.py` | HOUSHO 互換のチャット API を提供します（session_id、fork_from、cancel、セッション削除、/v1/stats、warm）。`/ui`、`/chat`、`/v1/live` も配信します。`--extra-port` でほかのポートでも待ち受けます |
| `scripts/housho_gate_agent.py` | housho-serve と同じハーネスプロトコルでエージェントを動かします（`/v1/sessions`、`/next`、`/result`、`/stop`）。ツール群、fork/spawn/join、文脈の圧縮を含みます。モデル呼び出しはストリーミングで行います |
| `scripts/housho_gate_live.py` | モニター用のデータを作ります。llama-server の `/slots` と `/metrics`、nvidia-smi、gate 自身のリクエストを組み合わせます。チャット画面とモニター画面のページも返します |
| `scripts/housho_gate_chat.html` | チャット画面です（外部ライブラリなし。リクエスト先は相対パス） |
| `src/server/live_ui.inc` | 上流のモニター画面です。gate は起動時にこれを読み込み、`fetch` のパスを相対に書き換えて使います |
| `docs/rtx4090-llamacpp-gate.md` | 設計と計測結果のまとめです（英語） |
| `docs/rtx4090.md` | 4090 への導入例と、housho3090 との比較です |
| `benchmarks/rtx4090/` | 計測スクリプトと結果（`gate/*.json`、`*.log`）です |
| `tests/housho_gate_test.py`、`tests/housho_gate_agent_test.py` | CPU だけで動くテストです。台本どおりに応答する模擬 upstream を使います |

## 5. 検証コマンド

```
python3 tests/housho_gate_test.py          # ALL PASSED になること
python3 tests/housho_gate_agent_test.py    # ALL PASSED になること
cmake --build build-native -j 16           # ネイティブ側を変更したとき
bash scripts/serve_mock_test.sh ~/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf build-native 20565
python3 tests/test_cli_sessions.py         # housho-code のセッション処理
```

モデルファイルは `~/models/muse/gguf/` にあります。

- `Muse-Glimmer-1.5-30B-UD-IQ4_XS.gguf`: llama-server 用
- `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`: ドラフター
- `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`: housho-serve 用

llama.cpp は `~/workspace/llama.cpp` にあります（`a730967`、ビルド済み）。

## 6. 主な計測結果（どれも 1 回ずつの計測）

**チャット API**

- 4 人分の依頼（チーム利用を想定）:

  | 構成 | 1 件ずつ | 4 件同時 |
  |---|---|---|
  | HOUSHO ネイティブ | 85.9 秒 | 36.3 秒 |
  | gate | 33.8 秒 | 14.4 秒 |

- 1 つの親から 4 本へ fork: gate 11.3 秒。ネイティブは 26.4 秒かかり、4 本目は場所が足りず 409 になりました。
- 16 エージェントがスロットを交代で使う場合: gate 68.3 秒、ネイティブ 330.7 秒（毎回、文脈を最初から読み直していました）。
- サーバー再起動後: 文脈をディスクキャッシュから 31–95 ms で復元できました（読み直すと 1.6–2.9 秒かかります）。
- warm（会話の先読み）: 8,005 トークンを 2.25 秒で読み込みました。次のターンは最初のトークンまで 0.03 秒でした。

**エージェント実行**

課題は、在庫管理モジュールとテストを作るものです。合否は隠しチェックで判定し、すべて合格しました。

| 構成 | 時間 |
|---|---|
| ネイティブ | 112.6 秒 |
| gate | 37.0 秒 |
| gate、fork を指示 | 29.5 秒（親の文脈 48.9k トークンをキャッシュから再利用） |

## 7. 制限と注意

- モニター画面で、リクエストとスロットの対応は「到着順」で推定しています。llama-server に直接送られたリクエストがあると、対応がずれます。
- llama-server は「メモリ待ち」と「共通プレフィックス待ち」の状態を報告しません。そのため、モニター画面にもこの 2 つの状態は出ません。
- gate に移植していない機能があります: メモリツール（`mem_*`）、経験アーカイブ、思考 fork / BTF、思考予算の動的制御、ワーカー間のファイル所有権、ブランチサンドボックス。
  - これらを指定しても、機能なしで動きます。指定された項目は `result.unsupported_options` に記録されます。
- `--cache-disk` は、llama.cpp では実験的な機能です。
- 上流から取り込んだ `seq_save` / `seq_load` は、テスト用エンジン（`src/inference/engine_mock.cpp`）に実装がなく、ビルドが通りませんでした。最小限の実装を補っています（マージコミット `9c6c870`）。
- ポートが使用中のとき、housho-serve は以前は何も出力せず終了コード 0 で終わっていました。今は `cannot listen on ...` と出して、終了コード 1 で終わります（`src/server/serve.cpp`）。

## 8. 残っている作業

- `bd list --status=open` で確認してください。現在残っているのは `housho-87w` です（housho3090 で公式の Q4_K ファイルを読み込めるようにする件）。
- 着手するのは、ユーザーから依頼があったときだけにしてください。
