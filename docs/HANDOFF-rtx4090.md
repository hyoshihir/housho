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
| GPU レーン（`scripts/gpu_lane.py`、内部用） | 20563 | なし |
| llama-server（内部用、レーンが必要なときだけ起動） | 20564 | なし |

起動したときのコマンド（2026-12-31 から。`gpu_session.sh` は通しません）:

```
WEB_PORT=20560 setsid nohup bash scripts/serve_llamacpp_rtx4090.sh 20561 \
  > serve-data/serve-lane.log 2>&1 < /dev/null &
```

- GPU は ComfyUI のキューを通して借ります（housho-1xk）。リクエストが来ると `gpu_lane.py` が ComfyUI に
  `HoushoGpuLease` ジョブを投入し、そのジョブが実行中（ComfyUI のモデルを解放済み）になってから llama-server を起動します。
  - 600 秒（`LANE_IDLE_S`）リクエストがないと llama-server を止めてリースを返します。
  - ComfyUI に待ちジョブがあるときは、リクエストが 3 秒（`LANE_YIELD_S`）空いたら、止めて順番を譲ります。続いている会話（前のリクエストから 25 秒以内に次が来た）なら 25 秒（`LANE_YIELD_ACTIVE_S`）空くまで待ちます。
    待ちジョブに気づいてから 120 秒（`LANE_HOLD_MAX_S`）たつと、処理中の分だけ終わらせて譲ります。応答を受け取らなくなったクライアントは 60 秒で切ります（`--send-timeout`）。根拠は `docs/rtx4090-llamacpp-gate.md` にあります。
  - 再起動はウォームで約 5 秒、コールドで約 11 秒です（CPU が空いているとき）。レーンがモデルファイルを先読みします（`LANE_PREFETCH`、0 で無効）。`--cache-disk` があるので、コンテキストは再起動後もディスクから戻ります。
  - 画像つきのリクエストは、文脈が 48k に収まる見込みなら vision モード（projector を GPU、48k）に約 5 秒で切り替えて処理します。超えそうなら切り替えず、text モード（projector を CPU、64k）のまま処理します（1 枚約 60 秒）。`LANE_VISION_CTX=0` で切り替えを無効にできます。
  - 状態は `curl localhost:20563/lane`、ログは `serve-data/gpu_lane.log` で確認できます。
  - ノード本体は `comfy/housho_gpu_lease/` にあり、`C:/ComfyUI/custom_nodes/housho_gpu_lease/` にコピーして使います。
    更新したら `~/workspace/comfyui/scripts/restart-comfyui.sh --require-node HoushoGpuLease` で ComfyUI を再起動します（キューが空のときだけ再起動します）。
  - リースノードは、housho からの release、heartbeat の途絶（60 秒）、または ComfyUI の Interrupt で終了します。
    その後 VRAM が基準値に戻るまで、時間制限なしで待ちます。
- 止めるときは **プロセスグループ** に TERM を送ります: `kill -TERM -- -<PGID>`
  - PGID は `ps -eo pid,pgid,cmd | grep "serve_llamacpp_rtx4090.sh"` で確認します。
  - レーンは TERM を受けると、llama-server を止めてからリースを返します。
- 止めたあとは、ポート 20560 / 20561 / 20563 / 20564 が空くまで待ってから再起動します。
- モデルの切り替えは `scripts/housho_model.sh` で行います（モデル名は `scripts/housho_models.conf`、先頭が既定）。
  - `scripts/housho_model.sh list` で一覧を見られます（`*` が起動中）。`use <名前|パス>` で、違うモデルが動いていれば止めて起動し直し、止まっていれば起動します。
  - `restart` は、同じモデルのままゲートとレーンをまとめて再起動します。Python コードを変えたときと、ゲートが 502（`upstream failed`）を返すときに使います。ゲートだけを kill するとレーンも止まるので、手で起動し直さないでください。画面の HTML の変更に再起動は要りません。
  - 処理中のリクエストがあると切り替えを拒否します（`--force` で強制）。止めるのはポート 20561 のインスタンスだけで、テスト用ポートのものには触りません。
  - `housho --model <名前>` は、切り替えてから housho-code を起動します。`housho --list-models` は一覧を表示します。
  - KV のディスクキャッシュは `serve-data/kvcache/<モデル名>/`、レーンのキャッシュは `serve-data/lane_cache-<モデル名>.json` で、モデルごとに分かれています。
- `LANE=0` を付けると従来どおり llama-server が GPU を占有します（計測用）。その場合は `gpu_session.sh` を通して起動してください。

## 3. 必ず守ること（このマシンの事情）

- **GPU は共有資源です。** Windows 側では ComfyUI（`172.29.176.1:8188`）が動いています。また、`/home/hayas/workspace/movie-directer01/crontab` の cron も GPU を使います。
  - 常駐サーバーは上記の GPU レーンで ComfyUI のキューと直列化されています。そのため cron を止める必要はありません。
  - それ以外の GPU 作業（ベンチマーク、`LANE=0` での起動など）は、必ず `benchmarks/rtx4090/gpu_session.sh <コマンド>` を通して実行します。
    このスクリプトは、ComfyUI のキューが空でなければ起動を拒否します。起動すると cron を `crontab.paused-housho` に退避し、ComfyUI のモデルを解放します。終了時には trap で cron を元に戻します。
    レーンの llama-server が動いている間は VRAM を約 23GB 使うため、`curl localhost:20563/lane` が `down` になってから実行します。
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

- `Muse-Glimmer-1.5-30B-CHiPS-Abliterated-V2-UD-IQ4_XS.gguf`: llama-server 用（アンセンサー版、既定。Kujirachan/Muse-Glimmer-1.5-30B-CHiPS-Abliterated-V2-GGUF、sha256 `52466524…`）
- `Muse-Glimmer-1.5-30B-UD-IQ4_XS.gguf`: llama-server 用の元の版（`MODEL=` で戻せる）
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

- `bd list --status=open` と `bd list --status=in_progress` で確認してください。
- `housho-87w`（housho3090 で公式の Q4_K ファイルを読み込む件）は、パッチ `patches/housho3090-c035add-q4k-embedding.patch` として完成しています。`~/workspace/housho3090` 本体にはまだ適用していません。適用するかどうかはユーザーが決めます。手順は `docs/rtx4090.md` にあります。
- 着手するのは、ユーザーから依頼があったときだけにしてください。
