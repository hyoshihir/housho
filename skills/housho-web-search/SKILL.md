---
name: housho-web-search
description: "housho (housho-code / housho-serve) で Web 検索を使いたいときに使う。RustXNG の自ホストメタ検索サーバ (http://127.0.0.1:29483) を使う web_search ツールの追加・検証・トラブルシュート、ネット調査の依頼、'検索機能を入れたい' 'web_search が使えない' 'RustXNG を使って調べたい' 'ネットも調べて' などの場合。Web search integration for housho via the local RustXNG metasearch server."
---

# housho Web 検索（RustXNG）

housho の `web_search` ツールは、API キー不要の自ホストメタ検索サーバ **RustXNG**（https://github.com/RustXNG/RustXNG、デフォルト `http://127.0.0.1:29483`）の JSON API を叩くだけ。実装は `cli/housho_code.py` の `t_web_search()`（`TOOLS` 定義 + `READ_ONLY` 追加のみ）。C++ サーバ側には入れていない。

## 前提確認（まずこれ）

1. RustXNG が動いているか確認する: `curl -sS -m 3 http://127.0.0.1:29483/healthz` → `OK` が返れば OK。
2. 動いていなければ起動する: `rustxng`（インストール済みなら `which rustxng`）。未インストールなら `cargo install rustxng --locked`、または GitHub Releases のバイナリ。デフォルト bind は `127.0.0.1:29483`。
3. エンドポイント変更時は環境変数 `HOUSHO_WEB_SEARCH_URL` を使う。

## 動作確認（実モデル経由）

推論サーバ（このマシンでは llama.cpp の `llama-server`、ゲート経由 `http://127.0.0.1:20561`）が動いていれば、CLI で実モデルに検索させる:

```bash
timeout 300 python3 cli/housho_code.py -p "What is RustXNG? Use the web_search tool to check, then summarize in one sentence." \
  --url http://127.0.0.1:20561 --no-stream --no-status --no-warm --no-skills --no-escalate --no-task --max-turns 5
```

期待出力: `▶ web_search {"query": ...}` が出て、RustXNG の結果がツール出力に現れ、モデルが要約して回答する。`--url` は `scripts/serve_llamacpp_rtx4090.sh` が使うポート（既定 20561、ゲートが 20561、llama-server 本体は 20563）に合わせる。

## 動作確認（モデル不要）

`scripts/check_web_search.py` を実行する。`Tools.t_web_search()` を直接叩き、実 RustXNG への検索と、サーバ停止時のエラーメッセージを確認する。

```bash
python3 skills/housho-web-search/scripts/check_web_search.py
```

## トラブルシュート

| 症状 | 原因・対処 |
|---|---|
| `error: web search unavailable at ... Connection refused` | RustXNG 未起動。上の「前提確認」へ。 |
| ツールがモデルに提示されない | `cli/housho_code.py` の `TOOLS` に `web_search` がない（古いブランチ）。`READ_ONLY` への追加も確認。 |
| 検索結果が空 `(no results for ...)` | クエリの問題。RustXNG 側で `curl -G 'http://127.0.0.1:29483/search' --data-urlencode 'q=...' -d format=json` を直接叩いて確認。 |
| C++ サーバ（`housho-serve`）側で使いたい | 未実装。`include/housho/agent.h` の `Runtime::add_tool()` 経由で `builtin_tools()` に追加する設計。httplib はサーバ側のみリンクされている点に注意。詳細は `references/integration-notes.md`。 |

## 追加リソース

- **`scripts/check_web_search.py`** — モデル不要の動作確認スクリプト
- **`references/integration-notes.md`** — 実装の要点（API 仕様・統合箇所・C++ 側への拡張メモ）
