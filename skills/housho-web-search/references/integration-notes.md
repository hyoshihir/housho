# RustXNG 統合メモ

## RustXNG API（実測）

- Base: `http://127.0.0.1:29483`（`rustxng --bind 0.0.0.0 --port 29483` で常駐していることもある）
- `GET /healthz` → `OK`
- `GET /search?q=<query>&format=json&max_results=<n>` → `{"results": [{"title", "url", "content" (snippet), "engines", "score", ...}], ...}`
- `GET /scrape?url=<url>&formats=markdown,links` → ページ本文を Markdown 化（未使用。将来の `web_fetch` ツール候補）
- API キー不要。BYOK（Exa/Tavily 等）は設定時のみ。

## housho 側の実装箇所（`cli/housho_code.py`）

- `TOOLS`（OpenAI 形式のツール定義）に `web_search` エントリを追加
- `Tools.t_web_search(query, max_results=5)`：`urllib.request` で `/search` を叩き、番号付き `title / url / snippet(300字)` に整形。`max_results` は 1〜20 にクランプ、タイムアウト 30 秒
- `READ_ONLY` に `web_search` を追加 → plan モードでも無確認で許可
- エンドポイント: `HOUSHO_WEB_SEARCH_URL` 環境変数（既定 `http://127.0.0.1:29483`）
- 失敗時は `error: web search unavailable at ...` を返しセッションは継続（既存ツールの規約）

## 検証済み（2026-12-30）

- モック `/v1/chat/completions` サーバ経由: ツール呼び出し → 実 RustXNG 検索 → 結果返却が通る
- 実モデル経由: `llama-server`（Muse Glimmer 1.5 30B UD-IQ4_XS、ゲート `127.0.0.1:20561`）が `web_search` を自発的に呼び、要約回答した

## C++ サーバ側への拡張（未実装）

- 設計上は `include/housho/agent.h` の `Tool{name, description, params, fn}` と `Runtime::add_tool()`（`src/agent/agent.cpp`）で追加可能。パース（`chat_format.cpp`）はツール名非依存なので変更不要。
- 障害: cpp-httplib は `src/server/serve.cpp`（サーバ側）のみリンク。`housho` ライブラリへの `httplib.cpp` 組込み、ブロッキング実行（`WaitIo`）、`AgentConfig` フラグによる有効化ゲートが必要。
- 判断: 検索は揮発的な外部依存なので推論エンジン本体には持ち込まず、Python CLI 側に残すのが既定。評価ハーネス向けの `housho-serve` エージェントでも検索が要るようになったら検討する。
