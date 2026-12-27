"""Use case: four people ask housho-serve at the same time for a self-contained HTML page each (RTX 4090).
Saves every page and a timing JSON.   python3 usecase_html.py <port> <out dir>"""
import json, os, re, sys, time, urllib.request, concurrent.futures as cf

PORT, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
URL = f"http://127.0.0.1:{PORT}/v1/chat/completions"
RULE = ("\n\n出力条件: 1 ファイルで完結する HTML（CSS と JavaScript はすべてインライン、外部の CDN・フォント・画像は読み込まない）。"
        "日本語 UI。スマホ幅でも崩れないこと。説明文は書かず、```html のコードブロック 1 つだけを出力すること。")
MEETING = """週次定例 2026-12-21（参加: 佐藤, 鈴木, 田中, 山本）
- 決済APIのタイムアウトが先週3回。原因はリトライ時の接続プール枯渇。暫定でプール20→50。恒久対応はバックオフ導入で、鈴木が12/30(水)まで。タイムアウト時のSlackアラートも鈴木（期限未定）。
- 管理画面のデザインレビュー完了。指摘12件、うちリリースブロッカー3件（権限のない人に削除ボタンが見える／日付がUTC表示／CSV文字化け）。リリースを1/9に延期。営業への連絡は田中が今週中。CSVはBOM付きUTF-8で直る見込み。
- インフラ費用が前月比+18%（主因はログ保存量）。保存期間90日→30日案を来週決定。影響調査は山本。監査ログは1年保存のため別バケット。
- 年末年始当番: 12/30は鈴木。1/2は未定。"""
TASKS = {
    "A_meeting_report": ("PM 佐藤さん", "次の議事録を、チームに共有する 1 枚の HTML レポートにしてください。上部に要約、アクションアイテムは担当者・期限・内容の表にして期限が近い順、"
                         "リリースブロッカーは赤系のバッジで目立たせ、最後に未決事項。\n\n" + MEETING),
    "B_bench_dashboard": ("インフラ 山本さん", "次の計測結果を見せるダッシュボード風の HTML ページを作ってください。並列数ごとの合計生成速度を SVG の棒グラフ（軸目盛と数値ラベル付き）で描き、"
                          "主要な数値をカードで並べ、下に表を置くこと。\n"
                          "対象: HOUSHO 推論サーバー / GPU RTX 4090 24GB / モデル Muse Glimmer 1.5 30B Q4_K / VRAM 17.5GB / 消費電力 270W\n"
                          "並列1: 41.4 tok/s, 並列2: 83.0, 並列3: 120.0, 並列4: 160.8（1本あたり 41.4 / 41.5 / 40.0 / 40.2）\n"
                          "4件の依頼を順番に処理: 85.9 秒、4件同時: 36.3 秒"),
    "C_backoff_simulator": ("バックエンド 鈴木さん", "指数バックオフ＋フルジッター（待ち時間 = random(0, min(cap, base × 2^attempt))）を体験できるインタラクティブなシミュレーターを作ってください。"
                            "base・cap・最大試行回数をスライダーで変えられ、「シミュレート」ボタンで 1 回分の待ち時間を棒グラフ（canvas）に描画し、上限線（min(cap, base×2^n)）も重ねて表示。"
                            "合計待ち時間も表示すること。"),
    "D_oncall_table": ("リーダー 田中さん", "年末年始（12/28〜1/4）の当番表を編集できる HTML を作ってください。メンバーは 佐藤・鈴木・田中・山本。"
                       "各日付の行で担当者をセレクトボックスで選べ、未割当の日は行を黄色で強調、画面上部に「未割当 N 日」と人ごとの担当日数を表示し、選択に合わせて即時更新。"
                       "初期値は 12/30 = 鈴木 のみ割当済み。"),
}

def call(prompt):
    body = {"messages": [{"role": "user", "content": prompt + RULE}], "max_tokens": 6000, "reasoning_effort": "low"}
    t = time.time()
    d = json.load(urllib.request.urlopen(urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=1800))
    u = d["usage"]
    return {"wall": time.time() - t, "prompt": u["prompt_tokens"], "gen": u["completion_tokens"],
            "reasoning": u.get("completion_tokens_details", {}).get("reasoning_tokens", 0),
            "finish": d["choices"][0].get("finish_reason"), "text": d["choices"][0]["message"].get("content") or ""}

call("hi")
t0 = time.time()
with cf.ThreadPoolExecutor(4) as ex:
    res = dict(zip(TASKS, ex.map(lambda k: call(TASKS[k][1]), TASKS)))
total = time.time() - t0
summary = {"total_wall": total, "tasks": {}}
for k, r in res.items():
    m = re.search(r"```html\s*\n(.*?)```", r["text"], re.S)
    html = m.group(1) if m else r["text"]
    open(f"{OUT}/{k}.html", "w").write(html)
    summary["tasks"][k] = {"who": TASKS[k][0], **{x: r[x] for x in ("wall", "prompt", "gen", "reasoning", "finish")}, "html_bytes": len(html.encode()), "fenced": bool(m)}
    print(k, f"{r['wall']:.1f}s gen {r['gen']} finish {r['finish']} html {len(html)} chars", flush=True)
summary["gen_total"] = sum(r["gen"] for r in res.values())
print(f"total {total:.1f}s, {summary['gen_total']} tok, {summary['gen_total'] / total:.1f} tok/s")
json.dump(summary, open(f"{OUT}/timing.json", "w"), ensure_ascii=False, indent=1)
