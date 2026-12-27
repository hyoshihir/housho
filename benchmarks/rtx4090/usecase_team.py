"""Use case: four people of a dev team ask one housho-serve at the same time (RTX 4090).
Runs each task alone, then 3 and 4 at once; plus a fixed-length decode scaling run (1-4 streams).
Writes a Markdown report with every answer.   python3 usecase_team.py <port> <out.md>"""
import json, os, sys, time, urllib.request, concurrent.futures as cf

PORT, OUT = sys.argv[1], sys.argv[2]
URL = f"http://127.0.0.1:{PORT}/v1/chat/completions"

MEETING = """# 週次定例 2026-12-21（参加: 佐藤, 鈴木, 田中, 山本）
佐藤: 決済APIのタイムアウトが先週3回発生。原因はリトライ時に接続プールが枯渇していたこと。暫定でプールを20→50に増やした。恒久対応はリトライのバックオフ導入で、来週水曜までに鈴木さんが対応予定。
鈴木: 了解。バックオフは指数バックオフ＋ジッターで実装する。あわせてタイムアウト時のアラートをSlackに飛ばしたい。
田中: 新しい管理画面のデザインレビューが終わった。指摘は12件で、うち3件はリリースブロッカー（権限のない人にも削除ボタンが見える、日付が UTC 表示、CSV 出力が文字化け）。年内リリースは厳しいので 1/9 にずらしたい。
山本: 1/9 で問題ない。ただし営業に共有が必要なので、田中さんから今週中に連絡してほしい。それと CSV の文字化けは BOM 付き UTF-8 にすれば直るはず。
佐藤: インフラ費用が前月比 18% 増。主因はログ保存量の増加。ログの保存期間を 90 日→30 日にする案を来週の定例で決めたい。山本さん、影響範囲を調べてもらえますか。
山本: 調べます。監査ログだけは 1 年保存が必要なので別バケットに分ける方向で。
田中: 年末年始の当番表がまだ埋まっていない。12/30 と 1/2 が空き。
鈴木: 12/30 は自分が入る。1/2 は未定。
"""

BUGGY = '''def merge_intervals(intervals):
    intervals.sort()
    merged = []
    for start, end in intervals:
        if merged and start < merged[-1][1]:
            merged[-1][1] = end
        else:
            merged.append([start, end])
    return merged

def average(xs):
    return sum(xs) / len(xs)

cache = {}
def fetch_user(uid, db=[]):
    if uid in cache:
        return cache[uid]
    user = db.query(uid)
    cache[uid] = user
    db.append(uid)
    return user
'''

TASKS = {
    "A 議事録→アクション": ("PM の佐藤さん", f"次の議事録から、担当者・期限・内容を表形式のアクションアイテムに整理し、最後に未決事項を箇条書きにしてください。\n\n{MEETING}"),
    "B コード生成": ("バックエンドの鈴木さん", "Python で、指数バックオフ＋フルジッターのリトライデコレータ `retry(max_attempts=5, base=0.5, cap=10.0, exceptions=(Exception,))` を実装してください。型ヒント付き、同期関数のみ対応。pytest のテストも 3 つ書いてください（time.sleep は monkeypatch）。"),
    "C コードレビュー": ("レビュー担当の田中さん", f"次の Python コードのバグと問題点を、重要度順に指摘し、それぞれ修正版のコードを示してください。\n\n```python\n{BUGGY}```"),
    "D 英文メール": ("営業連絡の山本さん", "海外の取引先（Acme Corp の Ms. Johnson）宛てに、管理画面の新バージョンのリリースを 12 月末から 1 月 9 日に延期するお詫びと理由（品質上の重大な指摘 3 件の修正のため）を伝える、丁寧で簡潔な英文ビジネスメールを書いてください。件名も付けてください。"),
}

def call(prompt, max_tokens=1500, ignore_eos=False, effort="low"):
    body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens, "reasoning_effort": effort}
    if ignore_eos: body.update(ignore_eos=True, temperature=0)
    if os.environ.get("TEMPLATE_KWARGS"): body["chat_template_kwargs"] = {"reasoning_effort": effort}   # llama-server
    t = time.time()
    d = json.load(urllib.request.urlopen(urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=1800))
    w = time.time() - t
    u = d["usage"]
    return {"wall": w, "prompt": u["prompt_tokens"], "gen": u["completion_tokens"],
            "reasoning": u.get("completion_tokens_details", {}).get("reasoning_tokens", 0),
            "text": d["choices"][0]["message"].get("content") or ""}

def batch(names):
    t = time.time()
    with cf.ThreadPoolExecutor(len(names)) as ex:
        res = dict(zip(names, ex.map(lambda n: call(TASKS[n][1]), names)))
    return res, time.time() - t

call("hi", 8)  # warm-up
rep = ["# HOUSHO on RTX 4090 — 開発チーム 4 人の同時利用", "",
       "Muse Glimmer 1.5 30B (Q4_K), `scripts/serve_rtx4090.sh` (`--seqs 5 --snapshots 1`, `HOUSHO_MUSE_TC_BIG=0`), reasoning_effort=low, 公式サンプリング既定値。各 1 回の計測。", ""]

# 1) fixed-length decode scaling
rep += ["## 1. 生成スループット（固定 600 トークン, temperature 0）", "", "| 並列数 | 合計 tok/s | 1 本あたり tok/s | 全体時間 |", "|---|---|---|---|"]
scaling = {}
for n in (1, 2, 3, 4):
    t = time.time()
    with cf.ThreadPoolExecutor(n) as ex:
        rs = list(ex.map(lambda i: call(f"Write a long, detailed story about robot number {i}.", 600, ignore_eos=True), range(n)))
    w = time.time() - t; tot = sum(r["gen"] for r in rs)
    scaling[n] = tot / w
    rep.append(f"| {n} | {tot / w:.1f} | {tot / n / w:.1f} | {w:.1f} s |")
    print(f"scaling {n}: {tot / w:.1f} tok/s", flush=True)
rep.append("")

# 2) use case: each alone, then 3 at once (A,B,C), then 4 at once
alone = {}
for n in TASKS:
    alone[n] = call(TASKS[n][1]); print("alone", n, f"{alone[n]['wall']:.1f}s", flush=True)
r3, w3 = batch(list(TASKS)[:3]); print(f"3 at once {w3:.1f}s", flush=True)
r4, w4 = batch(list(TASKS)); print(f"4 at once {w4:.1f}s", flush=True)
seq_sum = sum(a["wall"] for a in alone.values())
rep += ["## 2. ユースケース: 4 人が同時に依頼", "",
        "| 依頼 | 依頼者 | プロンプト tok | 生成 tok (うち思考) | 単独 | 4 並列時 |", "|---|---|---|---|---|---|"]
for n, (who, _) in TASKS.items():
    a, b = alone[n], r4[n]
    rep.append(f"| {n} | {who} | {b['prompt']} | {b['gen']} ({b['reasoning']}) | {a['wall']:.1f} s | {b['wall']:.1f} s |")
g4 = sum(r["gen"] for r in r4.values())
rep += ["", f"- 1 件ずつ順番に処理した場合の合計: **{seq_sum:.1f} s**",
        f"- 3 件同時 (A,B,C): **{w3:.1f} s**（合計 {sum(r['gen'] for r in r3.values())} tok, {sum(r['gen'] for r in r3.values()) / w3:.1f} tok/s）",
        f"- 4 件同時: **{w4:.1f} s**（合計 {g4} tok, {g4 / w4:.1f} tok/s）。全員の回答が揃うまで順番待ちの {w4 / seq_sum * 100:.0f}% の時間", ""]
rep += ["## 3. 回答（4 並列時の出力そのまま）", ""]
for n, (who, prompt) in TASKS.items():
    rep += [f"### {n}（{who}）", "", "<details><summary>依頼文</summary>", "", prompt, "", "</details>", "", r4[n]["text"], "", "---", ""]
open(OUT, "w").write("\n".join(rep))
json.dump({"scaling": scaling, "alone": {k: {x: v[x] for x in ("wall", "prompt", "gen")} for k, v in alone.items()},
           "w3": w3, "w4": w4, "seq_sum": seq_sum}, open(OUT.replace(".md", ".json"), "w"), ensure_ascii=False, indent=1)
print("wrote", OUT)
