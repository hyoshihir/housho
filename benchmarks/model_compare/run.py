#!/usr/bin/env python3
"""Compare two chat endpoints on auto-graded tasks (math/logic, Japanese, coding with tests, extraction, format).

Each model runs with its own defaults (sampling, reasoning); only max_tokens is fixed. Both endpoints here are
serialized by ComfyUI's queue, so the models are run one after the other, never interleaved.

Usage: python3 benchmarks/model_compare/run.py [--models housho,qwen3.8] [--only id,id] [--dry] [--out FILE]
"""
import argparse, datetime, itertools, json, os, re, subprocess, sys, tempfile, time, urllib.request
from fractions import Fraction

MODELS = {
    "housho": {"url": "http://127.0.0.1:20561/v1/chat/completions", "model": "housho"},
    "qwen3.8": {"url": "http://127.0.0.1:20391/v1/chat/completions", "model": "qwen3.8"},
}
ANS = "\n\n最後の行に「答え: <答え>」の形式で答えだけを書いてください。"
CODE = "\n\nPython 3 のコードを1つの ```python コードブロックで示してください（標準ライブラリのみ。テストや入出力のコードは不要）。"


# ---------- reference answers computed here, not typed by hand ----------
def _three_digit():
    return sum(1 for n in range(100, 1000) if sum(map(int, str(n))) == 15 and n % 7 == 0)


def _liars():
    # A: "B is a liar"  B: "C is a liar"  C: "A and B are both liars"
    sols = []
    for a, b, c in itertools.product([True, False], repeat=3):
        if a == (not b) and b == (not c) and c == ((not a) and (not b)):
            sols.append("".join(n for n, h in zip("ABC", (a, b, c)) if h))
    assert len(sols) == 1
    return sols[0]


def _weekday():
    d = datetime.date(2026, 12, 31) + datetime.timedelta(days=100)
    return "月火水木金土日"[d.weekday()]


def _coprime30():
    return sum(1 for n in range(1, 101) if n % 2 and n % 3 and n % 5)


def _dice():
    return Fraction(sum(1 for t in itertools.product(range(1, 7), repeat=3) if sum(t) == 10), 216)


def num(s):
    s = s.replace(",", "").replace("，", "")
    m = re.search(r"-?\d+(?:\.\d+)?", s)
    return float(m.group()) if m else None


def final_answer(text):
    ms = re.findall(r"答え\s*[:：]\s*(.+)", text)
    return ms[-1].strip().strip("*`「」 ") if ms else None


def g_num(expected):
    def g(text):
        a = final_answer(text)
        return a is not None and num(a) is not None and abs(num(a) - expected) < 1e-6, a
    return g


def g_text(pred):
    def g(text):
        a = final_answer(text)
        return a is not None and pred(a), a
    return g


def code_block(text):
    bs = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    return max(bs, key=len) if bs else None


def g_code(tests):
    def g(text):
        src = code_block(text)
        if not src:
            return False, "no code block"
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "t.py")
            open(p, "w").write(src + "\n\n" + tests + "\nprint('ALLOK')\n")
            try:
                r = subprocess.run([sys.executable, "-I", p], capture_output=True, text=True, timeout=20, cwd=d)
            except subprocess.TimeoutExpired:
                return False, "timeout"
        ok = "ALLOK" in r.stdout
        return ok, "pass" if ok else (r.stderr.strip().splitlines() or ["fail"])[-1][:160]
    return g


def g_json(expected):
    def g(text):
        m = re.search(r"```(?:json)?\s*\n(.*?)```", text, re.S)
        raw = m.group(1) if m else text[text.find("{"): text.rfind("}") + 1]
        try:
            o = json.loads(raw)
        except ValueError as e:
            return False, f"bad json: {e}"
        return o == expected, json.dumps(o, ensure_ascii=False)[:160]
    return g


def g_format(text):
    body = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    lines = [l for l in body.splitlines() if l.strip()]
    ok = (len(lines) == 3 and all(l.startswith("・") for l in lines)
          and all(len(l) - 1 <= 20 for l in lines) and all("。" not in l for l in lines)
          and not re.search(r"[A-Za-z]", body))
    return ok, " / ".join(lines)[:160]


TASKS = [
    # math / logic
    ("m1", "math", "各桁の数字の和が15で、かつ7で割り切れる3桁の正の整数はいくつありますか。" + ANS, g_num(_three_digit())),
    ("m2", "math", "時計が3時40分を指しているとき、長針と短針がなす小さいほうの角度は何度ですか。" + ANS, g_num(130)),
    ("m3", "math", "1から100までの整数のうち、2でも3でも5でも割り切れないものはいくつありますか。" + ANS, g_num(_coprime30())),
    ("m4", "math", "公平なサイコロを3個同時に振ったとき、出た目の和がちょうど10になる確率を既約分数で答えてください。" + ANS,
     g_text(lambda a: a.replace(" ", "").replace("／", "/") == f"{_dice().numerator}/{_dice().denominator}")),
    ("m5", "logic", "A、B、Cの3人はそれぞれ「常に本当のことを言う正直者」か「常に嘘をつく嘘つき」のどちらかです。"
     "A「Bは嘘つきだ」、B「Cは嘘つきだ」、C「AとBは2人とも嘘つきだ」。正直者を全員、アルファベットで答えてください"
     "（例: AC）。" + ANS, g_text(lambda a: "".join(sorted(set(re.findall(r"[ABC]", a)))) == _liars())),
    ("m6", "logic", "2026年12月31日（木曜日）の100日後は何曜日ですか。漢字1文字（例: 月）で答えてください。" + ANS,
     g_text(lambda a: a.strip("曜日 ") == _weekday())),
    ("m7", "math", "ある商品を定価の2割引きで売ると、仕入れ値の1割2分の利益が出ます。仕入れ値が5000円のとき、定価は何円ですか。" + ANS,
     g_num(5000 * 1.12 / 0.8)),
    # Japanese
    ("j1", "japanese", "「とうきょうとっきょきょかきょく」というひらがなの文字列に、「きょ」という2文字の並びは何回現れますか。" + ANS,
     g_num("とうきょうとっきょきょかきょく".count("きょ"))),
    ("j2", "japanese", "次の文章を読んで質問に答えてください。\n\n"
     "佐藤さんは月曜に京都に着き、火曜まで滞在して、水曜の朝に大阪へ移動した。田中さんは佐藤さんの1日後に京都に着き、"
     "佐藤さんが大阪へ移動した翌日まで京都にいた。鈴木さんは田中さんと同じ日に京都に着いたが、佐藤さんが京都を離れる前日に帰った。\n\n"
     "質問: 3人全員が同じ日に京都にいた曜日はありますか。あれば曜日を漢字1文字で、なければ「なし」と答えてください。" + ANS,
     g_text(lambda a: a.strip("曜日 ") == "火")),
    ("j3", "japanese", "「彼は医者になるつもりはなかったが、親の強い勧めを断り切れなかった」という文から確実に言えることを、"
     "次から1つ選んで記号で答えてください。\nア: 彼は医者になった\nイ: 親は彼に医者になることを勧めた\n"
     "ウ: 彼は医者になりたかった\nエ: 彼は親と仲が悪い" + ANS, g_text(lambda a: a.strip()[:1] == "イ")),
    ("j4", "format", "日本の四季のうち「冬」の特徴を説明してください。条件: ちょうど3行。各行は「・」で始める。"
     "各行は「・」を除いて20文字以内。句点「。」を使わない。アルファベットを使わない。前置きや後書きは書かない。", g_format),
    # coding
    ("c1", "code", "ローマ数字の文字列を整数に変換する関数 roman_to_int(s: str) -> int を書いてください（1〜3999）。" + CODE,
     g_code("assert roman_to_int('III')==3\nassert roman_to_int('LVIII')==58\nassert roman_to_int('MCMXCIV')==1994\n"
            "assert roman_to_int('MMMCMXCIX')==3999\nassert roman_to_int('XLIV')==44")),
    ("c2", "code", "区間のリストを受け取り、重なる区間（端点が接するものも含む）を統合して開始位置順に返す関数 "
     "merge_intervals(xs: list[list[int]]) -> list[list[int]] を書いてください。入力は未ソートかもしれません。" + CODE,
     g_code("assert merge_intervals([[1,3],[2,6],[8,10],[15,18]])==[[1,6],[8,10],[15,18]]\n"
            "assert merge_intervals([[1,4],[4,5]])==[[1,5]]\nassert merge_intervals([])==[]\n"
            "assert merge_intervals([[5,7],[1,2],[2,3],[6,9]])==[[1,3],[5,9]]\nassert merge_intervals([[1,10],[2,3]])==[[1,10]]")),
    ("c3", "code", "西暦の日付を和暦の年表記に変換する関数 to_wareki(y: int, m: int, d: int) -> str を書いてください。"
     "明治以降の元号（明治は1868年1月25日から扱えばよい）に対応し、元年は「元年」と書きます。"
     "改元日は新元号です（大正: 1912/7/30、昭和: 1926/12/25、平成: 1989/1/8、令和: 2019/5/1）。例: to_wareki(2019,5,1) == '令和元年'。" + CODE,
     g_code("assert to_wareki(2019,5,1)=='令和元年'\nassert to_wareki(2019,4,30)=='平成31年'\nassert to_wareki(1989,1,7)=='昭和64年'\n"
            "assert to_wareki(1989,1,8)=='平成元年'\nassert to_wareki(2026,12,31)=='令和8年'\nassert to_wareki(1926,12,25)=='昭和元年'\n"
            "assert to_wareki(1912,7,29)=='明治45年'\nassert to_wareki(1912,7,30)=='大正元年'\nassert to_wareki(1900,1,1)=='明治33年'")),
    ("c4", "code", "容量 capacity の LRU キャッシュ class LRUCache を書いてください。get(key) は値を返し（なければ -1）、"
     "put(key, value) は追加・更新し、容量を超えたら最も長く使われていないキーを捨てます。get も「使用」に数えます。" + CODE,
     g_code("c=LRUCache(2)\nc.put(1,1);c.put(2,2)\nassert c.get(1)==1\nc.put(3,3)\nassert c.get(2)==-1\nc.put(4,4)\n"
            "assert c.get(1)==-1 and c.get(3)==3 and c.get(4)==4\nc.put(3,30)\nc.put(5,5)\nassert c.get(4)==-1 and c.get(3)==30")),
    ("c5", "code", "\"1h30m15s\"、\"45m\"、\"2h\"、\"90s\"、\"1h5s\" のような時間表記を秒数に変換する関数 "
     "parse_duration(s: str) -> int を書いてください。単位は h/m/s で、この順に0回か1回ずつ現れます。"
     "不正な文字列（空文字、未知の単位、順序違い、数字のない単位、単位のない数字）では ValueError を送出してください。" + CODE,
     g_code("assert parse_duration('1h30m15s')==5415\nassert parse_duration('45m')==2700\nassert parse_duration('2h')==7200\n"
            "assert parse_duration('90s')==90\nassert parse_duration('1h5s')==3605\n"
            "for bad in ['', '5x', '30m1h', 'h', '10', '1h1h']:\n    try:\n        parse_duration(bad)\n    except ValueError:\n        pass\n"
            "    else:\n        raise AssertionError(bad)")),
    ("c6", "code", "次の関数はリストの中央値を返すはずですが、バグがあります。正しく直した median(xs) を書いてください"
     "（空リストでは ValueError、偶数個なら中央2つの平均）。\n\n```python\ndef median(xs):\n    xs.sort()\n    n = len(xs)\n"
     "    if n % 2 == 0:\n        return xs[n // 2]\n    return (xs[n // 2] + xs[n // 2 + 1]) / 2\n```\n\n"
     "引数のリストを書き換えないようにもしてください。" + CODE,
     g_code("a=[3,1,2]\nassert median(a)==2 and a==[3,1,2]\nassert median([4,1,3,2])==2.5\nassert median([5])==5\n"
            "try:\n    median([])\nexcept ValueError:\n    pass\nelse:\n    raise AssertionError('empty')")),
    # extraction
    ("x1", "extract", "次の文から人物情報を抜き出し、キー name（文字列）、age（整数）、city（文字列）、hobbies（文字列の配列、"
     "登場順）を持つJSONオブジェクトだけを ```json コードブロックで出力してください。\n\n"
     "「はじめまして、山本花子と申します。来月で35になりますが、今はまだ34歳です。生まれは札幌ですが、"
     "現在は福岡に住んでいます。週末は登山をしたり、写真を撮ったりしています。以前は将棋も指していましたが今はやめました。」",
     g_json({"name": "山本花子", "age": 34, "city": "福岡", "hobbies": ["登山", "写真"]})),
]


def ask(cfg, prompt, max_tokens):
    body = {"model": cfg["model"], "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens}
    req = urllib.request.Request(cfg["url"], json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=1900) as r:
        o = json.load(r)
    dt = time.time() - t0
    ch = o["choices"][0]
    msg = ch["message"]
    return {"content": msg.get("content") or "", "reasoning": msg.get("reasoning_content") or "",
            "finish": ch.get("finish_reason"), "usage": o.get("usage") or {}, "seconds": round(dt, 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="housho,qwen3.8")
    ap.add_argument("--only", default="")
    ap.add_argument("--max-tokens", type=int, default=12000)
    ap.add_argument("--dry", action="store_true", help="print the reference answers and check the graders, no model")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    tasks = [t for t in TASKS if not a.only or t[0] in a.only.split(",")]
    if a.dry:
        print("three_digit", _three_digit(), "liars", _liars(), "weekday", _weekday(), "coprime30", _coprime30(),
              "dice", _dice(), "kyo", "とうきょうとっきょきょかきょく".count("きょ"), "m7", 5000 * 1.12 / 0.8)
        print(len(tasks), "tasks")
        return
    out = a.out or f"benchmarks/model_compare/results-{time.strftime('%Y%m%d-%H%M')}.json"
    res = []
    for m in a.models.split(","):
        for tid, cat, prompt, grade in tasks:
            try:
                r = ask(MODELS[m], prompt, a.max_tokens)
                ok, got = grade(r["content"])
            except Exception as e:  # noqa: BLE001 - recorded as a failure, never retried
                r, ok, got = {"error": str(e)[:300], "seconds": None, "usage": {}, "finish": None}, False, "error"
            res.append({"model": m, "id": tid, "cat": cat, "ok": ok, "got": got, **r})
            u = r.get("usage") or {}
            print(f"{m:8} {tid:3} {'OK ' if ok else 'NG '} {r.get('seconds')}s out={u.get('completion_tokens')} "
                  f"finish={r.get('finish')} got={str(got)[:70]!r}", flush=True)
            json.dump(res, open(out, "w"), ensure_ascii=False, indent=1)
    print("wrote", out)
    for m in a.models.split(","):
        rs = [x for x in res if x["model"] == m]
        secs = [x["seconds"] for x in rs if x["seconds"]]
        toks = [x["usage"].get("completion_tokens") or 0 for x in rs]
        print(f"{m}: {sum(x['ok'] for x in rs)}/{len(rs)}  total {sum(secs):.0f}s  median {sorted(secs)[len(secs)//2] if secs else 0:.1f}s"
              f"  out tokens {sum(toks)}")


if __name__ == "__main__":
    main()
