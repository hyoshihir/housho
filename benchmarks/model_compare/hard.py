#!/usr/bin/env python3
"""Harder auto-graded set for run.py (21 tasks). Reference answers are computed here (brute force), not typed.

Usage: python3 benchmarks/model_compare/hard.py [--models housho,qwen3.8] [--only id,id] [--dry] [--out FILE]
"""
import datetime, itertools, os, re, sys
from fractions import Fraction

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run  # noqa: E402
from run import ANS, CODE, final_answer, g_code, g_json, g_num, g_text  # noqa: E402

# ---------------- references ----------------
DIGIT30 = sum(1 for n in range(1, 1_000_001) if sum(map(int, str(n))) == 30)


def _catalan(n):
    from math import comb
    return comb(2 * n, n) // (n + 1)


def _sigma(n):
    return sum(d for d in range(1, n + 1) if n % d == 0) if n < 10**5 else None


def _sigma_sq(n):   # sigma(n^2) from the factorization of n
    f, m, p = {}, n, 2
    while p * p <= m:
        while m % p == 0:
            f[p] = f.get(p, 0) + 1
            m //= p
        p += 1
    if m > 1:
        f[m] = f.get(m, 0) + 1
    r = 1
    for p, e in f.items():
        r *= (p ** (2 * e + 1) - 1) // (p - 1)
    return r


def _knaves5():
    sols = []
    for t in itertools.product([True, False], repeat=5):
        A, B, C, D, E = t
        st = [not B, A == E, (not D) or E, C and not A, B or D]
        if all(h == s for h, s in zip(t, st)):
            sols.append("".join(n for n, h in zip("ABCDE", t) if h))
    assert len(sols) == 1, sols
    return sols[0]


def _nth_weekday(y, m, wd, k):
    d = datetime.date(y, m, 1)
    d += datetime.timedelta(days=(wd - d.weekday()) % 7)
    return d + datetime.timedelta(weeks=k - 1)


SEIJIN, UMI = _nth_weekday(2027, 1, 0, 2), _nth_weekday(2027, 7, 0, 3)
DAYS_HOL = (UMI - SEIJIN).days

SENT = "今日は、東京駅から新幹線に乗って、午後三時ごろ名古屋に着きました。"

PEOPLE = ["青木", "井上", "上田", "江口", "大野"]
DAYS = "月火水木金"


def _schedule():
    sols = []
    for perm in itertools.permutations(range(5)):
        d = dict(zip(PEOPLE, perm))   # person -> day index
        if (d["青木"] < d["井上"] and d["上田"] != 2 and d["江口"] == d["大野"] + 1 and d["井上"] != 4
                and d["青木"] != 0 and d["上田"] > d["江口"]):
            sols.append(d)
    thu = {next(p for p, i in s.items() if i == 3) for s in sols}
    assert len(thu) == 1, sols
    return thu.pop(), len(sols)


THU, _NSCHED = _schedule()

SMALL = set("ゃゅょぁぃぅぇぉゎ")


def _morae(line):
    return sum(1 for ch in line if ch not in SMALL)


def g_haiku(text):
    body = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    lines = [l.strip() for l in body.splitlines() if l.strip()]
    ok = len(lines) == 3 and all(re.fullmatch(r"[ぁ-ゖー]+", l) for l in lines) and [_morae(l) for l in lines] == [5, 7, 5]
    return ok, " / ".join(f"{l}({_morae(l)})" for l in lines)[:160]


def g_frac(expected):
    def g(text):
        a = final_answer(text)
        if a is None:
            return False, None
        s = a.replace(" ", "").replace("／", "/")
        m = re.search(r"(-?\d+)/(\d+)", s)
        if m:
            return Fraction(int(m.group(1)), int(m.group(2))) == expected, a
        v = run.num(s)
        return v is not None and abs(v - float(expected)) < 1e-9, a
    return g


# kanji numerals reference
def _kanji(n):
    if n == 0:
        return "零"
    D = "〇一二三四五六七八九"

    def four(x):
        s = ""
        for v, u in ((1000, "千"), (100, "百"), (10, "十")):
            q, x = divmod(x, v)
            if q:
                s += ("" if q == 1 else D[q]) + u
        return s + (D[x] if x else "")
    out = ""
    for v, u in ((10**12, "兆"), (10**8, "億"), (10**4, "万"), (1, "")):
        q, n = divmod(n, v)
        if q:
            out += (("一" if q == 1 and u else "") + four(q) if q == 1 and u else four(q)) + u
    return out.replace("一一", "一")


def _osa(a, b):
    d = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a) + 1):
        d[i][0] = i
    for j in range(len(b) + 1):
        d[0][j] = j
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            c = a[i - 1] != b[j - 1]
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + c)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                d[i][j] = min(d[i][j], d[i - 2][j - 2] + 1)
    return d[len(a)][len(b)]


OSA_CASES = [("ca", "abc"), ("abcdef", "abdcef"), ("kitten", "sitting"), ("", "abc"), ("abc", "abc"),
             ("abcd", "badc"), ("aabbcc", "ababcc"), ("tokyo", "kyoto")]

KANJI_CASES = [0, 7, 10, 11, 20, 110, 1000, 1010, 10000, 11000, 100010001, 20000000, 1000000000000,
               1234567890123456, 100100, 5000000000]

BASE = datetime.date(2027, 3, 10)
WD = "月火水木金土日"


def _rel_dates():
    mon_next = BASE + datetime.timedelta(days=7 - BASE.weekday())
    return [str(BASE + datetime.timedelta(days=3)), str(mon_next), str(mon_next + datetime.timedelta(days=11)),
            str(datetime.date(2027, 3, 31))]


SUDOKU = ("8........\n..36.....\n.7..9.2..\n.5...7...\n....457..\n...1...3.\n..1....68\n..85...1.\n.9....4..")

TIMETABLE = [("A", "B", 480, 510), ("A", "C", 490, 560), ("B", "C", 515, 545), ("B", "D", 520, 600),
             ("C", "D", 550, 580), ("C", "D", 546, 590), ("A", "D", 470, 700), ("B", "C", 505, 530),
             ("D", "E", 585, 620), ("D", "E", 600, 615), ("C", "E", 560, 640)]


def _earliest(tt, s, t, start):
    best = {s: start}
    for fr, to, dep, arr in sorted(tt, key=lambda x: x[2]):
        if fr in best and best[fr] <= dep and arr < best.get(to, 10**9):
            best[to] = arr
    return best.get(t, -1)


REGEX_TEST = r'''
import random, re
rnd = random.Random(7)
def rpat():
    out = []
    for _ in range(rnd.randint(1, 5)):
        out.append(rnd.choice("ab."))
        if rnd.random() < 0.5:
            out.append(rnd.choice("*+?"))
    return "".join(out)
for _ in range(3000):
    p = rpat(); s = "".join(rnd.choice("ab") for _ in range(rnd.randint(0, 7)))
    assert bool(match(p, s)) == bool(re.fullmatch(p, s)), (p, s)
assert match("a*", "") and not match("a+", "") and match(".?b", "b") and match("a.b+", "axbbb")
'''

TASKS = [
    ("hm1", "math", "1以上1,000,000以下の整数のうち、各桁の数字の和がちょうど30になるものはいくつありますか。" + ANS, g_num(DIGIT30)),
    ("hm2", "math", "座標平面上で点(0,0)から点(8,8)まで、x方向かy方向に1ずつ進む最短経路を考えます。"
     "途中で y > x となる点を一度も通らない経路は何通りありますか。" + ANS, g_num(_catalan(8))),
    ("hm3", "math", "よく切った52枚のトランプの山から1枚ずつめくり、最初のエースが出たところで止めます。"
     "めくった枚数（エースを含む）の期待値を既約分数で答えてください。" + ANS, g_frac(Fraction(53, 5))),
    ("hm4", "math", "2026の2乗の正の約数すべての和を求めてください。" + ANS, g_num(_sigma_sq(2026))),
    ("hm5", "logic", "A〜Eの5人はそれぞれ「常に本当のことを言う正直者」か「常に嘘をつく嘘つき」です。\n"
     "A「Bは嘘つきだ」\nB「AとEは同じ種類だ（2人とも正直者か、2人とも嘘つき）」\nC「Dは嘘つきであるか、またはEは正直者である（少なくとも一方が成り立つ）」\n"
     "D「Cは正直者で、かつAは嘘つきだ」\nE「BとDのうち少なくとも1人は正直者だ」\n"
     "正直者を全員、アルファベット順に続けて答えてください（例: ACE）。" + ANS,
     g_text(lambda a: "".join(sorted(set(re.findall(r"[A-E]", a)))) == _knaves5())),
    ("hm6", "logic", "日本の祝日で、成人の日は1月の第2月曜日、海の日は7月の第3月曜日です。"
     "2027年の成人の日から2027年の海の日まで何日ありますか（成人の日の翌日から数えて海の日当日までの日数）。" + ANS, g_num(DAYS_HOL)),
    ("hm7", "math", "ある仕事をAが1人ですると12日、Bが1人ですると18日かかります。2人で一緒に始めましたが、"
     "Aは途中で何日か休み（Bは休まず）、仕事は始めてから9日で終わりました。Aが休んだのは何日ですか。" + ANS, g_num(3)),
    ("hj1", "japanese", f"次の文の文字数を、句読点も1文字として数えてください。\n\n{SENT}" + ANS, g_num(len(SENT))),
    ("hj2", "japanese", "青木、井上、上田、江口、大野の5人が、月曜から金曜まで1日に1人ずつ発表します。\n"
     "・青木は井上より前の曜日に発表する\n・上田は水曜ではない\n・江口は大野の翌日に発表する\n・井上は金曜ではない\n"
     "・青木は月曜ではない\n・上田は江口より後の曜日に発表する\n木曜に発表するのは誰ですか。名字で答えてください。" + ANS,
     g_text(lambda a: a.strip("さん ") == THU)),
    ("hj3", "japanese", "「雨が降れば、試合は中止になる」という文が正しいとき、必ず正しいと言えるものを1つ選び、記号で答えてください。\n"
     "ア: 試合が中止になったなら、雨が降った\nイ: 試合が中止にならなかったなら、雨は降らなかった\n"
     "ウ: 雨が降らなければ、試合は行われる\nエ: 試合が行われたなら、晴れていた" + ANS, g_text(lambda a: a.strip()[:1] == "イ")),
    ("hj4", "japanese", "冬をテーマにした俳句（五・七・五）を1句作ってください。条件: ひらがなだけで書く（漢字・カタカナ・記号・空白を使わない）。"
     "3行に分けて1行に1句ずつ書く。拗音の小さい「ゃ・ゅ・ょ」は前の字と合わせて1音、促音「っ」と撥音「ん」と長音「ー」は1音と数える。"
     "俳句の3行以外は何も書かない。", g_haiku),
    ("hj5", "japanese", "敬語の使い方として誤っているものを1つ選び、記号で答えてください。\n"
     "ア: （生徒が先生に）先生がおっしゃったとおりにやってみました。\n"
     "イ: （社員が取引先に）弊社の社長がおっしゃっていました。\n"
     "ウ: （客に）資料を拝見しました。\n"
     "エ: （客に）冷めないうちにお召し上がりください。" + ANS, g_text(lambda a: a.strip()[:1] == "イ")),
    ("hc1", "code", "四則演算の式の文字列を評価する関数 eval_expr(s: str) -> fractions.Fraction を書いてください。"
     "整数、+ - * /、括弧、単項マイナス、空白に対応し、結果は正確な Fraction で返します。eval や exec は使わないでください。"
     "0での除算は ZeroDivisionError にしてください。" + CODE,
     g_code("from fractions import Fraction as F\nassert eval_expr('2*(3+4)-5/2')==F(23,2)\nassert eval_expr('1/3')==F(1,3) and isinstance(eval_expr('1/3'),F)\n"
            "assert eval_expr('-(-3)')==3\nassert eval_expr('2*-3')==-6\nassert eval_expr(' ( (1) ) ')==1\nassert eval_expr('10-4-3')==3\n"
            "assert eval_expr('2/3/4')==F(1,6)\nassert eval_expr('-2*3+1')==-5\nassert eval_expr('7-(2-(3-4))')==4\n"
            "try:\n    eval_expr('1/(2-2)')\nexcept ZeroDivisionError:\n    pass\nelse:\n    raise AssertionError('zero')")),
    ("hc2", "code", "0以上10の16乗未満の整数を漢数字で表す関数 int_to_kanji(n: int) -> str を書いてください。"
     "規則: 0は「零」。万・億・兆の位取りを使う。十・百・千の前の「一」は省略する（10→十、110→百十、1000→千）が、"
     "万・億・兆の前の「一」は省略しない（10000→一万、11000→一万千、100010001→一億一万一）。" + CODE,
     g_code("\n".join(f"assert int_to_kanji({n})=={_kanji(n)!r}, ({n}, int_to_kanji({n}))" for n in KANJI_CASES))),
    ("hc3", "code", "隣接2文字の入れ替え（コスト1）も許す編集距離（Optimal String Alignment 距離。挿入・削除・置換・隣接入れ替えが各コスト1、"
     "同じ部分文字列を2回以上編集しない）を返す関数 osa_distance(a: str, b: str) -> int を書いてください。" + CODE,
     g_code("\n".join(f"assert osa_distance({a!r},{b!r})=={_osa(a, b)}" for a, b in OSA_CASES))),
    ("hc4", "code", "9x9 の数独を解く関数 solve_sudoku(grid: list[list[int]]) -> list[list[int]] を書いてください。"
     "空欄は0です。解は1つだけあると仮定してよいです。難しい問題でも数秒以内に解けるようにしてください。" + CODE,
     g_code("P='''" + SUDOKU + "'''\ng=[[0 if c=='.' else int(c) for c in r] for r in P.split()]\nimport copy,time\nt=time.time()\n"
            "s=solve_sudoku(copy.deepcopy(g))\nassert time.time()-t<15\nR=range(9)\n"
            "assert all(sorted(s[r])==list(range(1,10)) for r in R)\nassert all(sorted(s[r][c] for r in R)==list(range(1,10)) for c in R)\n"
            "assert all(sorted(s[br+i][bc+j] for i in range(3) for j in range(3))==list(range(1,10)) for br in (0,3,6) for bc in (0,3,6))\n"
            "assert all(g[r][c]==0 or g[r][c]==s[r][c] for r in R for c in R)")),
    ("hc5", "code", "簡易正規表現の完全一致判定 match(pattern: str, s: str) -> bool を書いてください（re モジュールは使わない）。"
     "pattern は文字 a〜z、任意の1文字を表す「.」、直前の1文字（または「.」）に付く量指定子「*」（0回以上）「+」（1回以上）"
     "「?」（0回か1回）からなります。s 全体が pattern に一致するとき True です。" + CODE, g_code(REGEX_TEST)),
    ("hc6", "code", "文字列中のひらがなをカタカナに、半角カタカナを全角カタカナに変換する関数 normalize_kana(s: str) -> str を書いてください。"
     "半角の濁点「ﾞ」・半濁点「ﾟ」は直前の文字と合成します（ｶﾞ→ガ、ﾊﾟ→パ、ｳﾞ→ヴ）。半角の長音「ｰ」は「ー」にします。"
     "それ以外の文字（英数字、全角数字、漢字、記号など）は変えません。" + CODE,
     g_code("assert normalize_kana('ﾊﾟｿｺﾝとｶﾞｷﾞ')=='パソコントガギ'\nassert normalize_kana('ゔぁいおりん')=='ヴァイオリン'\n"
            "assert normalize_kana('ｳﾞｪﾈﾁｱ')=='ヴェネチア'\nassert normalize_kana('abc１２３漢字！')=='abc１２３漢字！'\n"
            "assert normalize_kana('ｺｰﾋｰ')=='コーヒー'\nassert normalize_kana('きゃっと')=='キャット'\nassert normalize_kana('ﾎﾟﾝﾌﾟ')=='ポンプ'\n"
            "assert normalize_kana('ｱｲｳｴｵｧｨｩｪｫｯｬｭｮ')=='アイウエオァィゥェォッャュョ'")),
    ("hc7", "code", "ノードのリスト nodes と、(a, b)（a は b より前）の依存のリスト edges を受け取り、依存を満たす並びのうち"
     "辞書順で最小のものを返す関数 topo_sort(nodes: list[str], edges: list[tuple[str, str]]) -> list[str] を書いてください。"
     "循環があれば ValueError を送出してください。" + CODE,
     g_code("assert topo_sort(['c','b','a'],[])==['a','b','c']\nassert topo_sort(['a','b','c','d'],[('d','a'),('c','b')])==['c','b','d','a']\n"
            "assert topo_sort(['x','y','z'],[('z','x'),('y','x')])==['y','z','x']\n"
            "try:\n    topo_sort(['a','b','c'],[('a','b'),('b','c'),('c','a')])\nexcept ValueError:\n    pass\nelse:\n    raise AssertionError('cycle')")),
    ("hc8", "code", "時刻表 trains（(出発駅, 到着駅, 出発時刻, 到着時刻) のリスト。時刻は0時からの分）と、出発駅 src、目的駅 dst、"
     "出発可能時刻 start を受け取り、dst に最も早く着く時刻を返す関数 earliest_arrival(trains, src, dst, start) -> int を書いてください。"
     "乗り換えは到着時刻以降に出る列車ならでき（同じ分も可）、src は start 以降に出る列車に乗れます。着けなければ -1 を返します。"
     "src == dst なら start を返します。" + CODE,
     g_code(f"T={TIMETABLE!r}\n" + "\n".join(f"assert earliest_arrival(T,{s!r},{t!r},{st})=={_earliest(TIMETABLE, s, t, st)}, ({s!r},{t!r},{st})"
                                             for s, t, st in [("A", "E", 460), ("A", "E", 485), ("A", "D", 481), ("B", "E", 500),
                                                              ("C", "A", 0), ("A", "C", 495)])
            + "\nassert earliest_arrival(T,'A','A',123)==123")),
    ("hx1", "extract", f"今日は{BASE.year}年{BASE.month}月{BASE.day}日（{WD[BASE.weekday()]}曜日）です。次のメールに出てくる予定の日付を、"
     "出てくる順に YYYY-MM-DD 形式で並べ、{\"dates\": [...]} というJSONだけを ```json コードブロックで出力してください。"
     "週は月曜始まりとします。\n\n「お疲れさまです。資料の初稿は3日後にお送りします。レビュー会は来週の月曜に設定しました。"
     "最終版の提出は再来週の金曜で、請求書の締めは今月末です。」",
     g_json({"dates": _rel_dates()})),
]


if __name__ == "__main__":
    if "--dry" in sys.argv:
        print("digit30", DIGIT30, "catalan8", _catalan(8), "sigma", _sigma_sq(2026), "knaves", _knaves5(), "days", DAYS_HOL,
              SEIJIN, UMI, "sent", len(SENT), "thu", THU, f"({_NSCHED} schedules)", "dates", _rel_dates())
        print([_kanji(n) for n in KANJI_CASES])
        print(len(TASKS), "tasks")
        sys.exit(0)
    run.TASKS[:] = TASKS
    run.main()
