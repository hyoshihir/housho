# HOUSHO on RTX 4090 — 開発チーム 4 人の同時利用

Muse Glimmer 1.5 30B (Q4_K), `scripts/serve_rtx4090.sh` (`--seqs 5 --snapshots 1`, `HOUSHO_MUSE_TC_BIG=0`), reasoning_effort=low, 公式サンプリング既定値。各 1 回の計測。

## 1. 生成スループット（固定 600 トークン, temperature 0）

| 並列数 | 合計 tok/s | 1 本あたり tok/s | 全体時間 |
|---|---|---|---|
| 1 | 41.4 | 41.4 | 14.5 s |
| 2 | 83.0 | 41.5 | 14.5 s |
| 3 | 120.0 | 40.0 | 15.0 s |
| 4 | 160.8 | 40.2 | 14.9 s |

## 2. ユースケース: 4 人が同時に依頼

| 依頼 | 依頼者 | プロンプト tok | 生成 tok (うち思考) | 単独 | 4 並列時 |
|---|---|---|---|---|---|
| A 議事録→アクション | PM の佐藤さん | 579 | 841 (451) | 16.7 s | 22.1 s |
| B コード生成 | バックエンドの鈴木さん | 226 | 1290 (242) | 31.7 s | 33.4 s |
| C コードレビュー | レビュー担当の田中さん | 301 | 1407 (244) | 31.2 s | 36.3 s |
| D 英文メール | 営業連絡の山本さん | 233 | 263 (134) | 6.2 s | 7.4 s |

- 1 件ずつ順番に処理した場合の合計: **85.9 s**
- 3 件同時 (A,B,C): **35.0 s**（合計 3310 tok, 94.7 tok/s）
- 4 件同時: **36.3 s**（合計 3801 tok, 104.6 tok/s）。全員の回答が揃うまで順番待ちの 42% の時間

## 3. 回答の検証（人手 + 実行）

| 依頼 | 判定 | 確認内容 |
|---|---|---|
| A | ◯ 実用可 | 担当・期限・未決事項を正しく抽出。12/21(月) 起点の「来週水曜」= 12/30 も正しい。「来週の定例 = 12/28」は推測で、議事録には無い |
| B | △ 1 行修正で動作 | `from collections.abc import Callable, TypeVar` が ImportError（TypeVar は typing）。この 1 行を直すと pytest **4 passed**（3 つ依頼して 4 つ書いた） |
| C | ◯ 指摘は妥当、例に誤り | 包含区間で end が縮むバグ・可変デフォルト引数・空リストの 0 除算・引数破壊を正しく指摘。ただし例 `[[1,10],[2,3],[4,5]]` の「実際」を `[[1,5]]` としたのは誤りで、実行すると `[[1,3],[4,5]]` |
| D | ◯ 実用可 | 件名・延期日・理由・お詫びを含む簡潔な英文。署名はプレースホルダ |

## 4. 回答（4 並列時の出力そのまま）

### A 議事録→アクション（PM の佐藤さん）

<details><summary>依頼文</summary>

次の議事録から、担当者・期限・内容を表形式のアクションアイテムに整理し、最後に未決事項を箇条書きにしてください。

# 週次定例 2026-12-21（参加: 佐藤, 鈴木, 田中, 山本）
佐藤: 決済APIのタイムアウトが先週3回発生。原因はリトライ時に接続プールが枯渇していたこと。暫定でプールを20→50に増やした。恒久対応はリトライのバックオフ導入で、来週水曜までに鈴木さんが対応予定。
鈴木: 了解。バックオフは指数バックオフ＋ジッターで実装する。あわせてタイムアウト時のアラートをSlackに飛ばしたい。
田中: 新しい管理画面のデザインレビューが終わった。指摘は12件で、うち3件はリリースブロッカー（権限のない人にも削除ボタンが見える、日付が UTC 表示、CSV 出力が文字化け）。年内リリースは厳しいので 1/9 にずらしたい。
山本: 1/9 で問題ない。ただし営業に共有が必要なので、田中さんから今週中に連絡してほしい。それと CSV の文字化けは BOM 付き UTF-8 にすれば直るはず。
佐藤: インフラ費用が前月比 18% 増。主因はログ保存量の増加。ログの保存期間を 90 日→30 日にする案を来週の定例で決めたい。山本さん、影響範囲を調べてもらえますか。
山本: 調べます。監査ログだけは 1 年保存が必要なので別バケットに分ける方向で。
田中: 年末年始の当番表がまだ埋まっていない。12/30 と 1/2 が空き。
鈴木: 12/30 は自分が入る。1/2 は未定。


</details>

## アクションアイテム

| 担当者 | 期限 | 内容 |
|---|---|---|
| 鈴木 | 来週水曜（2026-12-30）まで | 決済APIのリトライに恒久対応としてバックオフを導入する（指数バックオフ＋ジッター） |
| 鈴木 | 未定 | タイムアウト発生時にSlackへアラートを飛ばす仕組みを追加する |
| 田中 | 今週中（2026-12-27まで） | 管理画面のリリース延期（年内リリース見送り → 1/9リリース）を営業に共有する |
| 山本 | 来週の定例まで（2026-12-28） | インフラ費用削減案（ログ保存期間 90日 → 30日）の影響範囲を調査する。監査ログは1年保存が必要なため別バケットに分ける方向で確認する |
| 鈴木 | 12/30 | 年末年始当番に入る |

## 未決事項

- **インフラ費用削減の決定**：ログ保存期間を90日 → 30日にする案が未決定。来週の定例で決める予定。
- **年末年始当番（1/2）**：担当者が未定。12/30は鈴木が入ることが決まっている。
- **管理画面のデザインレビュー指摘への対応**：指摘12件中、リリースブロッカー3件（権限のない人にも削除ボタンが見える、日付がUTC表示、CSV出力の文字化け）が未対応。CSVの文字化けについてはBOM付きUTF-8への変更で解消する見込み。
- **タイムアウトアラートの期限**：Slackへのアラート通知の実装期限が未定。

---

### B コード生成（バックエンドの鈴木さん）

<details><summary>依頼文</summary>

Python で、指数バックオフ＋フルジッターのリトライデコレータ `retry(max_attempts=5, base=0.5, cap=10.0, exceptions=(Exception,))` を実装してください。型ヒント付き、同期関数のみ対応。pytest のテストも 3 つ書いてください（time.sleep は monkeypatch）。

</details>

## 実装：`retry.py`

```python
from __future__ import annotations

import functools
import random
import time
from collections.abc import Callable, TypeVar
from typing import ParamSpec, TypeVar

P = ParamSpec("P")
R = TypeVar("R")


def retry(
    max_attempts: int = 5,
    base: float = 0.5,
    cap: float = 10.0,
    exceptions: tuple[type[BaseException], ...] = (Exception,),
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """指数バックオフ + フルジッターのリトライデコレータ（同期関数専用）。

    例外発生時、最大 `max_attempts` 回まで再試行する。
    待機時間は `random.uniform(0, min(cap, base * 2 ** attempt))`（フルジッター）。
    """
    if max_attempts < 1:
        raise ValueError("max_attempts must be >= 1")
    if base <= 0:
        raise ValueError("base must be > 0")
    if cap <= 0:
        raise ValueError("cap must be > 0")

    def decorator(func: Callable[P, R]) -> Callable[P, R]:
        @functools.wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            last_exc: BaseException | None = None

            for attempt in range(max_attempts):
                try:
                    return func(*args, **kwargs)
                except exceptions as exc:
                    last_exc = exc
                    if attempt == max_attempts - 1:
                        raise
                    # attempt=0 は1回目の失敗 → 2**0 = 1 倍
                    delay = min(cap, base * (2**attempt))
                    time.sleep(random.uniform(0, delay))

            # 到達しないはずだが型チェッカー用
            assert last_exc is not None
            raise last_exc

        return wrapper

    return decorator
```

## テスト：`test_retry.py`

```python
import time

import pytest

from retry import retry


def test_succeeds_on_first_attempt_without_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(time, "sleep", sleeps.append)

    calls = 0

    @retry(max_attempts=3, base=0.5, cap=10.0)
    def func() -> str:
        nonlocal calls
        calls += 1
        return "ok"

    assert func() == "ok"
    assert calls == 1
    assert sleeps == []


def test_retries_with_full_jitter_then_succeeds(monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(time, "sleep", sleeps.append)
    # フルジッターの上限をそのまま返すようにして検証を決定的にする
    monkeypatch.setattr("random.uniform", lambda low, high: high)

    calls = 0

    @retry(max_attempts=4, base=0.5, cap=10.0)
    def flaky() -> int:
        nonlocal calls
        calls += 1
        if calls < 3:
            raise ValueError("temporary")
        return 42

    assert flaky() == 42
    assert calls == 3
    # 1回目: min(10, 0.5 * 2**0)=0.5, 2回目: min(10, 0.5 * 2**1)=1.0
    assert sleeps == [0.5, 1.0]


def test_exhausts_attempts_and_reraises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(time, "sleep", lambda _: None)
    monkeypatch.setattr("random.uniform", lambda low, high: 0.0)

    calls = 0

    @retry(max_attempts=3, base=0.5, cap=10.0, exceptions=(RuntimeError,))
    def always_fails() -> None:
        nonlocal calls
        calls += 1
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        always_fails()
    assert calls == 3


def test_does_not_retry_unlisted_exception(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(time, "sleep", lambda _: pytest.fail("sleep must not be called"))

    @retry(max_attempts=3, exceptions=(RuntimeError,))
    def raises_value_error() -> None:
        raise ValueError("not retryable")

    with pytest.raises(ValueError, match="not retryable"):
        raises_value_error()
```

実行：

```bash
pytest test_retry.py -v
```

---

### C コードレビュー（レビュー担当の田中さん）

<details><summary>依頼文</summary>

次の Python コードのバグと問題点を、重要度順に指摘し、それぞれ修正版のコードを示してください。

```python
def merge_intervals(intervals):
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
```

</details>

このコードには、**計算結果が間違ってしまう致命的なバグ**から、**空の入力で落ちる問題**、**呼び出し側に影響を与える副作用**まで、いくつかの問題があります。重要度順に解説します。

---

### 1. 【最重要・計算結果が壊れる】 `merge_intervals`: 包含される区間で `end` が縮む

```python
if merged and start < merged[-1][1]:
    merged[-1][1] = end
```

マージする時に `end` をそのまま代入しているため、既存の区間の中に完全に含まれている区間が来ると、区間が**縮んでしまいます**。

```python
merge_intervals([[1, 10], [2, 3], [4, 5]])
# 期待値: [[1, 10]]
# 実際:   [[1, 5]]  # バグ発生
```

**修正:** `max()` で一番大きい `end` を残す必要があります。

```python
def merge_intervals(intervals):
    intervals = sorted(intervals)  # 2.の修正も含む
    merged = []
    for start, end in intervals:
        if merged and start <= merged[-1][1]:  # ※注1
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged
```

> ※注1: 仕様によりますが、`[1,3]` と `[3,5]` のように端点が接している区間もマージしたい場合は `<` ではなく `<=` にする必要があります。接していても別々に扱いたい場合は `<` のままで構いません。

---

### 2. 【高】 `fetch_user`: 可変デフォルト引数 `db=[]`

Pythonのデフォルト引数は関数定義時に**1回だけ**作られます。呼び出しごとに新しいリストを作るのではなく、**すべての呼び出しで同じリストを共有**してしまいます。

```python
fetch_user(1)  # db = []
fetch_user(2)  # db は前の呼び出しで db.append(uid) された状態で共有されている
```

意図しない副作用が起きます。また、`db.append(uid)` と `db.query(uid)` を同時にしていることから、`db` がリストなのかDB接続オブジェクトなのか不明確で、型が破綻しています。

**修正:** デフォルト引数を `None` にし、関数内で生成します。DB接続は呼び出し側から渡すのが原則です。

```python
cache = {}

def fetch_user(uid, db=None):
    if db is None:
        raise ValueError("db is required")  # あるいは、デフォルトのDB接続をここで取得
    if uid in cache:
        return cache[uid]
    user = db.query(uid)
    cache[uid] = user
    return user
```

---

### 3. 【中】 `average`: 空のリストで `ZeroDivisionError`

```python
def average(xs):
    return sum(xs) / len(xs)

average([])  # ZeroDivisionError: division by zero
```

空の入力は現実に起こり得ます。仕様として「空はエラーにする」のであれば分かりやすい例外を投げ、「0を返す」のであれば分岐が必要です。

**修正:** 空チェックを追加します。

```python
def average(xs):
    if not xs:
        raise ValueError("average() requires at least one value")
    return sum(xs) / len(xs)
```

---

### 4. 【低】 `merge_intervals`: 呼び出し側のリストを破壊する

```python
intervals.sort()  # 元のリストをソートしてしまう
```

関数は通常、引数を変更しないことを期待されます。このままでは、呼び出し側が元の順序を失います。

**修正:** 元のリストをコピーしてソートします（上記1.の修正版で `sorted(intervals)` を使用済み）。

```python
def merge_intervals(intervals):
    intervals = sorted(intervals)  # 元のリストは変更しない
    # ...
```

---

### 5. 【参考】 `fetch_user`: グローバル `cache` の無制限な成長

現在は `cache` が際限なく増え続け、**メモリリーク**になります。ユーザー情報が更新されても古いキャッシュが返り続ける問題もあります。実務では `functools.lru_cache` や TTL付きキャッシュを使うべきです。

```python
from functools import lru_cache

@lru_cache(maxsize=128)
def fetch_user(uid, db):  # dbはハッシュ可能なオブジェクトであること
    return db.query(uid)
```

### 修正版まとめ

```python
from functools import lru_cache

def merge_intervals(intervals):
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged

def average(xs):
    if not xs:
        raise ValueError("average() requires at least one value")
    return sum(xs) / len(xs)

def fetch_user(uid, db):
    # db は呼び出し側から渡す
    return db.query(uid)
```

---

### D 英文メール（営業連絡の山本さん）

<details><summary>依頼文</summary>

海外の取引先（Acme Corp の Ms. Johnson）宛てに、管理画面の新バージョンのリリースを 12 月末から 1 月 9 日に延期するお詫びと理由（品質上の重大な指摘 3 件の修正のため）を伝える、丁寧で簡潔な英文ビジネスメールを書いてください。件名も付けてください。

</details>

**Subject:** Delay of New Version Release to January 9

Dear Ms. Johnson,

I am writing to inform you that the release of the new version of the admin console, originally scheduled for the end of December, will be delayed until January 9.

We have identified three critical quality issues during our final testing, and we need additional time to ensure a stable and reliable release for your team. We sincerely apologize for any inconvenience this delay may cause.

We will provide you with a progress update before the end of the year, and we appreciate your understanding and patience.

Best regards,  
[Your Name]

---
