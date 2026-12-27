# HOUSHO on RTX 4090 — 開発チーム 4 人の同時利用

Muse Glimmer 1.5 30B (Q4_K), `scripts/serve_rtx4090.sh` (`--seqs 5 --snapshots 1`, `HOUSHO_MUSE_TC_BIG=0`), reasoning_effort=low, 公式サンプリング既定値。各 1 回の計測。

## 1. 生成スループット（固定 600 トークン, temperature 0）

| 並列数 | 合計 tok/s | 1 本あたり tok/s | 全体時間 |
|---|---|---|---|
| 1 | 50.3 | 50.3 | 11.9 s |
| 2 | 104.2 | 52.1 | 11.5 s |
| 3 | 146.5 | 48.8 | 12.3 s |
| 4 | 173.1 | 43.3 | 13.9 s |

## 2. ユースケース: 4 人が同時に依頼

| 依頼 | 依頼者 | プロンプト tok | 生成 tok (うち思考) | 単独 | 4 並列時 |
|---|---|---|---|---|---|
| A 議事録→アクション | PM の佐藤さん | 579 | 786 (0) | 13.3 s | 17.4 s |
| B コード生成 | バックエンドの鈴木さん | 226 | 1192 (0) | 22.6 s | 34.0 s |
| C コードレビュー | レビュー担当の田中さん | 301 | 1236 (0) | 18.2 s | 34.8 s |
| D 英文メール | 営業連絡の山本さん | 233 | 231 (0) | 5.5 s | 5.0 s |

- 1 件ずつ順番に処理した場合の合計: **59.5 s**
- 3 件同時 (A,B,C): **46.8 s**（合計 3488 tok, 74.5 tok/s）
- 4 件同時: **34.8 s**（合計 3445 tok, 98.9 tok/s）。全員の回答が揃うまで順番待ちの 59% の時間

## 3. 回答（4 並列時の出力そのまま）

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

| 担当者 | 内容 | 期限 |
| :--- | :--- | :--- |
| 鈴木 | 決済APIのリトライにバックオフを導入する（指数バックオフ＋ジッター） | 来週水曜まで（12/30） |
| 鈴木 | 決済APIのタイムアウト時にアラートをSlackへ通知する機能を実装する | 未定 |
| 田中 | 新管理画面のデザインレビュー指摘12件（うちリリースブロッカー3件：権限のないユーザーにも削除ボタンが表示される、日付がUTC表示、CSV出力が文字化け）への対応 | 1/9リリース前 |
| 田中 | リリースを1/9に延期する旨を営業へ共有する | 今週中 |
| 山本 | インフラ費用増加の主因であるログ保存量の削減案（保存期間 90日→30日）の影響範囲を調査する。監査ログは1年保存が必要なため別バケットへの分離も含める | 来週の定例まで |
| 鈴木 | 年末年始当番（12/30）を担当する | 12/30 |

## 未決事項

- 1/2の年末年始当番担当者が未定
- ログ保存期間を90日→30日に変更するか、来週の定例で決定する
- CSV出力の文字化け修正方法（BOM付きUTF-8への変更）の担当者と実施時期が未定
- タイムアウト時Slackアラートの実装期限が未定

---

### B コード生成（バックエンドの鈴木さん）

<details><summary>依頼文</summary>

Python で、指数バックオフ＋フルジッターのリトライデコレータ `retry(max_attempts=5, base=0.5, cap=10.0, exceptions=(Exception,))` を実装してください。型ヒント付き、同期関数のみ対応。pytest のテストも 3 つ書いてください（time.sleep は monkeypatch）。

</details>

## 実装

```python
import functools
import random
import time
from collections.abc import Callable
from typing import ParamSpec, TypeVar

P = ParamSpec("P")
R = TypeVar("R")


def retry(
    max_attempts: int = 5,
    base: float = 0.5,
    cap: float = 10.0,
    exceptions: tuple[type[BaseException], ...] = (Exception,),
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """指数バックオフ＋フルジッターのリトライデコレータ（同期関数専用）。

    Args:
        max_attempts: 最大試行回数（1以上）。最終試行でも失敗した場合は
            最後の例外を再送出する。
        base: 初回バックオフの基準秒数。試行 `i`（0始まり）の上限は
            `min(cap, base * 2**i)`。
        cap: バックオフ上限秒数。
        exceptions: リトライ対象の例外。対象外の例外は即座に送出する。

    Note:
        フルジッター: 実際のスリープ時間は `random.uniform(0, 上限)` で決定する。
    """
    if max_attempts < 1:
        raise ValueError("max_attempts must be >= 1")
    if base < 0 or cap < 0:
        raise ValueError("base and cap must be >= 0")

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
                        break  # 最終試行: スリープせずに再送出
                    upper = min(cap, base * (2**attempt))
                    time.sleep(random.uniform(0, upper))
            # ループを抜けた時点で last_exc は必ず設定されている
            assert last_exc is not None
            raise last_exc

        return wrapper

    return decorator
```

## テスト

`time.sleep` を `monkeypatch` で差し替え、実際に待たずに検証します。

```python
import random

import pytest

from retry_decorator import retry  # 実装ファイル名に合わせて調整


@pytest.fixture
def sleeps(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """time.sleep の呼び出し引数を記録するリストを返す。"""
    recorded: list[float] = []
    monkeypatch.setattr("time.sleep", recorded.append)
    # random.uniform を上限まで固定して、ジッターの上限を決定論的に検証できるようにする
    monkeypatch.setattr(random, "uniform", lambda lo, hi: hi)
    return recorded


def test_succeeds_after_retries(sleeps: list[float]) -> None:
    calls = 0

    @retry(max_attempts=3, base=0.5, cap=10.0)
    def flaky() -> str:
        nonlocal calls
        calls += 1
        if calls < 3:
            raise ValueError("transient")
        return "ok"

    assert flaky() == "ok"
    assert calls == 3
    # 1回目: min(10, 0.5 * 2**0)=0.5, 2回目: min(10, 0.5 * 2**1)=1.0
    assert sleeps == [0.5, 1.0]


def test_raises_last_exception_after_max_attempts(sleeps: list[float]) -> None:
    @retry(max_attempts=3, base=1.0, cap=1.5)
    def always_fail() -> None:
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        always_fail()

    # cap が効く: 2回目以降は 1.5 にクランプされる
    assert sleeps == [1.0, 1.5]


def test_non_matching_exception_is_not_retried(sleeps: list[float]) -> None:
    calls = 0

    @retry(max_attempts=5, exceptions=(ValueError,))
    def raises_type_error() -> None:
        nonlocal calls
        calls += 1
        raise TypeError("not retryable")

    with pytest.raises(TypeError):
        raises_type_error()

    assert calls == 1
    assert sleeps == []
```

## 補足

- **フルジッター**: `random.uniform(0, min(cap, base * 2**attempt))` で、スリープ時間は上限以下の一様分布から選ばれます。サンダリング・ハードを避けつつ、平均的な待機時間も半分に抑えられます。
- **最終試行後**はスリープせずに、最後に発生した例外をそのまま再送出します。
- `functools.wraps` により元の関数の `__name__` / ドキュメント等が保持されます。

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

重要度順に、致命的な正しさの問題から副作用・設計の問題まで指摘します。

## 1. 【最重要】`merge_intervals` が区間を縮小してしまう

```python
merged[-1][1] = end
```

既にマージ済みの区間が、次に来る区間より大きい場合に誤動作します。

```python
merge_intervals([[1, 10], [2, 3]])
# 期待: [[1, 10]]
# 実際: [[1, 3]]  ← 10 が 3 に潰れる
```

修正：`max` で大きい方を保持します。

```python
def merge_intervals(intervals):
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged
```

## 2. 【最重要】`average` のゼロ除算

空リストを渡すと `ZeroDivisionError` になります。

```python
average([])  # ZeroDivisionError
```

修正：空の場合の挙動を明示的に決めます。ここでは `ValueError` を投げます（`None` を返す案もありますが、呼び出し側が数値として扱う前提なら例外の方が安全です）。

```python
def average(xs):
    if not xs:
        raise ValueError("average of empty sequence")
    return sum(xs) / len(xs)
```

## 3. 【高】可変デフォルト引数 `db=[]` の共有バグ

デフォルト引数は関数定義時に1回だけ作られます。呼び出しごとに新しいリストにはなりません。

```python
fetch_user(1)  # db はこの時点の [] 
fetch_user(2)  # db は前回と同じオブジェクト
```

`db.append(uid)` によって、意図しない状態が呼び出し間で漏れ続けます。また `db.query(uid)` と `db.append(uid)` が混在しており、`db` がリストなのかDBオブジェクトなのか型として矛盾しています。

修正：`None` センチネルを使い、DBの生成は呼び出し側に任せるか、引数必須にします。

```python
def fetch_user(uid, db=None):
    if db is None:
        raise ValueError("db is required")
    if uid in cache:
        return cache[uid]
    user = db.query(uid)   # db.append(uid) は削除
    cache[uid] = user
    return user
```

## 4. 【中】`merge_intervals` の入力破壊と境界条件

```python
intervals.sort()
```

元のリストをソートしてしまう副作用があります。呼び出し側のリスト順序が変わってしまいます。`sorted()` を使うと元のリストは保持されます（上記の修正版で対応済み）。

また条件 `start < merged[-1][1]` だと、端点が接する区間はマージされません。

```python
merge_intervals([[1, 3], [3, 5]])
# 実際: [[1, 3], [3, 5]]
# 通常の期待: [[1, 5]]
```

修正版では `start <= merged[-1][1]` にしています。

## 5. 【中】グローバル `cache` の無制限肥大化

```python
cache = {}
```

エントリが削除されず、メモリが際限なく増えます。ユーザー数が多い環境ではメモリリークになります。TTL付きキャッシュや `functools.lru_cache` の検討が必要です。

```python
from functools import lru_cache

@lru_cache(maxsize=1024)
def fetch_user(uid, db):
    return db.query(uid)
```

これでキャッシュサイズが上限を超えたら古いエントリから自動的に破棄されます（ただし `db` がハッシュ可能である必要があります）。

## 修正版まとめ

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
        raise ValueError("average of empty sequence")
    return sum(xs) / len(xs)


@lru_cache(maxsize=1024)
def fetch_user(uid, db):
    return db.query(uid)
```



---

### D 英文メール（営業連絡の山本さん）

<details><summary>依頼文</summary>

海外の取引先（Acme Corp の Ms. Johnson）宛てに、管理画面の新バージョンのリリースを 12 月末から 1 月 9 日に延期するお詫びと理由（品質上の重大な指摘 3 件の修正のため）を伝える、丁寧で簡潔な英文ビジネスメールを書いてください。件名も付けてください。

</details>

Subject: Delay of New Admin Dashboard Release to January 9

Dear Ms. Johnson,

I am writing to inform you of a change to the release schedule for the new version of the admin dashboard.

The release, originally planned for the end of December, will be postponed to **January 9**.

We sincerely apologize for this delay and for any inconvenience it may cause.

During our final quality checks, we identified three critical issues that require correction before release. To ensure we deliver a stable and reliable product, we have decided to prioritize these fixes over meeting the original deadline.

We will provide an updated progress report by December 20.

Thank you very much for your understanding and patience.

Best regards,

[Your Name]
[Your Position]
[Your Company]

---
