# HOUSHO on RTX 4090 — 開発チーム 4 人の同時利用

Muse Glimmer 1.5 30B (Q4_K), `scripts/serve_rtx4090.sh` (`--seqs 5 --snapshots 1`, `HOUSHO_MUSE_TC_BIG=0`), reasoning_effort=low, 公式サンプリング既定値。各 1 回の計測。

## 1. 生成スループット（固定 600 トークン, temperature 0）

| 並列数 | 合計 tok/s | 1 本あたり tok/s | 全体時間 |
|---|---|---|---|
| 1 | 82.9 | 82.9 | 7.2 s |
| 2 | 130.5 | 65.3 | 9.2 s |
| 3 | 140.2 | 46.7 | 12.8 s |
| 4 | 184.0 | 46.0 | 13.0 s |

## 2. ユースケース: 4 人が同時に依頼

| 依頼 | 依頼者 | プロンプト tok | 生成 tok (うち思考) | 単独 | 4 並列時 |
|---|---|---|---|---|---|
| A 議事録→アクション | PM の佐藤さん | 579 | 567 (0) | 7.8 s | 9.2 s |
| B コード生成 | バックエンドの鈴木さん | 226 | 1314 (0) | 13.0 s | 16.1 s |
| C コードレビュー | レビュー担当の田中さん | 301 | 1114 (0) | 13.5 s | 17.5 s |
| D 英文メール | 営業連絡の山本さん | 233 | 224 (0) | 2.0 s | 3.8 s |

- 1 件ずつ順番に処理した場合の合計: **36.3 s**
- 3 件同時 (A,B,C): **19.1 s**（合計 3001 tok, 157.4 tok/s）
- 4 件同時: **17.5 s**（合計 3219 tok, 183.9 tok/s）。全員の回答が揃うまで順番待ちの 48% の時間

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

| 担当者 | 期限 | 内容 |
| :--- | :--- | :--- |
| 鈴木 | 来週水曜まで | 決済APIのリトライに指数バックオフ＋ジッターを導入する（接続プール枯渇の恒久対応） |
| 鈴木 | 未定 | タイムアウト発生時にアラートをSlackへ送信するよう実装する |
| 田中 | 今週中 | 管理画面のリリースを1/9に延期することを営業へ共有する |
| 山本 | 来週の定例まで | ログ保存期間を90日→30日に変更した場合の影響範囲を調査する（監査ログは1年保存のため別バケットに分ける方向で検討） |
| 鈴木 | 12/30 | 年末年始当番（12/30）に入る |

## 未決事項

* 管理画面のデザインレビュー指摘12件（うちリリースブロッカー3件：権限のない人にも削除ボタンが見える、日付がUTC表示、CSV出力が文字化け）の修正完了時期
* CSV出力の文字化け対策としてBOM付きUTF-8への変更を行うか
* ログ保存期間を90日→30日に変更するか（来週の定例で決定予定）
* 監査ログを別バケットに分離する方針の決定
* 年末年始当番の1/2の担当者

---

### B コード生成（バックエンドの鈴木さん）

<details><summary>依頼文</summary>

Python で、指数バックオフ＋フルジッターのリトライデコレータ `retry(max_attempts=5, base=0.5, cap=10.0, exceptions=(Exception,))` を実装してください。型ヒント付き、同期関数のみ対応。pytest のテストも 3 つ書いてください（time.sleep は monkeypatch）。

</details>

## 実装: `retry.py`

指数バックオフ（指数上限を `cap` で制限）＋フルジッター（`[0, 上限]` の一様乱数）を使用します。

```python
import functools
import random
import time
from typing import Callable, ParamSpec, TypeVar

P = ParamSpec("P")
R = TypeVar("R")


def retry(
    max_attempts: int = 5,
    base: float = 0.5,
    cap: float = 10.0,
    exceptions: tuple[type[BaseException], ...] = (Exception,),
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """同期関数のためのリトライデコレータ。

    Args:
        max_attempts: 最大試行回数（1 回目を含む）
        base: 初回バックオフの基準秒数
        cap: バックオフ上限秒数
        exceptions: リトライ対象の例外クラス

    Raises:
        ValueError: 引数が不正な場合
    """
    if max_attempts < 1:
        raise ValueError("max_attempts must be >= 1")
    if base <= 0:
        raise ValueError("base must be > 0")
    if cap <= 0:
        raise ValueError("cap must be > 0")
    if not exceptions:
        raise ValueError("exceptions must not be empty")

    def decorator(func: Callable[P, R]) -> Callable[P, R]:
        @functools.wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            for attempt in range(max_attempts):
                try:
                    return func(*args, **kwargs)
                except exceptions:
                    if attempt == max_attempts - 1:
                        raise
                    # attempt=0 -> base, attempt=1 -> 2*base, ...
                    upper = min(cap, base * (2**attempt))
                    time.sleep(random.uniform(0, upper))  # フルジッター
            # 到達しないが型チェッカー用
            raise AssertionError("unreachable")

        return wrapper

    return decorator
```

使用例：

```python
@retry(max_attempts=5, base=0.5, cap=10.0, exceptions=(ConnectionError,))
def fetch_data() -> str:
    ...
```

## テスト: `test_retry.py`

`time.sleep` を `monkeypatch` で差し替え、実際の待機なしに検証します。

```python
import time
from typing import Any

import pytest

from retry import retry


def test_succeeds_after_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(time, "sleep", lambda seconds: sleeps.append(seconds))

    calls = 0

    @retry(max_attempts=3, base=0.5, cap=10.0, exceptions=(ValueError,))
    def flaky() -> str:
        nonlocal calls
        calls += 1
        if calls < 3:
            raise ValueError("temporary")
        return "ok"

    assert flaky() == "ok"
    assert calls == 3
    assert len(sleeps) == 2
    # フルジッター: 0 <= sleep <= 上限
    assert 0 <= sleeps[0] <= 0.5  # min(cap, 0.5 * 2**0)
    assert 0 <= sleeps[1] <= 1.0  # min(cap, 0.5 * 2**1)


def test_exhausts_attempts_and_reraises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(time, "sleep", lambda seconds: sleeps.append(seconds))

    calls = 0

    @retry(max_attempts=3, base=0.5, cap=10.0, exceptions=(RuntimeError,))
    def always_fails() -> Any:
        nonlocal calls
        calls += 1
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        always_fails()

    assert calls == 3
    assert len(sleeps) == 2  # 最後の失敗後は sleep しない


def test_non_matching_exception_is_not_retried(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(time, "sleep", lambda seconds: sleeps.append(seconds))

    calls = 0

    @retry(max_attempts=5, base=0.5, cap=10.0, exceptions=(ValueError,))
    def raises_type_error() -> Any:
        nonlocal calls
        calls += 1
        raise TypeError("not retryable")

    with pytest.raises(TypeError, match="not retryable"):
        raises_type_error()

    assert calls == 1
    assert sleeps == []
```

実行：

```bash
pytest -v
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

以下、致命的なロジックバグから、副作用・堅牢性の問題まで、重要度順に指摘します。

### 1. 【最重要・正しさ】`merge_intervals`：内包された区間で区間が縮む

```python
if merged and start < merged[-1][1]:
    merged[-1][1] = end
```

`end` が現在のマージ区間より小さい場合、区間が短くなってしまいます。

```python
>>> merge_intervals([[1, 10], [2, 3]])
[[1, 3]]  # 期待値: [[1, 10]]
```

**修正版：**

```python
def merge_intervals(intervals):
    merged = []
    for start, end in sorted(intervals):  # 後述の副作用対策も含む
        if merged and start <= merged[-1][1]:
            # max() で縮まないようにする
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged
```

※ `start <` を `start <=` にしたのは、隣接区間 `[1, 2]` と `[2, 3]` をマージするのが一般的な仕様だからです。隣接をマージしたくない場合は `<` のままにしてください。

---

### 2. 【重要・正しさ/設計】`fetch_user`：可変デフォルト引数と型の混乱

```python
def fetch_user(uid, db=[]):
```

*   **可変デフォルト引数は関数定義時に1回だけ作られる**ため、呼び出し間で共有されます。`db.append(uid)` により、意図せず状態が蓄積・汚染されます。
*   `db=[]` はリストなのに `db.query(uid)` を呼んでいるため、デフォルトで呼ばれた時点で `AttributeError` になります。DBオブジェクトとリストが混同されています。

**修正版（DBを必須引数にし、副作用を削除）：**

```python
def fetch_user(uid, db):
    """db は query(uid) メソッドを持つオブジェクトを想定"""
    if uid in cache:
        return cache[uid]
    user = db.query(uid)
    cache[uid] = user
    return user
```

呼び出し側で毎回渡す必要があります：

```python
fetch_user(123, my_db)
```

---

### 3. 【副作用】`merge_intervals`：引数のインプレースソート

```python
intervals.sort()
```

呼び出し元のリストまで並べ替えられてしまいます。呼び出し側が元の順序に依存していると壊れます。

**修正版：** 上記修正版では `sorted(intervals)` を使うことで、元のリストを変更しません。

---

### 4. 【堅牢性】`average`：空リストで `ZeroDivisionError`

```python
def average(xs):
    return sum(xs) / len(xs)
```

`average([])` で例外が発生します。仕様として「空の場合は何を返すか」を決める必要があります。

**修正版（空の場合は `None` を返す例）：**

```python
def average(xs):
    if not xs:
        return None
    return sum(xs) / len(xs)
```

例外を投げたい場合は `raise ValueError("xs must not be empty")` にしてください。

---

### 5. 【運用上の問題】`fetch_user`：グローバルキャッシュの無制限肥大化

```python
cache = {}
```

*   キャッシュが永久に残り、メモリリーク・古いデータの返却（キャッシュ無効化なし）の原因になります。
*   スレッドセーフではありません。

本番利用する場合は `functools.lru_cache` や、TTL付きキャッシュ、ロックの検討が必要です。簡易的な修正例：

```python
from functools import lru_cache

@lru_cache(maxsize=128)
def fetch_user(uid, db):
    return db.query(uid)
```

ただし `db` がハッシュ可能なオブジェクトである必要があります。

---

### D 英文メール（営業連絡の山本さん）

<details><summary>依頼文</summary>

海外の取引先（Acme Corp の Ms. Johnson）宛てに、管理画面の新バージョンのリリースを 12 月末から 1 月 9 日に延期するお詫びと理由（品質上の重大な指摘 3 件の修正のため）を伝える、丁寧で簡潔な英文ビジネスメールを書いてください。件名も付けてください。

</details>

Subject: Delay of New Admin Dashboard Release to January 9

Dear Ms. Johnson,

I hope you are well.

I am writing to inform you that the release of the new version of the admin dashboard, originally scheduled for the end of December, will be delayed until January 9.

We have identified three significant quality issues during our final testing phase, and we need additional time to fix them thoroughly before launch. We believe this delay is necessary to ensure a stable and reliable product for your team.

We sincerely apologize for any inconvenience this may cause. We will keep you updated on our progress and will confirm the release once all fixes are complete.

Thank you for your understanding.

Best regards,

---
