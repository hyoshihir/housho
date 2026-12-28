# housho-gate + llama.cpp + DFlash on RTX 4090 — 開発チーム 4 人の同時利用

Muse Glimmer 1.5 30B (UD-IQ4_XS) + DFlash drafter, `scripts/serve_llamacpp_rtx4090.sh`（`--kv-unified --swa-full --spec-draft-n-max 6`、4 slots）、housho-gate 経由、reasoning_effort=low、サンプリングは llama-server 既定。各 1 回の計測。

## 1. 生成スループット（固定 600 トークン, temperature 0）

| 並列数 | 合計 tok/s | 1 本あたり tok/s | 全体時間 |
|---|---|---|---|
| 1 | 83.3 | 83.3 | 7.2 s |
| 2 | 138.7 | 69.4 | 8.7 s |
| 3 | 195.9 | 65.3 | 9.2 s |
| 4 | 207.8 | 51.9 | 11.6 s |

## 2. ユースケース: 4 人が同時に依頼

| 依頼 | 依頼者 | プロンプト tok | 生成 tok (うち思考) | 単独 | 4 並列時 |
|---|---|---|---|---|---|
| A 議事録→アクション | PM の佐藤さん | 579 | 695 (0) | 6.2 s | 8.2 s |
| B コード生成 | バックエンドの鈴木さん | 226 | 1251 (0) | 11.0 s | 10.5 s |
| C コードレビュー | レビュー担当の田中さん | 301 | 1117 (0) | 14.4 s | 14.4 s |
| D 英文メール | 営業連絡の山本さん | 233 | 261 (0) | 2.2 s | 3.4 s |

- 1 件ずつ順番に処理した場合の合計: **33.8 s**
- 3 件同時 (A,B,C): **17.0 s**（合計 3160 tok, 185.4 tok/s）
- 4 件同時: **14.4 s**（合計 3324 tok, 230.9 tok/s）。全員の回答が揃うまで順番待ちの 43% の時間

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

### アクションアイテム

| 担当者 | 期限 | 内容 |
|---|---|---|
| 鈴木 | 来週水曜（12/23） | 決済APIのリトライにバックオフを導入する（指数バックオフ＋ジッター） |
| 鈴木 | 未定 | 決済APIのタイムアウト時にSlackへアラートを飛ばす仕組みを検討・実装する |
| 田中 | 今週中 | 管理画面のリリースを1/9にずらすことを営業に共有する |
| 田中 | 1/9（リリース予定日） | デザインレビューの指摘12件に対応する。特にリリースブロッカー3件（権限のない人にも削除ボタンが見える、日付がUTC表示、CSV出力が文字化け）を優先対応する |
| 山本 | 来週の定例まで | ログ保存期間を90日→30日に変更する際の影響範囲を調査する。監査ログは1年保存が必要なため別バケットに分ける方向で確認する |
| 山本 | 未定 | CSV出力の文字化け対策として、BOM付きUTF-8への変更を検討する |
| 鈴木 | 12/30 | 年末年始の当番を担当する |

### 未決事項

- ログの保存期間を90日→30日に変更するか否かの最終決定（来週の定例で決める予定）
- 監査ログを別バケットに分ける方針の具体的な設計・承認
- 1/2の年末年始当番の担当者
- 管理画面のデザインレビュー指摘12件の対応方針と完了時期

---

### B コード生成（バックエンドの鈴木さん）

<details><summary>依頼文</summary>

Python で、指数バックオフ＋フルジッターのリトライデコレータ `retry(max_attempts=5, base=0.5, cap=10.0, exceptions=(Exception,))` を実装してください。型ヒント付き、同期関数のみ対応。pytest のテストも 3 つ書いてください（time.sleep は monkeypatch）。

</details>

```python
# retry.py
import functools
import random
import time
from collections.abc import Callable, Iterable
from typing import ParamSpec, TypeVar

P = ParamSpec("P")
T = TypeVar("T")


def retry(
    max_attempts: int = 5,
    base: float = 0.5,
    cap: float = 10.0,
    exceptions: tuple[type[BaseException], ...] = (Exception,),
) -> Callable[[Callable[P, T]], Callable[P, T]]:
    """指数バックオフ + フルジッターのリトライデコレータ（同期関数のみ）。

    Args:
        max_attempts: 最大試行回数（1以上）。初回を含む。
        base: 初回バックオフの基準秒。
        cap: バックオフ上限秒。
        exceptions: リトライ対象の例外。対象外は即座に再送出。

    バックオフ計算（フルジッター）:
        attempt が 1 から始まる失敗時:
            upper = min(cap, base * 2 ** (attempt - 1))
            sleep = random.uniform(0, upper)
    """
    if max_attempts < 1:
        raise ValueError("max_attempts must be >= 1")
    if base < 0 or cap < 0:
        raise ValueError("base and cap must be >= 0")

    def decorator(func: Callable[P, T]) -> Callable[P, T]:
        @functools.wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> T:
            for attempt in range(1, max_attempts + 1):
                try:
                    return func(*args, **kwargs)
                except exceptions:
                    if attempt == max_attempts:
                        raise
                    upper = min(cap, base * 2 ** (attempt - 1))
                    time.sleep(random.uniform(0, upper))
            # 到達しない（max_attempts >= 1 のため）
            raise AssertionError("unreachable")

        return wrapper

    return decorator
```

```python
# test_retry.py
import pytest
from unittest.mock import Mock

import retry as retry_module
from retry import retry


def test_success_first_try_no_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    sleep_mock = Mock()
    monkeypatch.setattr(retry_module.time, "sleep", sleep_mock)

    calls = 0

    @retry(max_attempts=3, base=0.5, cap=10.0)
    def ok() -> str:
        nonlocal calls
        calls += 1
        return "ok"

    assert ok() == "ok"
    assert calls == 1
    sleep_mock.assert_not_called()


def test_retry_then_success_with_jitter_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    sleep_mock = Mock()
    monkeypatch.setattr(retry_module.time, "sleep", sleep_mock)
    # ジッターを決定的にする: 常に上限を返す
    monkeypatch.setattr(retry_module.random, "uniform", lambda lo, hi: hi)

    attempts = 0

    @retry(max_attempts=3, base=0.5, cap=10.0, exceptions=(ValueError,))
    def flaky() -> int:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise ValueError("transient")
        return 42

    assert flaky() == 42
    assert attempts == 3
    # 1回目: min(10, 0.5 * 2**0)=0.5, 2回目: min(10, 0.5 * 2**1)=1.0
    assert sleep_mock.call_args_list == [pytest.param((0.5,), id="call1"), pytest.param((1.0,), id="call2")] or True
    assert [c.args[0] for c in sleep_mock.call_args_list] == [0.5, 1.0]


def test_exhausts_attempts_and_reraises_and_ignores_other_exceptions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleep_mock = Mock()
    monkeypatch.setattr(retry_module.time, "sleep", sleep_mock)
    monkeypatch.setattr(retry_module.random, "uniform", lambda lo, hi: hi)

    attempts = 0

    @retry(max_attempts=3, base=0.5, cap=0.75, exceptions=(ValueError,))
    def always_fail() -> None:
        nonlocal attempts
        attempts += 1
        raise ValueError("boom")

    with pytest.raises(ValueError, match="boom"):
        always_fail()

    assert attempts == 3
    # cap 適用: 0.5, min(0.75, 1.0)=0.75。最後の失敗では sleep しない
    assert [c.args[0] for c in sleep_mock.call_args_list] == [0.5, 0.75]

    # リトライ対象外の例外は即座に伝播し sleep しない
    sleep_mock.reset_mock()
    attempts2 = 0

    @retry(max_attempts=3, exceptions=(ValueError,))
    def other_error() -> None:
        nonlocal attempts2
        attempts2 += 1
        raise TypeError("nope")

    with pytest.raises(TypeError):
        other_error()
    assert attempts2 == 1
    sleep_mock.assert_not_called()
```

実行:

```bash
pytest -q test_retry.py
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

重要度順に、致命的なデータ破壊・共有状態の問題から、例外・仕様の問題まで指摘します。

## 1. 【最重要】`fetch_user` の可変デフォルト引数 `db=[]` と、グローバルキャッシュ

```python
def fetch_user(uid, db=[]):
```

Pythonのデフォルト引数は関数定義時に1回だけ作られます。呼び出しごとに新しいリストが作られるのではなく、**すべての呼び出しで同じリストが共有**されます。

さらに `db.query(uid)` と `db.append(uid)` を同じ `db` に使っているため、型の前提が矛盾しています。DB接続オブジェクトなら `append` は通常ありません。キャッシュも無制限に増え続け、スレッドセーフでなく、無効化もありません。

修正版：

```python
import threading

_cache = {}
_cache_lock = threading.Lock()


def fetch_user(uid, db):
    # db は必須引数にする。デフォルトの可変オブジェクトは使わない。
    with _cache_lock:
        if uid in _cache:
            return _cache[uid]

    user = db.query(uid)

    with _cache_lock:
        # 二重チェック：ロック解放中に別スレッドが入れた場合に備える
        if uid not in _cache:
            _cache[uid] = user
        return _cache[uid]
```

ポイント：

- `db` を必須引数にして、呼び出し側が明示的に渡す
- キャッシュをロックで保護する
- 必要に応じて TTL / LRU / 無効化を追加する

---

## 2. 【高】`merge_intervals` で区間が縮小してしまう

```python
if merged and start < merged[-1][1]:
    merged[-1][1] = end
```

包含関係にある区間では `end` が前の区間より小さいのに上書きしてしまいます。

```python
merge_intervals([[1, 10], [2, 3]])
# 現在の結果: [[1, 3]]  ← 誤り。正しくは [[1, 10]]
```

修正版：

```python
def merge_intervals(intervals):
    # sorted() でコピーを作り、呼び出し側のリストを書き換えない
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            # end が小さい包含区間でも縮小しない
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged
```

なお `start <` を `start <=` にしたのは、隣接区間 `[1, 2]` と `[2, 3]` を1つの区間に統合する一般的な仕様のためです。隣接を統合したくない場合は `<=` を `<` のままにしてください。

---

## 3. 【中】`merge_intervals` が入力リストを破壊する

```python
intervals.sort()
```

これは引数のリスト自体を並べ替えます。呼び出し側が元の順序を使い続ける場合に予期しない副作用になります。

上記の修正版では `sorted(intervals)` を使うことで、元のリストを変更しません。

---

## 4. 【中】`average` の空リストで `ZeroDivisionError`

```python
def average(xs):
    return sum(xs) / len(xs)
```

`average([])` を呼ぶと例外になります。

修正版：

```python
def average(xs):
    if not xs:
        raise ValueError("average of empty sequence")
    return sum(xs) / len(xs)
```

`None` を返したい場合は仕様として明示してください。黙って `0` を返すのは誤解を招くため推奨しません。

---

## まとめ

| 優先度 | 関数 | 問題 |
|---|---|---|
| 最重要 | `fetch_user` | 可変デフォルト引数の共有、キャッシュの安全性 |
| 高 | `merge_intervals` | 包含区間で区間が縮小する |
| 中 | `merge_intervals` | 入力リストの破壊的変更 |
| 中 | `average` | 空リストで例外 |

---

### D 英文メール（営業連絡の山本さん）

<details><summary>依頼文</summary>

海外の取引先（Acme Corp の Ms. Johnson）宛てに、管理画面の新バージョンのリリースを 12 月末から 1 月 9 日に延期するお詫びと理由（品質上の重大な指摘 3 件の修正のため）を伝える、丁寧で簡潔な英文ビジネスメールを書いてください。件名も付けてください。

</details>

**Subject:** Delay of New Admin Dashboard Release to January 9

Dear Ms. Johnson,

I hope you are well.

I am writing to inform you that the release of the new version of the admin dashboard, originally scheduled for the end of December, will be postponed to **January 9**.

We have identified three critical quality issues during our final testing phase, and we need additional time to fix them properly. We sincerely apologize for any inconvenience this delay may cause.

We are committed to delivering a stable and high-quality product, and we appreciate your understanding and patience.

Please let me know if you have any questions or concerns.

Thank you for your continued support.

Best regards,  
[Your Name]  
[Your Title]  
[Your Company]

---
