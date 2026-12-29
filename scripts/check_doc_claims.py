#!/usr/bin/env python3
"""Mechanical verification of README.md and docs/gx10-port.md claims:
1. Throughput sign & arithmetic consistency across all tok/s before/after + % pairs
   (inline arrows, markdown tables, and steady-state summaries).
2. Explicit P2 prefill-only attribution (and decode noise note).
3. Absence of unconditional greedy-match guarantee wording in Glimmer P0/P1/P2 sections.
4. Explicit regression-check scope caveat on the mechanical gate test.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS = [ROOT / "README.md", ROOT / "docs" / "gx10-port.md"]

errors: list[str] = []


def strip_md(s: str) -> str:
    return s.replace("`", "").replace("**", "")


def verify_pair(path: Path, a: float, b: float, pct: float, ctx: str) -> None:
    expected = (b - a) / a * 100.0
    if abs(expected) > 0.05 and (expected * pct < 0):
        errors.append(
            f"{path.name}: sign mismatch for {a} -> {b} tok/s ({ctx}): reported {pct:+.2f}%, expected {expected:+.2f}%"
        )
    elif abs(pct - expected) > 0.15:
        errors.append(
            f"{path.name}: arithmetic drift for {a} -> {b} tok/s ({ctx}): reported {pct:+.2f}%, expected {expected:+.2f}%"
        )


def check_throughput_signs(path: Path, text: str) -> int:
    clean = strip_md(text)
    checked = 0

    # Pattern 1: "A -> B tok/s (±X%" (e.g. `3,094 → 3,024 tok/s (-2.26%`)
    p1 = re.compile(
        r"([0-9][0-9,]*(?:\.[0-9]+)?)\s*(?:tok/s)?\s*(?:→|->)\s*([0-9][0-9,]*(?:\.[0-9]+)?)\s*tok/s\s*\(([+-][0-9]+(?:\.[0-9]+)?)%"
    )
    for m in p1.finditer(clean):
        a = float(m.group(1).replace(",", ""))
        b = float(m.group(2).replace(",", ""))
        pct = float(m.group(3))
        verify_pair(path, a, b, pct, "arrow")
        checked += 1

    # Pattern 2: "B tok/s (..; down from/from [cold-start] first60 A tok/s / .., ±X% throughput"
    p2 = re.compile(
        r"([0-9][0-9,]*(?:\.[0-9]+)?)\s*tok/s\s*\([^)]*?first60\s+([0-9][0-9,]*(?:\.[0-9]+)?)\s*tok/s[^)]*?([+-][0-9]+(?:\.[0-9]+)?)%\s*throughput"
    )
    for m in p2.finditer(clean):
        b = float(m.group(1).replace(",", ""))
        a = float(m.group(2).replace(",", ""))
        pct = float(m.group(3))
        verify_pair(path, a, b, pct, "steady-from-first60")
        checked += 1

    # Pattern 3: 90s table rows `| ... (A tok/s) | ... (B tok/s) | ±X% |`
    p3 = re.compile(
        r"\(([0-9][0-9,]*(?:\.[0-9]+)?)\s*tok/s\)\s*\|\s*[^|]*\(([0-9][0-9,]*(?:\.[0-9]+)?)\s*tok/s\)\s*\|\s*([+-][0-9]+(?:\.[0-9]+)?)%"
    )
    for m in p3.finditer(clean):
        a = float(m.group(1).replace(",", ""))
        b = float(m.group(2).replace(",", ""))
        pct = float(m.group(3))
        verify_pair(path, a, b, pct, "90s-table")
        checked += 1

    if checked < 4:
        errors.append(f"{path.name}: expected >= 4 throughput-change pairs, only matched {checked}")
    return checked


def check_required_caveats(path: Path, text: str) -> None:
    low = text.lower()
    if "prefill only" not in low and "prefill speedup only" not in low:
        errors.append(f"{path.name}: missing explicit P2 'prefill only' scoping")
    if "within measurement noise" not in low and "within noise" not in low:
        errors.append(f"{path.name}: missing P2 decode 'within noise' caveat")
    if "does not guarantee optimal dispatch for unmeasured shapes" not in low:
        errors.append(f"{path.name}: missing mechanical gate unmeasured-shapes scope caveat")
    if "3,024" not in text or "1,123" not in text or "826" not in text or "381" not in text:
        errors.append(f"{path.name}: missing 10-min steady-state representative values (3,024/1,123, 826/381)")
    if "2,721" not in text or "66.4%" not in text:
        errors.append(f"{path.name}: missing prominent combined P0+P1+P2 vs Baseline match figure (2,721/4,096, 66.4%)")
    if "+0.0%" not in text:
        errors.append(f"{path.name}: missing Llama3-70B g=128 no-speedup (+0.0%) case")
    if "not universal thresholds" not in low:
        errors.append(f"{path.name}: missing shared-load non-universal gate threshold caveat")

    forbidden = [
        r"match identically \(`first_div = -1`",
        r"greedy[- ]match guaranteed",
        r"一致保証",
    ]
    for fpat in forbidden:
        if re.search(fpat, text, re.IGNORECASE):
            errors.append(f"{path.name}: forbidden unconditional match wording matched `{fpat}`")


def main() -> int:
    total_pairs = 0
    for doc in DOCS:
        if not doc.exists():
            errors.append(f"missing {doc}")
            continue
        text = doc.read_text(encoding="utf-8")
        n = check_throughput_signs(doc, text)
        total_pairs += n
        check_required_caveats(doc, text)
        print(f"[doc-lint] {doc.name}: verified {n} throughput-change pairs")

    if errors:
        print("\nDOC-LINT FAILURES:")
        for e in errors:
            print("  -", e)
        return 1
    print(f"[doc-lint] PASS ({len(DOCS)} files, {total_pairs} throughput pairs, all caveats verified)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
