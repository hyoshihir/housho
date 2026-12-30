#!/usr/bin/env python3
"""Verify housho's web_search tool against the local RustXNG server, without a model.

Usage: python3 skills/housho-web-search/scripts/check_web_search.py [query]
Exit 0 when a live search returns results; prints the down-server error path too.
"""
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "cli"))
import housho_code
from housho_code import Tools

query = sys.argv[1] if len(sys.argv) > 1 else "RustXNG metasearch"

print("== live search ==")
out = Tools(ROOT).t_web_search(query, max_results=3)
print(out)
if out.startswith("error:") or out.startswith("(no results"):
    sys.exit("FAIL: live search returned no results (is RustXNG up on %s?)" % housho_code.WEB_SEARCH_URL)

print("\n== down-server error path ==")
saved = housho_code.WEB_SEARCH_URL
housho_code.WEB_SEARCH_URL = "http://127.0.0.1:9"
try:
    err = Tools(ROOT).t_web_search("x")
finally:
    housho_code.WEB_SEARCH_URL = saved
print(err)
assert err.startswith("error: web search unavailable"), err
print("\nOK: live search works and the down-server path degrades gracefully.")
