"""Read past sessions of Claude Code, Codex and Antigravity, and turn them into a hand-over for housho.

Every reader yields the same thing: a `Session` whose `messages` are plain chat messages
(`{"role": "user"|"assistant", "content": str}`). Tool calls and their results are written out as text, so that the
model does not have to know the other agent's tool names. `handoff()` then fits a session into a token budget:
the newest turns are kept word for word, the older ones become a short digest (what was asked, what was answered,
which files were touched and which commands ran).

Standard library only. Locations (override with the environment variables in brackets):
    Claude Code   ~/.claude/projects/<dir>/<uuid>.jsonl            [CLAUDE_CONFIG_DIR]
    Codex         ~/.codex/sessions/Y/M/D/rollout-*.jsonl          [CODEX_HOME]
    Antigravity   ~/.gemini/antigravity-cli/conversations/*.db     [ANTIGRAVITY_HOME]
"""
from __future__ import annotations

import glob
import json
import os
import re
import sqlite3
import time
from dataclasses import dataclass, field

SOURCES = ("claude", "codex", "antigravity")
TOOL_OUT_CHARS = 1500          # a tool result longer than this is cut in the hand-over (head and tail kept)
TOOL_ARG_CHARS = 400


@dataclass
class Session:
    source: str                 # claude | codex | antigravity | housho
    id: str
    path: str
    cwd: str = ""
    title: str = ""
    mtime: float = 0.0
    messages: list = field(default_factory=list)
    last: str = ""              # the most recent request of the user, cleaned (for the session list)

    def ref(self) -> str:
        return f"{self.source}:{self.id}"


# ---------------------------------------------------------------- helpers

def _cut(text: str, n: int) -> str:
    text = text or ""
    if len(text) <= n:
        return text
    h = n * 2 // 3
    return text[:h] + f"\n…(中略 {len(text) - n} 文字)…\n" + text[-(n - h):]


def _short_args(args) -> str:
    if not isinstance(args, str):
        args = json.dumps(args, ensure_ascii=False)
    return _cut(args, TOOL_ARG_CHARS)


def _push(msgs: list, role: str, text: str) -> None:
    """Append, merging with the previous message of the same role (a model wants alternating turns)."""
    text = (text or "").strip()
    if not text:
        return
    if msgs and msgs[-1]["role"] == role:
        msgs[-1]["content"] += "\n\n" + text
    else:
        msgs.append({"role": role, "content": text})


def _tool_call_text(name: str, args) -> str:
    return f"[実行: {name} {_short_args(args)}]"


def _tool_result_text(out) -> str:
    if isinstance(out, list):
        out = "\n".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in out)
    return "[結果]\n" + _cut(str(out), TOOL_OUT_CHARS)



_NOISE = re.compile(r"^(<command-name>|<local-command|<command-message>|Caveat:|\[Request interrupted|<system-reminder>|<task-notification>|\[実行:|\[結果\]|/clear|/resume|/exit)")


def clean_text(text: str, limit: int = 110) -> str:
    """One readable line out of a request: pasted-content tags, markdown marks and runs of blanks removed. A session that
    continues an earlier one starts with a long summary: its stated request is taken instead of the boilerplate."""
    text = text or ""
    m = re.search(r"Primary Request and Intent:\s*(.+?)(?:\n\s*\n|\n\s*\d+\. )", text, re.S) if "previous conversation" in text[:200] else None
    if m:
        text = "(続き) " + m.group(1)
    text = re.sub(r"</?pasted_content[^>]*>", " ", text)
    text = re.sub(r"<system-reminder>.*?</system-reminder>", " ", text, flags=re.S)
    text = re.sub(r"^[#>\-\*\s]+", "", text.strip())
    text = re.sub(r"[#*`]+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:limit] + ("…" if len(text) > limit else "")


def is_noise(text: str) -> bool:
    return not text.strip() or bool(_NOISE.match(text.lstrip()))


def _title(msgs: list) -> str:
    for m in msgs:
        if m["role"] == "user" and not is_noise(m["content"]):
            return clean_text(m["content"])
    return ""


def _homes() -> dict:
    return {
        "claude": os.path.join(os.environ.get("CLAUDE_CONFIG_DIR") or os.path.expanduser("~/.claude"), "projects"),
        "codex": os.path.join(os.environ.get("CODEX_HOME") or os.path.expanduser("~/.codex"), "sessions"),
        "antigravity": os.path.join(os.environ.get("ANTIGRAVITY_HOME") or os.path.expanduser("~/.gemini/antigravity-cli"), "conversations"),
    }


# ---------------------------------------------------------------- Claude Code

def _claude_blocks(content) -> list:
    return [{"type": "text", "text": content}] if isinstance(content, str) else (content or [])


def read_claude(path: str) -> Session:
    s = Session("claude", os.path.basename(path)[: -len(".jsonl")], path, mtime=os.path.getmtime(path))
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                e = json.loads(line)
            except ValueError:
                continue
            if not s.cwd and e.get("cwd"):
                s.cwd = e["cwd"]
            if e.get("isSidechain") or e.get("type") not in ("user", "assistant") or e.get("isMeta"):
                continue
            role = e["type"]
            for b in _claude_blocks((e.get("message") or {}).get("content")):
                t = b.get("type")
                if t == "text":
                    _push(s.messages, role, b.get("text", ""))
                elif t == "tool_use":
                    _push(s.messages, "assistant", _tool_call_text(b.get("name", "?"), b.get("input", {})))
                elif t == "tool_result":
                    _push(s.messages, "user", _tool_result_text(b.get("content", "")))
    s.title = _title(s.messages)
    return s


# ---------------------------------------------------------------- Codex

def read_codex(path: str) -> Session:
    base = os.path.basename(path)[: -len(".jsonl")]
    m = re.search(r"([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})$", base)
    s = Session("codex", m.group(1) if m else base, path, mtime=os.path.getmtime(path))
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                e = json.loads(line)
            except ValueError:
                continue
            p = e.get("payload") or {}
            if e.get("type") == "session_meta":
                s.cwd = p.get("cwd", s.cwd)
                s.id = p.get("id", s.id)
                continue
            if e.get("type") != "response_item":
                continue
            t = p.get("type")
            if t == "message" and p.get("role") in ("user", "assistant"):
                text = "".join(b.get("text", "") for b in p.get("content", []) if isinstance(b, dict))
                if text.lstrip().startswith(("<environment_context>", "<user_instructions>", "# AGENTS.md")):
                    continue
                _push(s.messages, p["role"], text)
            elif t in ("function_call", "custom_tool_call"):
                _push(s.messages, "assistant", _tool_call_text(p.get("name", "?"), p.get("arguments", p.get("input", ""))))
            elif t in ("function_call_output", "custom_tool_call_output"):
                out = p.get("output", "")
                if isinstance(out, str) and out.startswith("{"):          # {"output": "...", "metadata": {...}}
                    try:
                        out = json.loads(out).get("output", out)
                    except ValueError:
                        pass
                _push(s.messages, "user", _tool_result_text(out))
    s.title = _title(s.messages)
    return s


# ---------------------------------------------------------------- Antigravity (SQLite, steps are protobuf)

def _varint(b: bytes, i: int):
    r = sh = 0
    while True:
        x = b[i]
        i += 1
        r |= (x & 127) << sh
        sh += 7
        if x < 128:
            return r, i


def pb_parse(b: bytes, depth: int = 0, maxd: int = 6) -> list:
    """Schema-less protobuf: [(field, 'v'|'s'|'b'|'m', value)]. Nested messages are guessed from the bytes."""
    out, i = [], 0
    while i < len(b):
        k, i = _varint(b, i)
        f, w = k >> 3, k & 7
        if f == 0:
            raise ValueError("field 0")
        if w == 0:
            v, i = _varint(b, i)
            out.append((f, "v", v))
        elif w == 2:
            n, i = _varint(b, i)
            d = b[i:i + n]
            i += n
            if len(d) < n:
                raise ValueError("short")
            sub = None
            if depth < maxd and d:
                try:
                    sub = pb_parse(d, depth + 1, maxd) or None
                except Exception:
                    sub = None
            try:
                t = d.decode("utf-8")
                is_text = all(c >= " " or c in "\n\t\r" for c in t)
            except UnicodeDecodeError:
                t, is_text = "", False
            if is_text and sub and len(t) > 3 and not re.fullmatch(r"[\x20-\x7e]{1,3}", t) and len(sub) <= 1 and sub[0][1] != "m":
                sub = None
            out.append((f, "s" if is_text and not sub else ("m" if sub else "b"), t if is_text and not sub else (sub if sub else d)))
        elif w == 1:
            i += 8
        elif w == 5:
            i += 4
        else:
            raise ValueError("wire type")
    return out


def _get(tree: list, *path):
    """First value at field path (e.g. 19, 2), or None."""
    for f, k, v in tree:
        if f == path[0]:
            if len(path) == 1:
                return v
            if k == "m":
                r = _get(v, *path[1:])
                if r is not None:
                    return r
    return None


def _all(tree: list, f: int) -> list:
    return [v for ff, _, v in tree if ff == f]


def _walk_strings(tree: list):
    for f, k, v in tree:
        if k == "s":
            yield f, v
        elif k == "m":
            yield from _walk_strings(v)


def read_antigravity(path: str) -> Session:
    s = Session("antigravity", os.path.basename(path)[: -len(".db")], path, mtime=os.path.getmtime(path))
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        rows = con.execute("select idx, step_type, step_payload from steps order by idx").fetchall()
    finally:
        con.close()
    for _, t, payload in rows:
        try:
            tree = pb_parse(payload or b"")
        except Exception:
            continue
        if t == 14:                                              # the user's message
            text = _get(tree, 19, 2) or _get(tree, 19, 3, 1) or ""
            _push(s.messages, "user", text)
            if not s.cwd:
                for _, v in _walk_strings(_all(tree, 19)[0] if _all(tree, 19) else []):
                    if v.startswith("file:///"):
                        s.cwd = v[7:]
                        break
        elif t == 15:                                            # the model's turn: text, thinking (dropped), tool call
            body = _all(tree, 20)
            if not body:
                continue
            body = body[0]
            _push(s.messages, "assistant", _get(body, 1) or "")
            call = _get(body, 7)
            if call:
                _push(s.messages, "assistant", _tool_call_text(_get(call, 2) or "?", _get(call, 3) or ""))
        elif t == 132:                                           # a tool's result: the longest text outside the call echo
            call = _get(tree, 5, 4) or []
            skip = {_get(call, 3) or "", _get(call, 1) or "", _get(call, 2) or ""}
            texts = [v for f, v in _walk_strings([x for x in tree if x[0] not in (1, 4, 5, 12, 20, 26, 32)]) if v not in skip and len(v) > 3]
            if texts:
                _push(s.messages, "user", _tool_result_text(max(texts, key=len)))
    s.title = _title(s.messages)
    return s


# ---------------------------------------------------------------- discovery

def _files(source: str) -> list:
    root = _homes()[source]
    if source == "claude":
        paths = glob.glob(os.path.join(root, "*", "*.jsonl"))
    elif source == "codex":
        paths = glob.glob(os.path.join(root, "**", "rollout-*.jsonl"), recursive=True)
    else:
        paths = glob.glob(os.path.join(root, "*.db"))
    return sorted(paths, key=os.path.getmtime, reverse=True)


_READERS = {"claude": read_claude, "codex": read_codex, "antigravity": read_antigravity}


def _entry_user_text(source: str, e: dict) -> str:
    """The text of a user request in one line of a Claude Code / Codex file ("" for anything else: tool results, sub-agents, injected context)."""
    p = e.get("payload") or {}
    if source == "codex":
        if e.get("type") == "response_item" and p.get("type") == "message" and p.get("role") == "user":
            text = "".join(b.get("text", "") for b in p.get("content", []) if isinstance(b, dict))
            return "" if text.lstrip().startswith(("<environment_context>", "<user_instructions>", "# AGENTS.md")) else text
        return ""
    if e.get("type") != "user" or e.get("isSidechain") or e.get("isMeta"):
        return ""
    return "\n".join(b.get("text", "") for b in _claude_blocks((e.get("message") or {}).get("content")) if b.get("type") == "text")


def _tail_lines(path: str, size: int = 262144) -> list:
    with open(path, "rb") as f:
        f.seek(0, os.SEEK_END)
        n = f.tell()
        f.seek(max(0, n - size))
        data = f.read()
    lines = data.decode("utf-8", "replace").split("\n")
    return lines[1:] if n > size else lines


def peek(source: str, path: str) -> Session:
    """Directory, purpose (first real request) and the last request, from the head and the tail of the file: cheap enough to
    list hundreds of sessions."""
    s = Session(source, os.path.basename(path).rsplit(".", 1)[0], path, mtime=os.path.getmtime(path))
    if source == "antigravity":
        con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        try:
            first = con.execute("select step_payload from steps where step_type = 14 order by idx limit 8").fetchall()
            last = con.execute("select step_payload from steps where step_type = 14 order by idx desc limit 8").fetchall()
        finally:
            con.close()
        def utext(row):
            tree = pb_parse(row[0])
            return tree, (_get(tree, 19, 2) or _get(tree, 19, 3, 1) or "")
        for row in first:
            tree, text = utext(row)
            if not s.cwd:
                for _, v in _walk_strings(_all(tree, 19)[0] if _all(tree, 19) else []):
                    if v.startswith("file:///"):
                        s.cwd = v[7:]
                        break
            if not s.title and not is_noise(text):
                s.title = clean_text(text)
        for row in last:
            _, text = utext(row)
            if not is_noise(text) and len(text.strip()) >= 10:
                s.last = clean_text(text)
                break
        return s
    m = re.search(r"([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})$", s.id)
    if source == "codex" and m:
        s.id = m.group(1)
    with open(path, encoding="utf-8", errors="replace") as f:
        for n, line in enumerate(f):
            if n > 600 or (s.cwd and s.title):
                break
            try:
                e = json.loads(line)
            except ValueError:
                continue
            if source == "codex" and e.get("type") == "session_meta":
                s.cwd, s.id = (e.get("payload") or {}).get("cwd", ""), (e.get("payload") or {}).get("id", s.id)
            s.cwd = s.cwd or (e.get("cwd", "") if source == "claude" else "")
            text = _entry_user_text(source, e)
            if text and not s.title and not is_noise(text):
                s.title = clean_text(text)
    fallback = ""
    for line in reversed(_tail_lines(path)):
        try:
            e = json.loads(line)
        except ValueError:
            continue
        text = _entry_user_text(source, e)
        if text and not is_noise(text):
            if len(text.strip()) >= 10:                           # "続けて" and "はい" say nothing about the work
                s.last = clean_text(text)
                break
            fallback = fallback or clean_text(text)
    s.last = s.last or fallback
    if s.last == s.title:
        s.last = ""                                           # one request only: no second line
    return s


def list_sessions(sources=SOURCES, cwd: str | None = None, limit: int = 30) -> list:
    """Newest first. A light listing (id, path, mtime; title from the first lines), not the whole conversation."""
    out = []
    enc = re.sub(r"[/.]", "-", os.path.realpath(cwd)) if cwd else None
    for src in sources:
        for p in _files(src):
            if enc and src == "claude" and os.path.basename(os.path.dirname(p)) != enc:
                continue                                         # the directory name is the project path
            try:
                st = peek(src, p)
            except Exception:
                continue
            if cwd and st.cwd and os.path.realpath(st.cwd) != os.path.realpath(cwd):
                continue
            out.append(st)
            if len([x for x in out if x.source == src]) >= limit:
                break
    return sorted(out, key=lambda x: -x.mtime)[:limit]


def load(ref: str, sources=SOURCES) -> Session | None:
    """`claude:<id>`, `codex:<id>`, `antigravity:<id>` or a bare id / id prefix / path to a session file."""
    src = None
    if ":" in ref and ref.split(":", 1)[0] in SOURCES:
        src, ref = ref.split(":", 1)
    if os.path.isfile(ref):
        kind = "antigravity" if ref.endswith(".db") else ("codex" if os.path.basename(ref).startswith("rollout-") else "claude")
        return _READERS[kind](ref)
    for source in ([src] if src else sources):
        for p in _files(source):
            base = os.path.basename(p)
            if ref and ref in base:
                return _READERS[source](p)
    return None


# ---------------------------------------------------------------- hand-over

def estimate_tokens(text: str) -> int:
    return int(len(text) / 2.2) + 4


def digest(dropped: list) -> str:
    """A deterministic summary of the turns that no longer fit."""
    asked, answered, files, cmds = [], [], [], []
    for m in dropped:
        c = m["content"]
        if m["role"] == "user" and not c.startswith("[結果]"):
            asked.append("・" + re.sub(r"\s+", " ", c)[:160])
        elif m["role"] == "assistant":
            plain = re.sub(r"\[実行:.*?\]", "", c, flags=re.S).strip()
            if plain:
                answered.append("・" + re.sub(r"\s+", " ", plain)[:160])
        for name, args in re.findall(r"\[実行: (\S+) (.*?)\]", c, flags=re.S):
            fm = re.search(r'"(?:file_path|path|AbsolutePath|TargetFile|filePath)"\s*:\s*"([^"]+)"', args)
            if fm and fm.group(1) not in files:
                files.append(fm.group(1))
            cm = re.search(r'"(?:command|cmd|CommandLine)"\s*:\s*"((?:[^"\\]|\\.)*)"', args)
            if cm:
                cmds.append(cm.group(1)[:100])
    parts = ["（ここまでの経緯の要約。長すぎるので古い部分は削りました）"]
    if asked:
        parts.append("依頼:\n" + "\n".join(asked[-12:]))
    if answered:
        parts.append("答えたこと(最後の方):\n" + "\n".join(answered[-8:]))
    if files:
        parts.append("触れたファイル: " + ", ".join(files[-20:]))
    if cmds:
        parts.append("実行したコマンド(最後の方):\n" + "\n".join("・" + c for c in cmds[-10:]))
    return "\n\n".join(parts)


def handoff(session: Session, budget_tokens: int = 7000) -> list:
    """Messages (user/assistant) that carry the session over: the newest turns verbatim within the budget, the rest as a digest.
    The result starts with a user message and alternates roles."""
    msgs = [dict(m) for m in session.messages]
    full = sum(estimate_tokens(m["content"]) for m in msgs)
    reserve = 0 if full <= budget_tokens else budget_tokens // 4       # room for the digest of what is dropped
    budget_tokens -= reserve
    kept, used = [], 0
    for m in reversed(msgs):
        c = m["content"]
        if estimate_tokens(c) > budget_tokens // 3:                # one huge message must not take the whole budget
            c = _cut(c, budget_tokens // 3 * 2)
            m = {"role": m["role"], "content": c}
        n = estimate_tokens(c)
        if used + n > budget_tokens and kept:
            break
        kept.append(m)
        used += n
    kept.reverse()
    dropped = msgs[: len(msgs) - len(kept)]
    head = f"これは別のエージェント({session.source})との過去の会話の続きです。作業ディレクトリ: {session.cwd or '不明'}。"
    if dropped:
        head += "\n\n" + _cut(digest(dropped), int(reserve * 2.2) - 120)
    out = []
    _push(out, "user", head)
    for m in kept:
        _push(out, m["role"], m["content"])
    if out[-1]["role"] == "assistant":
        pass                                                      # the next user turn follows
    elif len(out) > 1:
        _push(out, "assistant", "（ここまでが引き継いだ会話です。続きの指示をください。）")
    return out
