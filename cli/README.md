# housho-code — a coding agent for the terminal, and a way to take over other agents' sessions

`cli/housho-code` talks to a running `housho-serve` (OpenAI-compatible `/v1/chat/completions`, tool calling, a session id
so the conversation stays on the GPU). Python 3, standard library only.

```
housho-code "fix the failing test"            # interactive
housho-code -p "list the TODOs"               # one answer on stdout (stdin also works); --output-format json
housho-code -c                                # continue the latest session of this directory
housho-code -r                                # pick a session of this directory from a list
housho-code -r <id|prefix|claude:<id>|codex:<id>|antigravity:<id>|path-to-session>
housho-code --list-sessions [--all]
housho-code --dangerously-skip-permissions …  # run every tool without asking
```

Server: `--url` or `$HOUSHO_URL` (default `http://127.0.0.1:8400`). Our own sessions: `~/.housho/sessions/<id>.jsonl` (`$HOUSHO_HOME`).

`./housho ...` (repo root) starts `housho-serve` via `scripts/serve_rtx4090.sh` if nothing answers at the port
(`HOUSHO_PORT`, default 20561), waits for `/v1/live`, then runs `housho-code` — full access by default. Use
`--no-start-server` to skip the auto-start, or `--url ...` to point elsewhere. Bare `housho-code` does not auto-start
unless `--start-server` is given (then it starts `scripts/serve_rtx4090.sh` on the `--url` port).

Web search: the `web_search` tool queries a local RustXNG metasearch server at `http://127.0.0.1:29483`
(`$HOUSHO_WEB_SEARCH_URL` to override). It is read-only, so it also runs in plan mode. Verify it without a model:
`python3 skills/housho-web-search/scripts/check_web_search.py`.

Terminal Hub: started by Terminal Hub (agent `housho`: Start Agent, Composer's Run housho, org workers), housho-code reports each
turn to `$TERMINAL_HUB_URL` (`/api/hooks/agent-event` at the start, `/api/hooks/claude-stopped` with agent `housho` and the whole
reply at the end), so its prompt queue, organisations, Swarm and notifications work. Active only in a tmux pane with
`TERMINAL_HUB_URL` set. In tmux it also re-executes itself as `housho-code` (argv[0], so tmux shows that command; `HOUSHO_NO_RENAME=1`
to skip), sets the title `housho: working` / `housho: idle`, and turns on bracketed paste, so a pasted multi-line text is one prompt.

Images: `read` on a PNG, JPEG, GIF or WebP shows the picture to the model when the server can see (llama-server with `--mmproj`,
as `scripts/serve_llamacpp_rtx4090.sh` starts it; detected from `/props`, or from housho-gate's `/v1/stats`). The tool result is
a one-line note and the picture follows as the next user turn (an OpenAI `image_url` part). With Pillow installed, pictures over
`$HOUSHO_IMAGE_MAX_SIDE` px (default 1568) are scaled down. `HOUSHO_IMAGES=0/1` forces it off or on; if the server refuses
images, they are turned into notes and the request is sent again. Other binary files are refused instead of being read as text,
and every tool result is capped (30,000 chars) so that one call cannot overflow the context.

## Using Pi as the terminal frontend

From the repository root, with the Pi coding agent on PATH (tested with 0.85.1):

```sh
./housho --frontend pi                              # managed ComfyUI Wrapper, qwen3.8
./housho --frontend pi --url http://127.0.0.1:20561 # an already running HOUSHO API
./housho --frontend pi --url http://127.0.0.1:20561 -c
```

Pi mode uses the current working directory, Pi tools and Pi session files. It connects to the
selected endpoint without starting a GPU runtime. For a HOUSHO endpoint, the bundled extension
sends Pi's current session ID on every request, including tool results and resumed conversations.
The managed Wrapper accepts standard chat completions and releases the GPU after each request.
Pi's `-c` resumes a Pi conversation. Use `housho-code -r` for importing other agents' histories.

The repository's `.pi/settings.json` gives queued requests 1900 seconds and disables automatic
retry. When launching from a different project, apply those retry settings there as well.

## Taking over sessions of other agents

| Agent | Where it is read from | Notes |
|---|---|---|
| Claude Code | `~/.claude/projects/<dir>/<uuid>.jsonl` (`$CLAUDE_CONFIG_DIR`) | sub-agent (sidechain) and meta lines, and thinking, are skipped |
| Codex | `~/.codex/sessions/Y/M/D/rollout-*.jsonl` (`$CODEX_HOME`) | developer messages, environment blocks and reasoning are skipped |
| Antigravity | `~/.gemini/antigravity-cli/conversations/*.db` (`$ANTIGRAVITY_HOME`) | SQLite; every step is a protobuf blob that `sessions.py` decodes without a schema (step 14 user, 15 model, 132 tool result) |

`-r <session>` reads the session, turns tool calls and results into text (the model need not know the other agent's tool
names), fits it into `--context-budget` tokens (default 60,000, `$HOUSHO_IMPORT_BUDGET`: the newest turns word for word, the older ones as a digest of
requests, answers, touched files and commands) and continues it under a new id. The original is never changed. It also
starts in the directory where that agent worked. `--dry-run-import` prints what would be carried over.
The server's `--ctx-per-seq` bounds the conversation. Muse Glimmer supports 1,048,576 tokens; see "1M-token contexts" below.
During a run `--ctx-limit` (default 900,000, `$HOUSHO_CTX_LIMIT`) makes the oldest part a digest in the same way; set it to the
server's `--ctx-per-seq` minus ~10,000 (16,384 server: 6,000).

## Choosing a session to take over

`housho-code -r` (no argument) opens an **arrow-key picker** over the sessions of **this directory**, from housho-code, Claude Code,
Codex and Antigravity together, newest first. `↑` `↓` (or `j` `k`) move the highlight, `PgUp` `PgDn` `Home` `End` jump, `Enter` takes the
session over, `Esc` or `q` cancels. `a` switches to **every directory**; `c` `x` `g` `h` show only Claude Code / Codex / Antigravity /
housho-code (press again for all); `/` starts a filter on title, directory or id (type, `Enter`; `Esc` clears). Inside a running
session `/resume` opens the same picker and switches to the chosen one. Without a terminal, or with `HOUSHO_PICK_LINES=1`, the picker
is the typed-number list instead (number, `a`, `c/x/g/h`, `/words`, `n` `p`, `q`). The list reads only the
head of each file (hundreds of sessions in well under a second); the chosen one is read in full and carried over (below), and housho-code
continues in the directory where that agent worked.

The list shows what each session was **for**, not ids: `2時間前  Claude  zelpm  <the first real request, cleaned of pasted-content
tags and markdown>` and, below it, `└ 直近: <the last substantial request>`. A session that continues an earlier one shows its stated
request (`(続き) …`). Titles come from the head of each file and the last request from its tail, so the list stays fast.

## Resuming is instant

Taking a session over (or `/resume`) starts reading it into housho **in the background at once** (`"warm": true`, a prefill-only
request the server keeps as the conversation so far), with the live bar showing the progress; `✓ 会話の読み込み完了` appears when done.
The first question then starts from the cache: measured on a taken-over session of 25.2k tokens, warm-up 27 s while the prompt is
shown, then first output 0.2 s with 25.2k of 25.3k tokens cached (without it: ~25 s of prefill after the question). If the server still
holds the conversation (same session id) it answers `already` at once. `--no-warm` turns it off. With the server's `--session-dir` the conversation is also kept on **disk**: after a server restart the first question reads it back (measured: 12.7k tokens, first token 0.06 s) instead of evaluating it again. Needs a housho-serve with `warm`
(housho >= this commit); an older server just makes the first question pay the prefill.

## Sub-agents (`task`)

The model can start sub-agents: `task(description, prompt)` runs an independent worker with its own conversation (session id
`<parent>-sub<n>`, visible as its own row in the live web UI), the same tools and the same permissions, and returns a short report. It does
not see the parent's conversation, so the prompt must be complete. Several `task` calls in one turn run **in parallel** (at most
`HOUSHO_MAX_SUBAGENTS`, default 4, at a time; the rest wait). A sub-agent cannot start sub-agents or escalate, is limited to 25 turns, and
leaves no session file. The system prompt tells the model to split independent work this way. Tried with the real model: asked to count the
lines of three files, it started three tasks at once (all done in 8 s) and combined the answers. `--no-task` turns it off.

## Live status

While a request runs, a bar on the bottom row of the terminal (`--no-status` hides it) shows, from the server's `/v1/live`:
`▸ プリフィル 12.3k/57.0k tok (21%)  1.5k tok/s  8 s  残り約 30 s`, then `▸ 生成 123 tok  38.0 tok/s`, or `順番待ち` / `メモリ待ち` while
it waits, and `ほか N 本が実行中` for the other contexts on the server. When the turn ends a line gives the time to the first output,
input tokens (and how many came from the cache) and the generation speed.

## Streaming

Replies are streamed (server-sent events of housho-serve): the model's **thinking** appears dimmed with a `∴` as it is written,
the answer follows on stdout, and every tool call is shown (`▶ bash <command>`) with the command's **output line by line while it
runs** (`│ …`, at most 40 lines on screen; the model gets all of it) and a closing line (`└ exit 0`). Thinking, tool calls and output go
to stderr, so `-p` keeps stdout clean. `--hide-thinking` hides the thinking, `--no-stream` waits for whole replies.
`--output-format stream-json` prints one JSON event per line instead (`thinking`, `text`, `tool_use`, `tool_output`, `tool_result`,
`result`) for programs; `--output-format json` prints only the final `{"session_id", "result"}`.

## Escalation to agy

housho-code offers an `escalate` tool: when the model has tried and cannot solve the task, it hands a self-contained task to
Antigravity (`agy --dangerously-skip-permissions --print "<task>"`, in the working directory) and continues from the answer.
It always runs with full permissions (the owner's standing instruction), except in `plan` mode; `--no-escalate` removes the tool.
`$HOUSHO_ESCALATE_CMD` / `$HOUSHO_ESCALATE_TIMEOUT` (default 1,800 s) change the command and the time limit.

## Permissions

By default housho-code runs in full access (`--permission-mode bypassPermissions`): nothing is asked, `bash`,
`write` and `edit` all run. `--dangerously-skip-permissions` is the same. Restrict with an explicit mode:

- `--permission-mode default`: `bash`, `write`, `edit` ask `[y]es / [n]o / [a]lways` on a terminal and are refused without one.
- `--permission-mode acceptEdits`: `write` and `edit` pass, `bash` asks. `plan`: read-only tools only.
- `--allowedTools 'bash(git status:*),write'`: matching calls pass.

Tests: `python3 -m pytest tests/test_cli_sessions.py` (synthetic sessions of the three agents, hand-over budget, tools,
permissions, resume flow; no server needed).

## 1M-token contexts

The model's own limit is 1,048,576 tokens. Start the server with `--ctx-per-seq 1048576` and these environment variables
(zelpm-home's `scripts/run_llm.sh` does): `HOUSHO_MUSE_KV_GLOBAL_PAGES=17000` (17,000 pages x 64 = 1.09M positions of
global-attention K/V, about 14 GB), `HOUSHO_MUSE_KV_REF_CTX=32768` (size the window pools for many ~32k conversations),
and **no host tier** (`HOUSHO_KV_HOST_GIB` unset: with one the server reports free room as the smaller pool and refuses prompts over ~53k).
Since a72fb2a the sliding-window pool is no longer asked to hold the whole prompt. Measured: a 77k-token prompt, 157 s
prefill (~490 tokens/s: attention grows with the length), the next turn 3 s from the cache, a question about the middle answered correctly.


## Claude Code skills

`housho-code` loads Claude Code's skill library by default: `~/.claude/skills/*/SKILL.md` plus every
`skills/` directory under `~/.claude/plugins/`. The system prompt carries a compact index (name + one-line
description), and the model loads a skill's full instructions with the read-only `skill` tool (allowed even in
plan mode) before starting work that matches it. `--no-skills` disables this, `--skills-dir DIR` (repeatable)
and `HOUSHO_SKILLS_DIRS` add directories; the first directory containing a skill wins.
