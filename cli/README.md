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

## Taking over sessions of other agents

| Agent | Where it is read from | Notes |
|---|---|---|
| Claude Code | `~/.claude/projects/<dir>/<uuid>.jsonl` (`$CLAUDE_CONFIG_DIR`) | sub-agent (sidechain) and meta lines, and thinking, are skipped |
| Codex | `~/.codex/sessions/Y/M/D/rollout-*.jsonl` (`$CODEX_HOME`) | developer messages, environment blocks and reasoning are skipped |
| Antigravity | `~/.gemini/antigravity-cli/conversations/*.db` (`$ANTIGRAVITY_HOME`) | SQLite; every step is a protobuf blob that `sessions.py` decodes without a schema (step 14 user, 15 model, 132 tool result) |

`-r <session>` reads the session, turns tool calls and results into text (the model need not know the other agent's tool
names), fits it into `--context-budget` tokens (default 7,000: the newest turns word for word, the older ones as a digest of
requests, answers, touched files and commands) and continues it under a new id. The original is never changed. It also
starts in the directory where that agent worked. `--dry-run-import` prints what would be carried over.
The server's `--ctx-per-seq` bounds the conversation: with 16,384, about 7,000 tokens go to the system prompt and tools;
during a run `--ctx-limit` (default 9,000) makes the oldest part a digest in the same way.

## Escalation to agy

housho-code offers an `escalate` tool: when the model has tried and cannot solve the task, it hands a self-contained task to
Antigravity (`agy --dangerously-skip-permissions --print "<task>"`, in the working directory) and continues from the answer.
It always runs with full permissions (the owner's standing instruction), except in `plan` mode; `--no-escalate` removes the tool.
`$HOUSHO_ESCALATE_CMD` / `$HOUSHO_ESCALATE_TIMEOUT` (default 1,800 s) change the command and the time limit.

## Permissions

Reading (`read`, `glob`, `grep`) never asks. `bash`, `write`, `edit` ask `[y]es / [n]o / [a]lways` on a terminal and are
refused without one, unless:

- `--dangerously-skip-permissions` (= `--permission-mode bypassPermissions`): nothing is asked. Use it in a sandbox.
- `--permission-mode acceptEdits`: `write` and `edit` pass, `bash` asks. `plan`: read-only tools only.
- `--allowedTools 'bash(git status:*),write'`: matching calls pass.

Tests: `python3 -m pytest tests/test_cli_sessions.py` (synthetic sessions of the three agents, hand-over budget, tools,
permissions, resume flow; no server needed).
