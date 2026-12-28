# Live view: `/ui` and `/v1/live`

`housho-serve` serves a one-page live view at `http://<host>:<port>/ui` (no build step, no dependencies; it is compiled into the
binary from `src/server/live_ui.inc`). It polls once a second: `/v1/live` and `/v1/stats`.

![live view](live-ui.png)

* **Cells**: one per sequence (`--seqs`). Orange = prefill (the filled part is how much of the prompt is evaluated), green = decode,
  yellow = waiting for its turn, red = held back for K/V memory, purple = waiting for a shared prefix, blue-grey = kept without a job,
  dark = free. Hover for the owner and the token counts.
* **Cards**: decode and prefill tokens per second, contexts / places, K/V positions in use, GPU utilisation, power, temperature and memory
  (of the GPU the server runs on), step rate, totals.
* **Charts**: tokens per second over the last two minutes; time to first token (histogram).
* **Table**: the busy contexts, oldest job first, with the owner (chat session id, or agent session / agent id / task key).

`GET /v1/live` returns `{"t", "n_seq", "places", "places_used", "contexts": [...]}`. Each context has `seq`, `evaluated` (tokens in the K/V
stream), `pending` (tokens still to evaluate), `generated`, `max_tokens`, `job`, `admitted`, `decoding`, `paused`, `mem_wait`,
`mem_deferred`, `prefix_wait`, `parked`, `tier`, `job_age_s`, `idle_s` and, when known, `owner`. It runs on the scheduler thread like `/v1/stats`.

How many agents run at once is `--seqs` (minus `--snapshots` for sessions); the page sizes itself to it. The scheduler design targets
256 resident agents (docs/muse-scheduler.md); a step carries up to `HOUSHO_NATIVE_BATCH` rows.

## Chat option `"warm": true`

`POST /v1/chat/completions` with `"session_id"`, the messages of a conversation that **ends with an assistant message**, and
`"warm": true` evaluates the conversation and generates nothing. The session then holds it as if the model had just written that last
reply, so the next request (same system turn, tools and `reasoning_effort`, one more user message) continues in place and evaluates only
the new turn. Measured: 12,079 tokens, warm-up 10.0 s; the follow-up 1.16 s with 12,079 cached tokens and a first token after 0.04 s
(a cold request: 10 s). A second warm request for the same conversation answers `{"warm": "already"}`.
