"""HOUSHO agent sessions (/v1/sessions) for housho-gate: the agents run on llama-server + DFlash.

The protocol is housho-serve's (src/server/serve.cpp), so benchmarks/harness/housho_client.py and the harnesses
built on it work unchanged:

  POST   /v1/sessions                 {"instruction": ..., "workspace": "/app", ...options}  -> {"id": ...}
  GET    /v1/sessions/<id>/next?wait=30   -> {"type":"exec","call_id":N,"command":...,"timeout_s":...}
                                             {"type":"done","result":{...}}   or   {"type":"idle"}
  POST   /v1/sessions/<id>/result     {"call_id": N, "exit_code": 0, "output": "..."}
  GET    /v1/sessions/<id>            status, accounting and the execution trace
  POST   /v1/sessions/<id>/stop       cancel the agents, keep the record
  DELETE /v1/sessions/<id>            cancel and forget

Nothing runs on this host: every command and every file operation is a shell command relayed to the harness, as with
housho-serve's remote workspace (the same commands: head -c, base64 chunks, find).

What the agent has (same names, descriptions and parameters as src/agent/agent.cpp): read_file, write_file,
edit_file, delete_file, list_dir, run, run_background, set_notes; with agents != 1 also fork, spawn, join, yield,
cancel. A fork worker starts with its lead's messages, so llama-server serves its prompt from the lead's slot (prompt
sharing) or the RAM cache instead of evaluating it again: the counterpart of housho-serve's KV fork.

Context: when a turn's prompt passes context_budget tokens, the outputs of older tool calls are replaced by a
one-line stub (the newest keep_recent tokens stay whole) and the notes are repeated; that changes the prompt once,
after which the cache serves it again.

Not here (housho-serve only): persistent memory tools (mem_*), the experience archive, thought forks and budgeted
thought forks, adaptive / dynamic thinking budgets, file ownership between workers, branch sandboxes, the ledger
files. Options that ask for them are reported back in result["unsupported_options"].
"""
import http.client, json, threading, time, uuid
from collections import deque

from housho_gate_live import stream_chat

SUPPORTED = {"instruction", "workspace", "run_timeout_s", "max_turns", "max_tokens", "agents", "reasoning",
             "context_budget", "keep_recent", "temperature", "top_p", "top_k", "seed", "task_id", "trial_id",
             "condition", "memory_tools", "token_budget"}
CHARS_PER_TOKEN = 3.5


def sh_quote(s):
    return "'" + s.replace("'", "'\\''") + "'"


def b64(s):
    import base64
    return base64.b64encode(s.encode()).decode()


def tool(name, desc, params):
    props, req = {}, []
    for p in params:
        pname, ptype, pdesc = p[0], p[1], p[2]
        props[pname] = {"type": ptype, "description": pdesc}
        if len(p) < 4 or p[3]:
            req.append(pname)
    return {"type": "function", "function": {"name": name, "description": desc,
                                             "parameters": {"type": "object", "properties": props, "required": req}}}


BASE_TOOLS = [
    tool("read_file", "Read a text file from the workspace.",
         [("path", "string", "File path"), ("offset", "integer", "First line to return (1-based), default 1", False),
          ("limit", "integer", "Maximum number of lines, default 400", False)]),
    tool("write_file", "Create or overwrite a text file in the workspace with the given content.",
         [("path", "string", "File path"), ("content", "string", "Full new content of the file")]),
    tool("edit_file", "Replace one exact occurrence of old_text with new_text in a file.",
         [("path", "string", "File path"), ("old_text", "string", "Exact text to replace; must occur once"),
          ("new_text", "string", "Replacement")]),
    tool("delete_file", "Delete a file of the workspace.", [("path", "string", "File path")]),
    tool("list_dir", "List files under a directory of the workspace (recursive, up to 300 entries).",
         [("path", "string", "Directory, default the workspace root", False)]),
    tool("run_background", "Start a long-running command (a server, a build) without waiting for it. Returns its process id "
                           "and the file that collects its output.", [("command", "string", "bash command line")]),
    tool("run", "Run a shell command in the task environment (working directory: the workspace). Returns the exit status and output.",
         [("command", "string", "bash command line"), ("timeout", "integer", "Seconds, default 120", False)]),
    tool("set_notes", "Replace your working notes. Notes survive context compaction and are given to your workers; keep them "
                      "short and current (conventions, interfaces, decisions, what is left to do).",
         [("text", "string", "The complete new notes")]),
]
LEAD_TOOLS = [
    tool("fork", "Start a worker that is a copy of you: it knows everything in your context, so `do` only names its part. "
                 "Returns at once; the result comes back with join or yield.",
         [("do", "string", "The worker's part of the job"), ("files", "string", "Files the worker owns, comma separated", False)]),
    tool("spawn", "Start a worker with an empty context for a self-contained task: `do` must hold complete instructions. "
                  "Returns at once; the result comes back with join or yield.",
         [("do", "string", "Complete instructions"), ("files", "string", "Files the worker owns, comma separated", False)]),
    tool("join", "Sleep until one task has finished (id) or all your tasks have (no id), and get the results.",
         [("id", "string", "Task id", False)]),
    tool("yield", "Sleep until the next result or message arrives. Use it when you have nothing left to do yourself.", []),
    tool("cancel", "Stop a task that is no longer needed.", [("id", "string", "Task id")]),
]

SYSTEM = ("You are an autonomous software engineering agent. Work in the workspace with the tools until the task is done, "
          "then reply with a short final report and no tool call. Paths are relative to the workspace root.\n"
          "Your active context is limited and is compacted from time to time. Keep what you must not lose in your notes (set_notes).")
SPAWN_RULES = ("\nYou can split a job among parallel workers. Decide the module layout and the interfaces first and write them down "
               "(set_notes). Then post one fork per module that can be built and tested on its own, all in one reply, each with the "
               "files it owns, and build a part yourself meanwhile. The runtime tracks the workers and brings you each result; never "
               "ask for status. When nothing is left for you to do, call yield. When the results are in, run everything together and "
               "fix what does not fit. Small or tightly coupled work is faster done yourself.")


class Cancelled(Exception):
    pass


class Task:
    def __init__(self, key, do, kind):
        self.key, self.do, self.kind = key, do, kind
        self.state, self.result, self.agent = "running", None, None
        self.done = threading.Event()


class AgentSession:
    def __init__(self, options, upstream, live=None):
        self.live = live
        self.id = "g" + uuid.uuid4().hex[:10]
        self.options, self.up = options, upstream
        self.state, self.cancelled = "queued", False
        self.mu = threading.Condition()
        self.out = deque()                      # commands waiting for the harness
        self.answers = {}                       # call id -> (exit, output) once arrived
        self.next_call = 1
        self.trace, self.events = [], []
        self.t_start = self.t_end = time.time()
        self.created_ms = int(time.time() * 1000)
        self.m = {k: 0 for k in ("turns", "tool_calls", "lead_generated", "worker_generated", "lead_prompt_tokens",
                                 "lead_cached_tokens", "worker_prefill_tokens", "worker_cached_tokens", "fork_inherited_tokens",
                                 "forks", "spawns", "tasks", "tasks_done", "tasks_failed", "workers_peak", "compactions",
                                 "draft_tokens", "draft_accepted", "think_tokens", "cutoffs", "repeat_calls")}
        self.llm_s = self.exec_s = 0.0
        self.exec_calls = 0
        self.status, self.final_text, self.errors = "running", "", []
        self.tasks, self.task_seq, self.live_workers = {}, 0, 0
        self.conns = set()                      # upstream connections in flight (closed on cancel)
        self.unsupported = sorted(k for k in options if k not in SUPPORTED and options[k] not in (False, 0, None, "", "off"))

    # ---- harness relay ----
    def relay(self, command, timeout_s):
        t0 = time.time()
        with self.mu:
            if self.cancelled:
                raise Cancelled()
            cid = self.next_call
            self.next_call += 1
            self.out.append({"type": "exec", "call_id": cid, "command": command, "timeout_s": timeout_s})
            self.mu.notify_all()
            got = self.mu.wait_for(lambda: cid in self.answers or self.cancelled, timeout=timeout_s + 300)
            if self.cancelled:
                raise Cancelled()
            code, out = self.answers.pop(cid) if got else (-1, "no answer from the harness")
        dt = time.time() - t0
        with self.mu:
            self.exec_s += dt
            self.exec_calls += 1
            self.trace.append({"t": round(t0 - self.t_start, 3), "dur_s": round(dt, 3), "command": command[:4000],
                               "exit_code": code, "output_bytes": len(out), "output_head": out[:2000]})
        return code, out

    def next_event(self, wait):
        with self.mu:
            self.mu.wait_for(lambda: self.out or self.state == "done", timeout=max(0, min(wait, 120)))
            if self.out:
                return self.out.popleft()
            if self.state == "done":
                return {"type": "done", "result": self.result_json()}
            return {"type": "idle"}

    def post_result(self, o):
        with self.mu:
            self.answers[int(o["call_id"])] = (int(o.get("exit_code", 0)), str(o.get("output", "")))
            self.mu.notify_all()

    def cancel(self):
        with self.mu:
            self.cancelled = True
            for c in list(self.conns):
                try:
                    c.sock.shutdown(2)
                except (OSError, AttributeError):
                    pass
            for t in self.tasks.values():
                t.done.set()
            self.mu.notify_all()

    # ---- the model ----
    def chat(self, messages, tools, is_lead, agent_no=0, task_key=None):
        o = self.options
        body = {"messages": messages, "max_tokens": o.get("max_tokens", 4000), "cache_prompt": True,
                "chat_template_kwargs": {"reasoning_effort": o.get("reasoning", "xhigh")}}
        if tools:
            body["tools"] = tools
        for k in ("temperature", "top_p", "top_k", "seed"):
            if k in o:
                body[k] = o[k]
        t0 = time.time()
        with self.mu:
            if self.cancelled:
                raise Cancelled()
        owner = {"kind": "agent", "name": self.id, "agent": agent_no, "task": task_key or ""}
        job = self.live.begin(owner, body) if self.live else None
        try:   # streamed, so that the live view sees the prompt progress and the text being written
            msg, finish, t, u = stream_chat(self.up, body, self.live, job, self.conns, self.mu)
        except (OSError, http.client.HTTPException, ValueError):
            if self.cancelled:
                raise Cancelled()
            raise
        if self.cancelled:
            raise Cancelled()
        if finish is None and not t:
            raise RuntimeError("llama-server: the stream ended without a reply")
        j = {"choices": [{"message": msg, "finish_reason": finish}]}
        with self.mu:
            self.llm_s += time.time() - t0
            gen = t.get("predicted_n", u.get("completion_tokens", 0))
            self.m["lead_generated" if is_lead else "worker_generated"] += gen
            if is_lead:
                self.m["lead_prompt_tokens"] += t.get("prompt_n", 0) + t.get("cache_n", 0)
                self.m["lead_cached_tokens"] += t.get("cache_n", 0)
            else:
                self.m["worker_prefill_tokens"] += t.get("prompt_n", 0)
                self.m["worker_cached_tokens"] += t.get("cache_n", 0)
            self.m["draft_tokens"] += t.get("draft_n", 0) or 0
            self.m["draft_accepted"] += t.get("draft_n_accepted", 0) or 0
            if j["choices"][0].get("finish_reason") == "length":
                self.m["cutoffs"] += 1
        return j["choices"][0]["message"], t.get("prompt_n", 0) + t.get("cache_n", 0)

    # ---- the session ----
    def start(self):
        self.state, self.t_start = "running", time.time()
        threading.Thread(target=self.main, daemon=True).start()

    def main(self):
        agents = self.options.get("agents", 1)
        lead = Agent(self, None, is_lead=True, can_spawn=agents != 1,
                     max_workers=(agents - 1) if agents > 1 else 3)
        try:
            lead.messages = [{"role": "system", "content": lead.system()},
                             {"role": "user", "content": self.options["instruction"]}]
            self.status, self.final_text = lead.run()
        except Cancelled:
            self.status = "cancelled"
        except Exception as e:  # the backend failed: report it like housho-serve does
            self.status, self.errors = f"error: {e}", self.errors + [str(e)]
        for t in list(self.tasks.values()):
            if t.agent:
                t.agent.stop = True
        with self.mu:
            self.state, self.t_end = "done", time.time()
            self.mu.notify_all()

    def result_json(self):
        wall = (self.t_end if self.state == "done" else time.time()) - self.t_start
        m = dict(self.m)
        m["generated_tokens"] = m["lead_generated"] + m["worker_generated"]
        return {"status": self.status, "final_text": self.final_text, "wall_s": round(wall, 3), **m,
                "draft_acceptance": round(m["draft_accepted"] / m["draft_tokens"], 3) if m["draft_tokens"] else None,
                "llm_s": round(self.llm_s, 3), "exec_s": round(self.exec_s, 3), "exec_calls": self.exec_calls,
                "errors": self.errors, "backend": "llama.cpp", "unsupported_options": self.unsupported}

    def info(self):
        with self.mu:
            j = {"id": self.id, "state": self.state, "trace": list(self.trace), "events": list(self.events)}
            if self.state != "queued":
                j["result"] = self.result_json()
            j["tasks"] = [{"id": t.key, "kind": t.kind, "state": t.state} for t in self.tasks.values()]
        return j


class Agent:
    def __init__(self, sess, task, is_lead, can_spawn=False, max_workers=0):
        self.s, self.task, self.is_lead = sess, task, is_lead
        self.can_spawn, self.max_workers = can_spawn, max_workers
        self.messages, self.notes, self.stop = [], "", False
        self.ws = sess.options.get("workspace", "/app")
        self.tools = BASE_TOOLS + (LEAD_TOOLS if can_spawn else [])
        self.budget = sess.options.get("context_budget", 48000)
        self.keep_recent = sess.options.get("keep_recent", self.budget // 4)
        self.last_calls = deque(maxlen=6)
        self.lead_tools_only = False     # a fork worker sees the lead's tool list but may not use the worker tools

    def system(self):
        return SYSTEM + (SPAWN_RULES if self.can_spawn else "")

    def path(self, p):
        p = p or "."
        return p if p.startswith("/") else self.ws.rstrip("/") + "/" + p

    # ---- tools (the remote forms of src/agent/agent.cpp's fs_* and shell) ----
    def sh(self, cmd, timeout):
        return self.s.relay(cmd, timeout)

    def t_read_file(self, a):
        p = self.path(a.get("path", ""))
        code, text = self.sh("test -f " + sh_quote(p) + " && head -c 4000000 -- " + sh_quote(p), 60)
        if code != 0:
            return "error: cannot open " + a.get("path", "")
        off, lim = max(1, int(a.get("offset") or 1)), max(1, int(a.get("limit") or 400))
        lines = text.split("\n")
        if lines and lines[-1] == "":
            lines.pop()
        out = "".join(l + "\n" for l in lines[off - 1:off - 1 + lim])
        if len(lines) >= off + lim:
            out += f"[{len(lines) - off - lim + 1} more lines]\n"
        return out or "(empty file)"

    def write(self, p, content):
        q = sh_quote(p)
        if self.sh('mkdir -p "$(dirname ' + q + ')" && : > ' + q, 60)[0] != 0:
            return False
        e = b64(content)
        for at in range(0, len(e), 60000):
            if self.sh("printf %s " + sh_quote(e[at:at + 60000]) + " | base64 -d >> " + q, 60)[0] != 0:
                return False
        return True

    def t_write_file(self, a):
        c = a.get("content", "")
        if not self.write(self.path(a.get("path", "")), c if not c or c.endswith("\n") else c + "\n"):
            return "error: cannot write " + a.get("path", "")
        return f"wrote {a.get('path', '')} ({len(c.encode())} bytes)"

    def t_edit_file(self, a):
        p = self.path(a.get("path", ""))
        code, s = self.sh("test -f " + sh_quote(p) + " && head -c 4000000 -- " + sh_quote(p), 60)
        if code != 0:
            return "error: cannot open " + a.get("path", "")
        o = a.get("old_text", "")
        at = s.find(o) if o else -1
        if at < 0:
            return "error: old_text not found in " + a.get("path", "")
        if s.find(o, at + 1) >= 0:
            return "error: old_text occurs more than once; include more context"
        if not self.write(p, s[:at] + a.get("new_text", "") + s[at + len(o):]):
            return "error: cannot write " + a.get("path", "")
        return "edited " + a.get("path", "")

    def t_delete_file(self, a):
        p = self.path(a.get("path", ""))
        ok = self.sh("test -f " + sh_quote(p) + " && rm -f -- " + sh_quote(p), 60)[0] == 0
        return ("deleted " if ok else "error: cannot delete ") + a.get("path", "")

    def t_list_dir(self, a):
        p = self.path(a.get("path") or ".")
        code, out = self.sh("cd " + sh_quote(p) + " && find . \\( -name .git -o -name __pycache__ -o -name node_modules -o -name "
                            ".pytest_cache \\) -prune -o -type f -print 2>/dev/null | head -n 300 | sed 's|^\\./||' | sort", 60)
        if code != 0:
            return "error: cannot list " + p
        return out or "(no files)"

    def t_run(self, a):
        to = int(a.get("timeout") or self.s.options.get("run_timeout_s", 120))
        code, out = self.sh("cd " + sh_quote(self.ws) + " && " + a.get("command", ""), to)
        return f"exit status {code}\n{out}"

    def t_run_background(self, a):
        log = f"/tmp/housho-bg-{uuid.uuid4().hex[:8]}.log"
        code, out = self.sh("cd " + sh_quote(self.ws) + " && nohup bash -lc " + sh_quote(a.get("command", "")) + " > " + log +
                            " 2>&1 < /dev/null & echo $!", 30)
        return f"started, pid {out.strip()}, output in {log}" if code == 0 else "error: " + out

    def t_set_notes(self, a):
        self.notes = a.get("text", "")
        return "notes saved"

    # ---- workers ----
    def start_task(self, kind, a, call_msg):
        s = self.s
        with s.mu:
            if s.live_workers >= self.max_workers:
                return f"error: {self.max_workers} workers are running already; join or yield first"
            s.task_seq += 1
            key = f"t{s.task_seq}"
            t = Task(key, a.get("do", ""), kind)
            s.tasks[key] = t
            s.live_workers += 1
            s.m["tasks"] += 1
            s.m["forks" if kind == "fork" else "spawns"] += 1
            s.m["workers_peak"] = max(s.m["workers_peak"], s.live_workers)
        w = Agent(s, t, is_lead=False)
        if kind == "fork":
            # the same tool list as the lead: tools are part of the system turn, so another list would end the shared prefix
            w.tools, w.lead_tools_only = self.tools, True
        notes = f"\n\nNotes of your lead:\n{self.notes}" if self.notes else ""
        files = f" You own these files: {a['files']}." if a.get("files") else ""
        if kind == "fork":
            # the lead's messages up to and including this call: llama-server shares that prefix with the lead's slot
            w.messages = list(self.messages) + [call_msg(f"[You are now worker `{key}`, a copy of the agent above with the "
                                                         f"same knowledge. Do only this part of the job: {t.do}.{files} When it "
                                                         f"is done, reply with a short report and no tool call.]{notes}")]
            w.inherited = True
        else:
            w.messages = [{"role": "system", "content": w.system()},
                          {"role": "user", "content": f"You are a worker on one task of a larger job.\n\nTask {key}: {t.do}{files}{notes}"}]
            w.inherited = False
        t.agent = w

        def body():
            try:
                status, text = w.run()
                t.state, t.result = ("done" if status == "done" else status), text
            except Cancelled:
                t.state, t.result = "cancelled", ""
            except Exception as e:
                t.state, t.result = f"error: {e}", ""
            with s.mu:
                s.live_workers -= 1
                s.m["tasks_done" if t.state == "done" else "tasks_failed"] += 1
                s.mu.notify_all()
            t.done.set()
        threading.Thread(target=body, daemon=True).start()
        return f"started task {key} ({kind})"

    def collect(self, keys):
        out = []
        for k in keys:
            t = self.s.tasks[k]
            t.reported = True
            out.append(f"task {k} {t.state}:\n{t.result or '(no report)'}")
        return "\n\n".join(out)

    def t_join(self, a):
        keys = [a["id"]] if a.get("id") else [k for k, t in self.s.tasks.items() if not getattr(t, "reported", False)]
        if not keys:
            return "no tasks"
        for k in keys:
            if k not in self.s.tasks:
                return "error: no task " + k
            self.s.tasks[k].done.wait()
            if self.s.cancelled:
                raise Cancelled()
        return self.collect(keys)

    def t_yield(self, a):
        pending = [t for t in self.s.tasks.values() if not getattr(t, "reported", False)]
        if not pending:
            return "nothing to wait for"
        with self.s.mu:
            self.s.mu.wait_for(lambda: self.s.cancelled or any(t.done.is_set() for t in pending))
        if self.s.cancelled:
            raise Cancelled()
        return self.collect([t.key for t in pending if t.done.is_set()])

    def t_cancel(self, a):
        t = self.s.tasks.get(a.get("id", ""))
        if not t:
            return "error: no task " + a.get("id", "")
        if t.agent:
            t.agent.stop = True
        return f"task {t.key} will stop at its next turn"

    # ---- context ----
    def compact(self):
        """Replace old tool outputs by stubs until the estimate is under the budget; the newest keep_recent tokens stay."""
        tool_idx = [i for i, m in enumerate(self.messages) if m["role"] == "tool"]
        recent, keep = 0, set()
        for i in reversed(tool_idx):
            recent += len(self.messages[i]["content"]) / CHARS_PER_TOKEN
            if recent > self.keep_recent:
                break
            keep.add(i)
        changed = 0
        for i in tool_idx:
            m = self.messages[i]
            if i not in keep and not m["content"].startswith("[output removed"):
                m["content"] = f"[output removed to save context ({len(m['content'])} chars); run the tool again if you need it]"
                changed += 1
        if changed and self.notes:
            self.messages.append({"role": "user", "content": "[Context was compacted. Your notes:]\n" + self.notes})
        if changed:
            with self.s.mu:
                self.s.m["compactions"] += 1
                self.s.events.append({"t": round(time.time() - self.s.t_start, 3), "event": "compaction", "stubs": changed})

    def run(self):
        s = self.s
        fns = {"read_file": self.t_read_file, "write_file": self.t_write_file, "edit_file": self.t_edit_file,
               "delete_file": self.t_delete_file, "list_dir": self.t_list_dir, "run": self.t_run,
               "run_background": self.t_run_background, "set_notes": self.t_set_notes}
        if self.can_spawn:
            fns.update({"join": self.t_join, "yield": self.t_yield, "cancel": self.t_cancel})
        max_turns = s.options.get("max_turns", 500)
        token_budget = s.options.get("token_budget", 0)
        last_prompt = 0
        for turn in range(max_turns):
            if s.cancelled:
                raise Cancelled()
            if self.stop:
                return "cancelled", ""
            if token_budget and s.m["lead_generated"] + s.m["worker_generated"] >= token_budget:
                return "budget", ""
            if last_prompt > self.budget:
                self.compact()
            key = self.task.key if self.task else None
            msg, last_prompt = s.chat(self.messages, self.tools, self.is_lead,
                                      agent_no=int("".join(ch for ch in key if ch.isdigit()) or 0) if key else 0, task_key=key)
            if self.is_lead:
                with s.mu:
                    s.m["turns"] += 1
            calls = msg.get("tool_calls") or []
            am = {"role": "assistant", "content": msg.get("content") or ""}
            if msg.get("reasoning_content"):
                am["reasoning_content"] = msg["reasoning_content"]
            if calls:
                am["tool_calls"] = calls
            self.messages.append(am)
            if not calls:
                return "done", msg.get("content") or ""
            results = []
            for c in calls:
                name = c["function"]["name"]
                cid = c.get("id") or uuid.uuid4().hex[:8]
                with s.mu:
                    s.m["tool_calls"] += 1
                sig = name + c["function"].get("arguments", "")
                if sig in self.last_calls:
                    with s.mu:
                        s.m["repeat_calls"] += 1
                self.last_calls.append(sig)
                try:
                    a = json.loads(c["function"].get("arguments") or "{}")
                    if not isinstance(a, dict):
                        raise ValueError
                except ValueError:
                    results.append((cid, name, "error: the arguments are not a JSON object"))
                    continue
                if self.lead_tools_only and name in ("fork", "spawn", "join", "yield", "cancel"):
                    out = "error: a worker cannot start or wait for workers; do your part and report"
                elif name in ("fork", "spawn") and self.can_spawn:
                    out = self.start_task(name, a, lambda text, cid=cid, name=name: {"role": "tool", "tool_call_id": cid, "name": name, "content": text})
                elif name in fns:
                    out = fns[name](a)
                else:
                    out = "error: unknown tool " + name
                results.append((cid, name, out[:200000]))
            for cid, name, out in results:
                self.messages.append({"role": "tool", "tool_call_id": cid, "name": name, "content": out})
        return "max_turns", ""


class Sessions:
    """The table of agent sessions, used by housho_gate.py's handler."""

    def __init__(self, upstream, live=None):
        self.up, self.live, self.mu, self.all = upstream, live, threading.Lock(), {}

    def open(self, o):
        if not isinstance(o, dict) or not isinstance(o.get("instruction"), str):
            return 400, {"error": "body must be JSON with an instruction"}
        s = AgentSession(o, self.up, self.live)
        with self.mu:
            self.all[s.id] = s
        s.start()
        return 200, {"id": s.id}

    def get(self, sid):
        with self.mu:
            return self.all.get(sid)

    def forget(self, sid):
        with self.mu:
            s = self.all.pop(sid, None)
        if s:
            s.cancel()
        return s

    def stats(self):
        with self.mu:
            ss = list(self.all.values())
        return {"agent_sessions": len(ss), "agent_sessions_running": sum(s.state == "running" for s in ss)}
