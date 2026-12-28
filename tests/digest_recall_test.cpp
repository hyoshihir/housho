// Recall of planted facts across compactions under the three layouts of the recent-turn digest
// (AgentConfig::digest_layout: "" present, "append", "external"), on the scripted engine, CPU only.
//     digest_recall_test <model.gguf>
//
// A tool result carries two made-up facts: NEAR in its first line, FAR in the middle of 3,000 characters of filler.
// The session then runs padding steps through several compactions. The script sees the whole evaluated context at
// every turn, so the test records mechanically what is in view, and the compaction events give what was reused:
//   present   before a compaction both facts are in view; in the digest window NEAR is in view and FAR is not (the
//             digest keeps 1,500 characters of a result, head and tail); later neither
//   append    the entry of the planted step is the same text as in the present layout (identity); it stays in view
//             until the stream starts again; a compaction that appends reuses everything up to the end of the
//             previous stream (reused rows = system + previous stable part)
//   external  after a compaction neither fact is in view, the log line with the step's #address is; reused rows as
//             for append
//   all       mem_read with that #address brings the result back byte-equal; the fetch is counted (calls, characters)
#include "housho/agent.h"
#include "housho/engine.h"
#include "housho/engine_mock.h"

#include <sys/wait.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>

using namespace housho;
namespace fs = std::filesystem;

static int g_fail = 0;
static void check(bool ok, const std::string & what) {
    std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok) g_fail++;
}
static int count(const std::string & s, const std::string & sub) {
    int n = 0;
    for (size_t p = s.find(sub); p != std::string::npos; p = s.find(sub, p + sub.size())) n++;
    return n;
}
static bool has(const std::string & s, const std::string & sub) { return s.find(sub) != std::string::npos; }

int main(int argc, char ** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: %s <model.gguf>\n", argv[0]); return 2; }
    setenv("HOUSHO_CHAT_DATE", "2026-12-24", 1);
    char tmpl[] = "/tmp/housho_outref_XXXXXX";
    const std::string base = mkdtemp(tmpl) ? std::string(tmpl) : std::string("./housho_outref");
    EngineConfig ec;
    ec.model_path = argv[1];
    ec.kv_unified = false;
    ec.n_seq_max = 8;
    ec.n_ctx = 8 * 32768;
    bool muse = false;
    {
        Engine probe(ec);
        muse = probe.tokenize("<|start|>").size() == 1 && probe.tokenize("<|im_start|>").size() != 1;
    }
    const std::string A = muse ? "<|eot|><|start|>assistant" : "<|im_start|>assistant";
    const std::string E = muse ? "<|eot|>" : "<|im_end|>";
    auto call = [muse](const std::string & name, std::initializer_list<std::pair<const char *, std::string>> args) {
        std::string s;
        if (muse) {
            s = " to=" + name + "<|message|><atem:function_calls>\n<atem:invoke name=\"" + name + "\">\n";
            for (const auto & a : args) s += std::string("<atem:parameter name=\"") + a.first + "\">" + a.second + "</atem:parameter>\n";
            return s + "</atem:invoke>\n</atem:function_calls>";
        }
        s = "<tool_call>\n<function=" + name + ">\n";
        for (const auto & a : args) s += std::string("<parameter=") + a.first + ">\n" + a.second + "\n</parameter>\n";
        return s + "</function>\n</tool_call>";
    };
    auto say = [muse, E](const std::string & text, const std::string & c) {
        mock::Reply r;
        r.end = E;
        if (muse) r.text = c.empty() ? " to=user<|message|>" + text : c;
        else r.text = "ok\n</think>\n\n" + text + (c.empty() ? "" : "\n\n" + c);
        return r;
    };
    const std::string NEAR = "NEAR-FACT-7f3a91c2", FAR = "FAR-FACT-d41e8b06";
    std::string plant = NEAR + " port=48211\n";
    for (int i = 1; i <= 30; ++i) plant += "filler line " + std::to_string(i) + " of the planted result, nothing to see\n";
    plant += FAR + " key=zx81-qq\n";
    for (int i = 31; i <= 60; ++i) plant += "filler line " + std::to_string(i) + " of the planted result, nothing to see\n";
    const int PLANT_TURN = 10, LAST_PAD = 62;
    struct Seen { int turn; bool compacted, near, far, logline; };
    struct Comp { long reused, n_sys, n_stable, n_volatile; bool restarted; };
    struct Obs { std::vector<Seen> seen; std::vector<Comp> comps; std::string addr, entry, restored, last_comp_prompt; int read_turn = 0; AgentResult res; };
    auto num = [](const std::string & m, const std::string & key) {
        const size_t p = m.find("\"" + key + "\":");
        return p == std::string::npos ? -1L : atol(m.c_str() + p + key.size() + 3);
    };
    auto run_layout = [&](const std::string & layout, int wm = 2048) {
        Obs o;
        const std::string dir = base + "/recall_" + (layout.empty() ? "present" : layout) + std::to_string(wm);
        fs::create_directories(dir + "/work");
        { std::ofstream f(dir + "/work/plant.txt"); f << plant; }
        { std::ofstream f(dir + "/work/state.txt"); f << "value=1\n"; }
        { std::ofstream f(dir + "/work/pad.txt"); for (int i = 0; i < 30; ++i) f << "padding padding padding padding padding " << i << "\n"; }
        int turn = 0;
        AgentConfig cfg;
        cfg.can_spawn = false;
        cfg.context_budget = 30000;
        cfg.keep_recent = 12000;                                // digest cap 36,000 characters, as in the agent runs
        cfg.tool_output_chars = 6000;
        cfg.memory_tools = true;
        cfg.stable_prefix = true;
        cfg.digest_layout = layout;
        cfg.wm_budget = wm;
        cfg.stall_turns = 12;                                   // a compaction every 12 turns (the padding steps change no file), as most recorded ones
        cfg.max_turns = 200;
        Engine eng(ec);
        SchedConfig sc;
        sc.defrag_after = 0;
        sc.deterministic = true;
        Scheduler sched(eng, sc);
        MemoryStore mem(dir + "/memory");
        RuntimeConfig rc;
        rc.workspace = dir + "/work";
        rc.remote_exec = [&](const std::string & command, int) {  // the task environment: bash in the workspace
            std::string out;
            const std::string cmd = "cd '" + dir + "/work' && ( " + command + " ) 2>&1";
            FILE * f = popen(cmd.c_str(), "r");
            if (!f) return std::make_pair(127, std::string("popen failed"));
            char buf[4096];
            size_t n;
            while ((n = fread(buf, 1, sizeof buf, f)) > 0) out.append(buf, n);
            const int st = pclose(f);
            return std::make_pair(WIFEXITED(st) ? WEXITSTATUS(st) : 1, out);
        };
        rc.on_event = [&](AgentId, int, const char * event, const std::string & m) {
            if (std::string(event) == "compaction") o.comps.push_back({num(m, "reused"), num(m, "n_sys"), num(m, "n_stable"), num(m, "n_volatile"), has(m, "\"log_restarted\":true")});
        };
        mock::set_script([&](const std::string & p) {
            ++turn;
            const bool comp = has(p, "[Your context was compacted");
            if (getenv("RECALL_DEBUG") && comp && turn < 40) { const size_t q = p.find("plant.txt"); std::fprintf(stderr, "--- turn %d: %s\n", turn, q == std::string::npos ? "(no plant.txt)" : p.substr(q > 200 ? q - 200 : 0, 500).c_str()); }
            const size_t lg = p.find("cat plant.txt -> ");               // the step's line in the activity log, with its #address
            o.seen.push_back({turn, comp, has(p, NEAR), has(p, FAR), comp && lg != std::string::npos});
            if (comp && o.addr.empty() && lg != std::string::npos) {
                const size_t h = p.find("(#", lg), nl = p.find('\n', lg);
                if (h != std::string::npos && h < nl) o.addr = p.substr(h + 2, p.find(')', h) - h - 2);
            }
            if (comp && o.entry.empty() && !o.addr.empty()) {            // the step's digest entry, as shown
                const size_t e = p.find("#" + o.addr + "    result: ");
                if (e != std::string::npos) o.entry = p.substr(e, p.find("\n#", e) - e);
            }
            if (o.read_turn && turn == o.read_turn + 1) { o.restored = p; return say("done", ""); }
            if (comp) o.last_comp_prompt = p;
            if (turn == PLANT_TURN) return say("", call("run", {{"command", "cat plant.txt"}}));
            if (turn == 5 || turn == 41) return say("", call("run", {{"command", "cat state.txt"}}));           // the same step before and after the value changed
            if (turn == 40) return say("", call("run", {{"command", "echo value=2 > state.txt"}}));
            if (turn == 20 && layout == "hybrid") return say("", call("mem_event", {{"type", "rejected"}, {"text", "the port is 9999: ruled out, plant.txt says 48211"}}));
            if (turn <= LAST_PAD) return say("", call("run", {{"command", "echo pad_step_" + std::to_string(turn) + "; cat pad.txt"}}));
            if (!o.addr.empty() && !o.read_turn) { o.read_turn = turn; return say("", call("mem_read", {{"addr", o.addr}})); }
            return say("done", "");
        });
        Runtime rt(sched, mem, rc);
        const AgentId a = rt.spawn(0, "Run the steps.", cfg);
        o.res = rt.join(a);
        return o;
    };
    struct Sum { int first_comp = 0, both_before = 0, near_only = 0, neither = 0, far_after = 0, log_after = 0, after = 0; };
    auto sum = [&](const Obs & o) {
        Sum s;
        for (const Seen & x : o.seen) {
            if (x.turn > LAST_PAD) break;
            if (x.compacted && !s.first_comp) s.first_comp = x.turn;
            if (x.turn > PLANT_TURN && !s.first_comp && x.near && x.far) s.both_before++;
            if (!s.first_comp) continue;
            s.after++;
            s.near_only += x.near && !x.far; s.neither += !x.near && !x.far; s.far_after += x.far; s.log_after += x.logline;
        }
        return s;
    };
    auto reuse_ok = [](const Obs & o, int * appended) {                   // a compaction that did not restart reuses system + the previous stable part
        bool ok = true;
        *appended = 0;
        for (size_t k = 1; k < o.comps.size(); ++k) {
            if (o.comps[k].restarted) continue;
            (*appended)++;
            ok = ok && o.comps[k].reused == o.comps[k - 1].n_sys + o.comps[k - 1].n_stable;
        }
        return ok;
    };
    const Obs LA = run_layout(""), LB = run_layout("append"), LX = run_layout("external");
    const Sum a = sum(LA), b = sum(LB), x = sum(LX);
    int app_a = 0, app_b = 0, app_x = 0;
    const bool ra = reuse_ok(LA, &app_a), rb = reuse_ok(LB, &app_b), rx = reuse_ok(LX, &app_x);
    for (const auto & r : {std::make_pair(std::string("present "), std::make_pair(&LA, &a)), std::make_pair(std::string("append  "), std::make_pair(&LB, &b)), std::make_pair(std::string("external"), std::make_pair(&LX, &x))}) {
        const Obs & o = *r.second.first; const Sum & s = *r.second.second;
        long ev = o.res.compact_evaluated, ru = o.res.compact_reused;
        std::printf("  %s: turns %d, compactions %d (restarts %d), rows evaluated again %ld, reused %ld; after the first compaction (%d turns): NEAR only %d, neither %d, FAR %d; "
                    "memory-tool calls %d, characters brought back %ld\n", r.first.c_str(), o.res.turns, o.res.compactions, o.res.digest_restarts, ev, ru, s.after, s.near_only, s.neither, s.far_after,
                    o.res.mem_calls, o.res.mem_chars);
    }
    check(LA.res.compactions >= 3 && a.first_comp > PLANT_TURN, "present: at least 3 compactions after the fact was planted");
    check(a.both_before >= 1, "present: before a compaction both facts are in view");
    check(a.near_only >= 1 && a.far_after == 0, "present: in the digest window NEAR is in view, what the 1,500-character cut leaves out (FAR) is not");
    check(a.neither >= 1 && LA.read_turn > 0 && !LA.seen[LA.read_turn - 1].near, "present: after later compactions neither fact is in view");
    check(!LA.entry.empty() && LA.entry == LB.entry, "append: the planted step's entry is the same text as in the present layout (" + std::to_string(LA.entry.size()) + " characters)");
    check(b.near_only >= a.near_only && b.far_after == 0, "append: the entry stays in view at least as long as in the present layout (" + std::to_string(b.near_only) + " against " + std::to_string(a.near_only) + " turns); the cut is the same");
    check(rb && app_b >= 1, "append: " + std::to_string(app_b) + " compaction(s) appended; each reused system + the whole previous stable part");
    check(LB.res.digest_restarts >= 1 && LB.res.compact_evaluated < LA.res.compact_evaluated, "append: fewer rows evaluated again than the present layout (" + std::to_string(LB.res.compact_evaluated) + " against " + std::to_string(LA.res.compact_evaluated) + ")");
    check(x.near_only == 0 && x.far_after == 0 && x.neither == x.after, "external: after a compaction neither fact is in view");
    check(x.log_after >= 1 && !LX.addr.empty(), "external: the activity log shows the step with its #address");
    check(rx && app_x >= 1 && LX.res.compact_evaluated < LB.res.compact_evaluated, "external: reuse up to the end of the stable part; fewest rows evaluated again (" + std::to_string(LX.res.compact_evaluated) + ")");
    check(ra, "present: reuse up to the end of the stable part at every compaction after the first");
    for (const auto & r : {std::make_pair(std::string("present"), &LA), std::make_pair(std::string("append"), &LB), std::make_pair(std::string("external"), &LX)})
        check(r.second->read_turn > 0 && has(r.second->restored, plant) && r.second->res.mem_calls >= 1 && r.second->res.mem_chars >= (long) plant.size(),
              r.first + ": mem_read brings the planted result back byte-equal (" + std::to_string(plant.size()) + " characters); 1 fetch counted, " + std::to_string(r.second->res.mem_chars) + " characters");
    {   // ---- hybrid: bounded working memory last, typed append-only index, full records in the store
        const Obs H = run_layout("hybrid", 2048), H5 = run_layout("hybrid", 512);
        const Sum h = sum(H);
        int app_h = 0;
        const bool rh = reuse_ok(H, &app_h);
        const std::string & P = H.last_comp_prompt;
        long vmax = 0, vmax5 = 0;
        for (const Comp & c : H.comps) vmax = std::max(vmax, c.n_volatile);
        for (const Comp & c : H5.comps) vmax5 = std::max(vmax5, c.n_volatile);
        std::printf("  hybrid  : turns %d, compactions %d, rows evaluated again %ld (working memory 512: %ld), reused %ld; index lines %d, corrections %d, agent events %d; "
                    "largest rewritten part %ld tokens at 2048, %ld at 512; memory-tool calls %d, characters brought back %ld\n", H.res.turns, H.res.compactions, H.res.compact_evaluated,
                    H5.res.compact_evaluated, H.res.compact_reused, H.res.index_lines, H.res.index_corrections, H.res.index_events, vmax, vmax5, H.res.mem_calls, H.res.mem_chars);
        check(H.res.compactions >= 3 && rh && app_h == H.res.compactions - 1 && H.res.digest_restarts == 0, "hybrid: every compaction after the first reuses system + the whole index (the index only grows; nothing before the working memory is evaluated again)");
        check(has(P, "- [tried] run cat plant.txt -> ok: " + NEAR) && !has(P, FAR), "hybrid: the index line of the planted step carries its #address and first output line; the middle of the result is not in view");
        const size_t l1 = P.find("- [tried] run cat state.txt -> ok: value=1 (#"), l2 = P.find("- [correction of #");
        const std::string old_addr = l1 == std::string::npos ? "?" : P.substr(l1 + 45, P.find(')', l1 + 45) - l1 - 45);
        check(l1 != std::string::npos && l2 != std::string::npos && l2 > l1 && has(P, "- [correction of #" + old_addr + "] run cat state.txt -> ok: value=2 (#"),
              "hybrid: the changed outcome of a repeated step is a new line naming the record it supersedes (#" + old_addr + "); the old line is still there, unedited");
        check(has(P, "- [rejected] the port is 9999: ruled out, plant.txt says 48211 (#") && H.res.index_events == 1, "hybrid: a hypothesis the agent ruled out is in the index as its own typed line with an #address");
        check(H.read_turn > 0 && has(H.restored, plant), "hybrid: mem_read brings the planted result back byte-equal");
        check(vmax5 < vmax && vmax5 <= 512 + 700 && vmax <= 2048 + 700 && H5.res.compact_evaluated < H.res.compact_evaluated,
              "hybrid: the rewritten part follows the working-memory budget (" + std::to_string(vmax5) + " tokens at 512, " + std::to_string(vmax) + " at 2048; fixed text about 600)");
        check(H.res.compact_evaluated < LA.res.compact_evaluated && h.far_after == 0, "hybrid: fewer rows evaluated again than the present layout (" + std::to_string(H.res.compact_evaluated) + " against " + std::to_string(LA.res.compact_evaluated) + ")");
    }
    std::printf("DIGEST_RECALL_TEST %s\n", g_fail ? "FAILED" : "ALL PASS");
    return g_fail ? 1 : 0;
}
