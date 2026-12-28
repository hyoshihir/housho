// Recall of planted facts across compactions (present representation of the recent-turn digest, "A"), on the scripted
// engine, CPU only.     digest_recall_test <model.gguf>
//
// A tool result carries two made-up facts: NEAR in its first line, FAR in the middle of 3,000 characters of filler. The session
// then runs padding steps through several compactions. The script sees the whole evaluated context at every turn, so
// the test records mechanically what is in view:
//   1. before a compaction both facts are in view
//   2. after the first compaction that still holds the step in its digest window, NEAR is in view and FAR is not
//      (the digest keeps 1,500 characters of a result, its head and its tail): an omission the agent cannot see
//      without fetching
//   3. after later compactions neither is in view (the window moved on)
//   4. mem_read with the #address shown in the digest brings the result back byte-equal (both facts, every filler
//      character), also after the step left the digest
// The exact restore path (4) is what every other layout of the digest (append-only, differential, checkpoint + log,
// external) relies on as well.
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
    const std::string dir = base + "/recall";
    fs::create_directories(dir + "/work");
    { std::ofstream f(dir + "/work/plant.txt"); f << plant; }
    { std::ofstream f(dir + "/work/pad.txt"); for (int i = 0; i < 30; ++i) f << "padding padding padding padding padding " << i << "\n"; }
    const int PLANT_TURN = 26, LAST_PAD = 110;
    struct Seen { int turn; bool compacted, near, far; };
    std::vector<Seen> seen;
    std::string addr, restored_prompt;
    int turn = 0, read_turn = 0;
    AgentConfig cfg;
    cfg.can_spawn = false;
    cfg.context_budget = 12000;
    cfg.keep_recent = 2500;
    cfg.tool_output_chars = 6000;
    cfg.memory_tools = true;
    cfg.stall_turns = 0;
    cfg.max_turns = 200;
    AgentResult res;
    {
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
        mock::set_script([&](const std::string & p) {
            ++turn;
            const bool comp = has(p, "[Your context was compacted");
            seen.push_back({turn, comp, has(p, NEAR), has(p, FAR)});
            if (getenv("RECALL_DEBUG") && (turn == 14 || turn == 40)) std::fprintf(stderr, "--- turn %d, %zu chars, tail:\n%s\n", turn, p.size(), p.substr(p.size() > 1200 ? p.size() - 1200 : 0).c_str());
            if (addr.empty() && comp) {                          // the #address the digest shows for the planted result
                const size_t at = p.find("result: exit status 0\n" + NEAR);
                const size_t at2 = at == std::string::npos ? p.find(NEAR) : at;
                if (at2 != std::string::npos) {
                    const size_t h = p.rfind('#', at2);
                    if (h != std::string::npos && at2 - h < 40) addr = p.substr(h + 1, p.find(' ', h) - h - 1);
                }
            }
            if (read_turn && turn == read_turn + 1) { restored_prompt = p; return say("done", ""); }
            if (turn == PLANT_TURN) return say("", call("run", {{"command", "cat plant.txt"}}));
            if (turn <= LAST_PAD) return say("", call("run", {{"command", "echo pad_step_" + std::to_string(turn) + "; cat pad.txt"}}));
            if (!addr.empty() && !read_turn) { read_turn = turn; return say("", call("mem_read", {{"addr", addr}})); }
            return say("done", "");
        });
        Runtime rt(sched, mem, rc);
        const AgentId a = rt.spawn(0, "Run the steps.", cfg);
        res = rt.join(a);
    }
    int first_comp = 0, comps = 0, near_only = 0, neither = 0, both_before = 0, far_after = 0;
    bool prev = false;
    for (const Seen & s : seen) {
        if (s.turn > LAST_PAD) break;
        if (s.compacted && !first_comp) first_comp = s.turn;
        if (s.turn > PLANT_TURN && !first_comp && s.near && s.far) both_before++;
        if (first_comp && s.near && !s.far) near_only++;
        if (first_comp && !s.near && !s.far) neither++;
        if (first_comp && s.far) far_after++;
        (void) prev;
    }
    comps = res.compactions;
    std::printf("recall across compactions: %d turns, %d compactions (first seen at turn %d), planted at turn %d, address #%s\n", res.turns, comps, first_comp, PLANT_TURN, addr.c_str());
    std::printf("  turns with both facts in view before the first compaction %d; after it: NEAR only %d, neither %d, FAR in view %d\n", both_before, near_only, neither, far_after);
    check(comps >= 3 && first_comp > PLANT_TURN, "the session went through at least 3 compactions after the fact was planted");
    check(both_before >= 1, "1. before a compaction both facts are in view");
    check(near_only >= 1 && far_after == 0, "2. in the digest window the head of the result (NEAR) is in view, what the 1,500-character cut leaves out (FAR, in the middle) is not");
    check(neither >= 1 && !seen.empty() && read_turn > 0 && !seen[read_turn - 1].near, "3. after later compactions neither fact is in view");
    check(!addr.empty() && read_turn > 0, "the digest showed the #address of the planted result");
    check(has(restored_prompt, plant), "4. mem_read brings the planted result back byte-equal (" + std::to_string(plant.size()) + " characters, both facts)");
    std::printf("DIGEST_RECALL_TEST %s\n", g_fail ? "FAILED" : "ALL PASS");
    return g_fail ? 1 : 0;
}
