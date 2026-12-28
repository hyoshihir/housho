// Replay of recorded turns through the information-gain progress detector (include/housho/progress.h): the same code
// the agent runtime uses, fed from files. No model, no GPU.
//   progress_replay [--window N] [--min-points X] [--diminish | --no-diminish] [--latch X] < turns.jsonl > verdicts.jsonl
// Input, one turn per line: {"session": "id", "turn": n, "prose": "...", "reset": false, "tools": [{"tool": "run" |
// "read_file" | "write_file" | "edit_file" | other, "path", "offset", "limit", "command", "env", "exit", "state":
// "done" | "running" | "stopped" | "timeout", "dur_s", "output", "output_bytes", "content", "old_content", "refused"}]}
// "limit_s" on a run call instead of "state": the state is derived as the runtime derives it (ProgressDetector::run_state).
// A new "session" value starts a new detector; "reset": true calls reset_window() before the turn (an intervention).
// Output, one line per turn: {"session": id, <TurnVerdict::json() fields>}.
#include "housho/progress.h"

#include <nlohmann/json.hpp>

#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <string>

using namespace housho;
using json = nlohmann::json;

int main(int argc, char ** argv) {
    ProgressConfig cfg;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--window") && i + 1 < argc) cfg.window = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--min-points") && i + 1 < argc) cfg.min_points = std::atof(argv[++i]);
        else if (!std::strcmp(argv[i], "--no-diminish")) cfg.diminish = false;
        else if (!std::strcmp(argv[i], "--diminish")) cfg.diminish = true;
        else if (!std::strcmp(argv[i], "--latch") && i + 1 < argc) cfg.latch_points = std::atof(argv[++i]);
        else { std::cerr << "unknown argument " << argv[i] << "\n"; return 2; }
    }
    std::unique_ptr<ProgressDetector> d;
    std::string cur, line;
    bool have = false;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        const json j = json::parse(line, nullptr, false);
        if (j.is_discarded()) continue;
        const std::string ses = j.value("session", "");
        if (!have || ses != cur) d = std::make_unique<ProgressDetector>(cfg), cur = ses, have = true;
        if (j.value("reset", false)) d->reset_window();
        TurnObs t;
        t.turn = j.value("turn", 0);
        t.prose = j.value("prose", "");
        if (j.contains("tools")) for (const json & c : j["tools"]) {
            ToolObs o;
            o.tool = c.value("tool", "run"); o.path = c.value("path", ""); o.offset = c.value("offset", 0L); o.limit = c.value("limit", -1L);
            o.command = c.value("command", ""); o.env = c.value("env", (uint64_t) 0); o.exit = c.value("exit", 0); o.dur_s = c.value("dur_s", 0.0);
            o.output = c.value("output", ""); o.output_bytes = c.value("output_bytes", -1L); o.content = c.value("content", ""); o.old_content = c.value("old_content", "");
            o.refused = c.value("refused", false);
            const std::string st = c.value("state", "done");
            o.state = st == "running" ? ToolState::Running : st == "stopped" ? ToolState::Stopped : st == "timeout" ? ToolState::TimedOut : ToolState::Done;
            if (c.contains("limit_s") && o.tool == "run") o.state = ProgressDetector::run_state(o.command, o.exit, o.dur_s, c.value("limit_s", 120.0));   // as the runtime does
            t.tools.push_back(std::move(o));
        }
        const std::string v = d->observe(t).json();
        std::cout << "{\"session\":" << json(ses).dump() << "," << v.substr(1) << "\n";
    }
    return 0;
}
