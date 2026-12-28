// Information-gain progress detection: see include/housho/progress.h.
#include "housho/progress.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <sstream>

namespace housho {

namespace {

std::string squeeze(const std::string & s) {                     // whitespace runs -> one space, trimmed
    std::string o;
    bool sp = false;
    for (char ch : s) {
        if (std::isspace((unsigned char) ch)) { sp = !o.empty(); continue; }
        if (sp) o += ' ', sp = false;
        o += ch;
    }
    return o;
}

// file content as far as a change of it matters: trailing blanks and blank lines do not
std::string normal_content(const std::string & s) {
    std::string o, line;
    std::istringstream in(s);
    while (std::getline(in, line)) {
        while (!line.empty() && std::isspace((unsigned char) line.back())) line.pop_back();
        if (!line.empty()) o += line, o += '\n';
    }
    return o;
}

std::string program_of(const std::string & cmd) {                // the first word that is not an assignment, cd or a wrapper
    std::istringstream in(cmd);
    std::string w;
    while (in >> w) {
        if (w.find('=') != std::string::npos && w[0] != '/' && w[0] != '.') continue;
        if (w == "cd" || w == "sudo" || w == "timeout" || w == "time" || w == "nice" || w == "env" || w == "&&" || w == ";") { if (w == "cd" || w == "timeout") in >> w; continue; }
        while (!w.empty() && (w.back() == ';' || w.back() == '&')) w.pop_back();
        const size_t sl = w.rfind('/');
        return sl == std::string::npos ? w : w.substr(sl + 1);
    }
    return "";
}

bool has_word(const std::string & s, const char * w) {
    const size_t n = std::char_traits<char>::length(w);
    for (size_t i = s.find(w); i != std::string::npos; i = s.find(w, i + 1)) {
        const bool l = i == 0 || !(std::isalnum((unsigned char) s[i - 1]) || s[i - 1] == '_' || s[i - 1] == '-' || s[i - 1] == '.' || s[i - 1] == '/');
        const bool r = i + n >= s.size() || !(std::isalnum((unsigned char) s[i + n]) || s[i + n] == '_');
        if (l && r) return true;
    }
    return false;
}

void json_num(std::string & o, const char * k, double v, bool first = false) {
    char b[64];
    if (v == (long) v) std::snprintf(b, sizeof b, "%s\"%s\":%ld", first ? "" : ",", k, (long) v);
    else std::snprintf(b, sizeof b, "%s\"%s\":%.3f", first ? "" : ",", k, v);
    o += b;
}

std::string gain_json(const Gain & g) {
    std::string o = "{";
    json_num(o, "calls", g.calls, true);
    json_num(o, "new_reads", g.new_reads); json_num(o, "rereads", g.rereads);
    json_num(o, "new_outputs", g.new_outputs); json_num(o, "changed_outputs", g.changed_outputs); json_num(o, "repeat_outputs", g.repeat_outputs);
    json_num(o, "legit_reruns", g.legit_reruns); json_num(o, "repeats_same_state", g.repeats_same_state); json_num(o, "diff_lines", g.diff_lines);
    json_num(o, "new_errors", g.new_errors); json_num(o, "errors_cleared", g.errors_cleared); json_num(o, "repeat_errors", g.repeat_errors);
    json_num(o, "outcome_first", g.outcome_first); json_num(o, "outcome_changed", g.outcome_changed); json_num(o, "outcome_repeated", g.outcome_repeated);
    json_num(o, "changes", g.changes); json_num(o, "void_changes", g.void_changes); json_num(o, "state_changes", g.state_changes);
    json_num(o, "experiments", g.experiments);
    json_num(o, "tool_running", g.tool_running); json_num(o, "tool_stopped", g.tool_stopped); json_num(o, "tool_timeouts", g.tool_timeouts);
    json_num(o, "tool_s", g.tool_s); json_num(o, "tool_stopped_s", g.tool_stopped_s); json_num(o, "points", g.points);
    return o + "}";
}

}  // namespace

void Gain::add(const Gain & o) {
    calls += o.calls; new_reads += o.new_reads; rereads += o.rereads; new_outputs += o.new_outputs; changed_outputs += o.changed_outputs;
    repeat_outputs += o.repeat_outputs; legit_reruns += o.legit_reruns; repeats_same_state += o.repeats_same_state; diff_lines += o.diff_lines;
    new_errors += o.new_errors; errors_cleared += o.errors_cleared; repeat_errors += o.repeat_errors; outcome_first += o.outcome_first;
    outcome_changed += o.outcome_changed; outcome_repeated += o.outcome_repeated; changes += o.changes; void_changes += o.void_changes;
    state_changes += o.state_changes; experiments += o.experiments; tool_running += o.tool_running; tool_stopped += o.tool_stopped;
    tool_timeouts += o.tool_timeouts; tool_s += o.tool_s; tool_stopped_s += o.tool_stopped_s; points += o.points;
}

const char * to_string(ProgressVerdict v) {
    switch (v) {
        case ProgressVerdict::Warmup: return "warmup";
        case ProgressVerdict::Progress: return "progress";
        case ProgressVerdict::Stall: return "stall";
        case ProgressVerdict::ToolStoppage: return "tool_stoppage";
    }
    return "";
}

std::string TurnVerdict::json() const {
    std::string o = "{";
    json_num(o, "turn", turn, true);
    o += std::string(",\"verdict\":\"") + to_string(verdict) + "\"";
    json_num(o, "turns_in_window", turns_in_window); json_num(o, "turns_since_gain", turns_since_gain);
    o += ",\"gain\":" + gain_json(gain) + ",\"window\":" + gain_json(window) + ",\"reasons\":[";
    for (size_t i = 0; i < reasons.size(); ++i) o += (i ? ",\"" : "\"") + reasons[i] + "\"";
    return o + "]}";
}

uint64_t ProgressDetector::hash(const std::string & s) {         // FNV-1a
    uint64_t h = 1469598103934665603ull;
    for (unsigned char c : s) h = (h ^ c) * 1099511628211ull;
    return h ? h : 1;
}

ToolState ProgressDetector::run_state(const std::string & command, int exit, double dur_s, double limit_s) {
    const size_t e = command.find_last_not_of(" \t\n;");
    const bool background = (e != std::string::npos && command[e] == '&' && (e == 0 || command[e - 1] != '&')) || command.find("nohup ") != std::string::npos ||
                            command.find(" & ") != std::string::npos;
    if ((exit == 124 || exit == 137) && dur_s >= 0.9 * limit_s) return ToolState::TimedOut;
    if (exit > 128) return ToolState::Stopped;
    if (background && exit == 0) return ToolState::Running;
    return ToolState::Done;
}

bool ProgressDetector::changes_state(const std::string & cmd) {
    if (command_class(cmd)[0] == 'b' || command_class(cmd)[0] == 'i') return true;
    for (const char * k : {"sed -i", "git apply", "git checkout", "git reset", "git stash"}) if (cmd.find(k) != std::string::npos) return true;
    for (const char * k : {"patch", "mv", "cp", "rm", "chmod", "chown", "ln", "touch", "mkdir", "tar", "unzip"}) {
        if (!has_word(cmd, k)) continue;
        if ((std::string(k) == "mkdir" || std::string(k) == "cp" || std::string(k) == "rm" || std::string(k) == "touch" || std::string(k) == "tar" || std::string(k) == "unzip") &&
            cmd.find("/tmp/") != std::string::npos && cmd.find("/app") == std::string::npos) continue;   // scratch only
        return true;
    }
    for (size_t i = cmd.find("tee "); i != std::string::npos; i = cmd.find("tee ", i + 1))
        if (cmd.compare(i + 4, 5, "/dev/") != 0 && cmd.compare(i + 4, 5, "/tmp/") != 0) return true;
    for (size_t i = cmd.find('>'); i != std::string::npos; i = cmd.find('>', i + 1)) {
        if (i > 0 && (std::isdigit((unsigned char) cmd[i - 1]) || cmd[i - 1] == '&' || cmd[i - 1] == '>' || cmd[i - 1] == '-' || cmd[i - 1] == '=')) continue;   // 2>, &>, >>, ->, =>
        size_t j = i + 1;
        if (j < cmd.size() && cmd[j] == '>') ++j;
        while (j < cmd.size() && (cmd[j] == ' ' || cmd[j] == '\'' || cmd[j] == '"')) ++j;
        if (j >= cmd.size() || cmd[j] == '&' || cmd[j] == '$' || cmd[j] == '(' || cmd[j] == '=' || std::isdigit((unsigned char) cmd[j])) continue;
        if (cmd.compare(j, 5, "/dev/") == 0 || cmd.compare(j, 5, "/tmp/") == 0) continue;
        return true;
    }
    return false;
}

const char * ProgressDetector::command_class(const std::string & cmd) {
    for (const char * k : {"pip install", "pip3 install", "apt-get install", "apt install", "npm install", "cargo install", "conda install", "gem install", "apk add"})
        if (cmd.find(k) != std::string::npos) return "install";
    for (const char * k : {"pytest", "ctest", "make check", "make test", "cargo test", "go test", "npm test", "unittest"}) if (cmd.find(k) != std::string::npos) return "test";
    for (const char * k : {"make", "gcc", "g++", "cc", "clang", "clang++", "rustc", "javac", "cmake", "ninja", "ocamlc", "ocamlopt"}) if (has_word(cmd, k)) return "build";
    for (const char * k : {"cargo build", "go build", "npm run build", "./configure"}) if (cmd.find(k) != std::string::npos) return "build";
    if (has_word(cmd, "test") || cmd.find("eval.py") != std::string::npos || cmd.find("run_tests") != std::string::npos) return "test";
    return "";
}

// The first line that names an error, with numbers and addresses removed (the same failure at another line or address
// is the same error). No such line and a non-zero exit: the first line.
uint64_t ProgressDetector::error_signature(const std::string & out, int exit) {
    static const char * const marks[] = {"error", "Error", "ERROR", "Traceback", "FAILED", "FAIL:", "fatal", "No such file", "not found", "cannot ", "denied",
                                         "Exception", "exception", "Segmentation fault", "undefined reference", "panic"};
    std::istringstream in(out);
    std::string line, first, hit;
    while (std::getline(in, line)) {
        if (first.empty() && !squeeze(line).empty() && line.rfind("exit status", 0) != 0) first = line;
        for (const char * m : marks) if (line.find(m) != std::string::npos) { hit = line; break; }
        if (!hit.empty()) break;
    }
    if (hit.empty()) {
        if (exit == 0) return 0;
        hit = first;
    }
    std::string n;
    for (size_t i = 0; i < hit.size(); ++i) {
        const unsigned char c = (unsigned char) hit[i];
        if (std::isdigit(c)) { if (n.empty() || n.back() != '#') n += '#'; continue; }
        n += (char) c;
    }
    return hash(squeeze(n) + "|" + (exit ? "x" : "0"));
}

ProgressDetector::ProgressDetector(const ProgressConfig & cfg) : cfg_(cfg) {}

void ProgressDetector::reset_window() {
    win_.clear();
    win_programs_.clear();
    since_gain_ = 0;
    latched_ = false, latch_acc_ = 0;
}

TurnVerdict ProgressDetector::observe(const TurnObs & t) {
    TurnVerdict v;
    v.turn = t.turn;
    Gain & g = v.gain;
    std::map<std::string, int> programs;                         // new outputs of each program in this turn
    auto earlier = [&](const std::string & prog) {
        int n = programs.count(prog) ? programs[prog] : 0;
        for (const auto & m : win_programs_) { auto it = m.find(prog); if (it != m.end()) n += it->second; }
        return n;
    };
    bool marker = false;
    for (const char * m : {"hypothes", "to confirm", "to verify", "to check whether", "to test whether", "expect", "if this ", "should "})
        if (t.prose.find(m) != std::string::npos) marker = true;

    for (const ToolObs & c : t.tools) {
        g.calls++;
        g.tool_s += c.dur_s;
        const bool timed_out = c.state == ToolState::TimedOut || (c.state == ToolState::Done && (c.exit == 124 || c.exit == 137 || c.exit == -1) && c.dur_s >= cfg_.timeout_s);
        if (c.state == ToolState::Running) { g.tool_running++; v.reasons.push_back("tool_running"); continue; }
        if (c.state == ToolState::Stopped || timed_out) {
            (timed_out ? g.tool_timeouts : g.tool_stopped)++;
            g.tool_stopped_s += c.dur_s;
            v.reasons.push_back(timed_out ? "tool_timeout" : "tool_stopped");
            continue;                                            // what a stopped call printed is not weighed
        }
        if (c.refused) { g.repeat_outputs++; v.reasons.push_back("refused"); continue; }
        const uint64_t oh = hash(c.output + "|" + std::to_string(c.output_bytes));

        if (c.tool == "write_file" || c.tool == "edit_file" || c.tool == "append_file") {
            bool fresh;
            if (c.tool == "write_file") {
                const uint64_t h = hash(normal_content(c.content));
                fresh = contents_[c.path].insert(h).second;      // content this file never had
                last_content_[c.path] = h;
            } else {
                const uint64_t ho = hash(normal_content(c.old_content)), hn = hash(normal_content(c.content));
                const std::string fw = c.path + ":" + std::to_string(ho) + ">" + std::to_string(hn), bw = c.path + ":" + std::to_string(hn) + ">" + std::to_string(ho);
                fresh = ho != hn && !edits_.count(fw) && !edits_.count(bw);   // not the same edit again, not an edit taken back
                edits_.insert(fw);
            }
            if (fresh) g.changes++, g.points += cfg_.w_change, epoch_++, v.reasons.push_back("change");
            else g.void_changes++, v.reasons.push_back("void_change");
            continue;
        }
        if (c.tool == "read_file") {
            const std::string key = c.path + ":" + std::to_string(c.offset) + ":" + std::to_string(c.limit);
            auto it = reads_.find(key);
            if (it == reads_.end() || it->second != oh) {
                const bool known = outputs_.count(oh) > 0;       // the same bytes under another range or path
                reads_[key] = oh;
                outputs_.insert(oh);
                if (known) g.rereads++, v.reasons.push_back("reread");
                else g.new_reads++, g.points += cfg_.w_read, v.reasons.push_back("new_read");
            } else {
                g.rereads++, v.reasons.push_back("reread");
            }
            contents_[c.path].insert(hash(normal_content(c.output)));   // content the file is known to have had
            continue;
        }
        if (c.tool == "run") {
            const std::string cmd = squeeze(c.command), prog = program_of(cmd);
            const char * cls = command_class(cmd);
            const uint64_t state = epoch_ * 1000003ull ^ c.env;  // the state before the call
            const uint64_t err = error_signature(c.output, c.exit);
            std::vector<uint64_t> lines;
            {
                std::istringstream in(c.output);
                std::string l;
                while (std::getline(in, l)) lines.push_back(hash(l));
                std::sort(lines.begin(), lines.end());
            }
            auto it = cmds_.find(cmd);
            const bool again = it != cmds_.end();
            const bool same_state = again && it->second.state == state, same_out = again && it->second.out == oh;
            if (again) {
                std::vector<uint64_t> d;
                std::set_symmetric_difference(lines.begin(), lines.end(), it->second.lines.begin(), it->second.lines.end(), std::back_inserter(d));
                g.diff_lines += (int) d.size();
                (same_state ? g.repeats_same_state : g.legit_reruns)++;
            }
            if (*cls) {                                          // build / install / test: the result is what counts
                if (!again) g.outcome_first++, g.points += cfg_.w_outcome_first, v.reasons.push_back(std::string(cls) + "_first");
                else if (it->second.exit != c.exit || it->second.err != err || (!same_out && !same_state)) g.outcome_changed++, g.points += cfg_.w_outcome_changed, v.reasons.push_back(std::string(cls) + "_changed");
                else g.outcome_repeated++, v.reasons.push_back(std::string(cls) + "_repeated");
            } else if (!again) {
                if (outputs_.insert(oh).second) {
                    g.new_outputs++;
                    g.points += cfg_.w_output / (cfg_.diminish ? 1.0 + earlier(prog) : 1.0);
                    programs[prog]++;
                    v.reasons.push_back("new_output");
                } else {
                    g.repeat_outputs++, v.reasons.push_back("known_output");
                }
            } else if (same_out) {
                g.repeat_outputs++, v.reasons.push_back(same_state ? "repeat" : "rerun_same_output");
            } else {
                g.changed_outputs++;
                const bool fresh = outputs_.insert(oh).second;
                // (a command whose output differs on the same state - a clock, a counter - gains less each time it does)
                g.points += !fresh ? 0.0 : same_state ? cfg_.w_changed_same_state / (1.0 + it->second.flaps) : cfg_.w_rerun;
                if (same_state) it->second.flaps++;
                v.reasons.push_back(same_state ? "changed_output_same_state" : "legit_rerun");
            }
            if (err) {
                if (errors_.insert(err).second) g.new_errors++, g.points += cfg_.w_error, v.reasons.push_back("new_error");
                else g.repeat_errors++, v.reasons.push_back("repeat_error");
            } else if (again && it->second.err) {
                g.errors_cleared++, g.points += cfg_.w_cleared, v.reasons.push_back("error_cleared");
            }
            if (marker) g.experiments++;
            CmdSeen & s = cmds_[cmd];
            s.out = oh, s.state = state, s.err = err, s.exit = c.exit, s.lines = std::move(lines);
            if (c.exit == 0 && changes_state(cmd) && !(again && same_state && same_out)) g.state_changes++, epoch_++;   // after the call the state is another
            continue;
        }
        // any other tool: only whether its output is new
        if (outputs_.insert(oh).second) g.new_outputs++, g.points += cfg_.w_output / (cfg_.diminish ? 1.0 + earlier(c.tool) : 1.0), programs[c.tool]++, v.reasons.push_back("new_output");
        else g.repeat_outputs++, v.reasons.push_back("known_output");
    }

    total_.add(g);
    win_.push_back(g);
    win_programs_.push_back(programs);
    while ((int) win_.size() > cfg_.window) win_.pop_front(), win_programs_.pop_front();
    for (const Gain & w : win_) v.window.add(w);
    since_gain_ = g.points > 0 ? 0 : since_gain_ + 1;
    v.turns_since_gain = since_gain_;
    v.turns_in_window = (int) win_.size();
    if ((int) win_.size() < cfg_.window) v.verdict = ProgressVerdict::Warmup;
    else if (v.window.points >= cfg_.min_points) v.verdict = ProgressVerdict::Progress;
    else if (v.window.tool_stopped + v.window.tool_timeouts >= cfg_.stoppage_calls || (v.window.tool_s > 0 && v.window.tool_stopped_s * 2 >= v.window.tool_s && v.window.tool_stopped_s > 0))
        v.verdict = ProgressVerdict::ToolStoppage;
    else v.verdict = ProgressVerdict::Stall;
    if (cfg_.latch_points > 0) {                                 // a stall is taken back by fresh gain, not by one late turn tipping the window
        if (latched_) latch_acc_ += g.points;
        if (v.verdict == ProgressVerdict::Stall) latched_ = true, latch_acc_ = 0;
        else if (latched_ && v.verdict == ProgressVerdict::Progress) {
            if (latch_acc_ >= cfg_.latch_points) latched_ = false;
            else v.verdict = ProgressVerdict::Stall, v.reasons.push_back("latched");
        }
    }
    return v;
}

}  // namespace housho
