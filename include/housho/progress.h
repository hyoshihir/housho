// Information-gain progress detection (owner instruction K, 2026-12-28). One module, no model call, no engine or
// scheduler dependency: per-turn record in, verdict + reasons + information-gain counters out. The agent runtime
// (AgentConfig::progress_info), the offline replay of recorded sessions (tests/progress_replay.cpp) and any other
// consumer (branch scoring, intervention ladders) use this one detector.
//
//   ProgressDetector d(cfg);
//   TurnVerdict v = d.observe(turn);      // once per finished turn, with every tool call of the turn
//   v.verdict, v.reasons, v.turn (what this turn gained), v.window (the last cfg.window turns), d.total()
//   d.reset_window();                     // after an intervention: the next verdict needs cfg.window new turns
//
// What counts as gained information (points in brackets, ProgressConfig):
//   read      a file range read for the first time, or whose content differs from the last read of it [read]
//   output    command output never seen in the session [output] (variant cfg.diminish: divided by 1 + earlier new
//             outputs of the same program in the window)
//   re-run    the same command again: with a different state before it (a file changed, something was built or
//             installed, the caller's environment fingerprint differs) and a different output it is a legitimate
//             re-run [rerun]; with the same state and the same output it is a repetition [0]; with the same state and
//             another output (a clock, a counter) it gains little and less each time [changed_same_state / (1 + n)]
//   error     an error signature not seen before [error]; the error a command gave last time is gone [cleared]
//   outcome   first result of a build / installation / test command [outcome_first]; its result changed
//             [outcome_changed]; the identical build or test again on the same state [0]
//   change    a file change whose normalised content was never that file's content before [change]; writing content
//             the file already had, or changing it back, is not progress [0]
//   experiment  a run whose turn text states what is being tested (marker words): counted, no points of its own
//   tool state  running / stopped / timed out are counted apart from finished calls
// Verdict after each turn, over the last cfg.window turns (never before that many turns were observed since the
// start or the last reset - the same rule everywhere in a session, no exemption of early turns):
//   ToolStoppage  at least cfg.stoppage_calls calls stopped or timed out, or they took at least half of the tool time,
//                 and the window's points are below cfg.min_points
//   Stall         the window's points are below cfg.min_points
//   Progress      otherwise
//   Warmup        fewer than cfg.window turns observed
#pragma once

#include <cstdint>
#include <deque>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace housho {

enum class ToolState { Done, Running, Stopped, TimedOut };

struct ToolObs {
    std::string tool;                 // "read_file", "write_file", "edit_file", "run", ... (other names: output novelty only)
    std::string path;                 // file tools
    long offset = 0, limit = -1;      // read: the range asked for
    std::string command;              // run
    uint64_t env = 0;                 // caller's cheap fingerprint of the execution environment before the call (0: none):
                                      // working directory, sizes / mtimes of the files in view, ...
    int exit = 0;                     // run: exit status
    ToolState state = ToolState::Done;
    double dur_s = 0;
    std::string output;               // what the tool returned (a head of it is enough for hashing)
    long output_bytes = -1;           // full size when `output` is a head (-1: output is complete)
    std::string content;              // write: the new content; edit: new text
    std::string old_content;          // edit: the text replaced
    bool refused = false;             // the runtime refused the call (unknown tool, repeated call, missing parameter)
};

struct TurnObs {
    int turn = 0;
    std::string prose;                // the assistant's text of the turn (only searched for experiment markers)
    std::vector<ToolObs> tools;
};

struct Gain {
    int calls = 0;
    int new_reads = 0, rereads = 0;                               // file ranges: first / changed content; same content again
    int new_outputs = 0, changed_outputs = 0, repeat_outputs = 0; // outputs: never seen; same command, other output; same command, same output
    int legit_reruns = 0, repeats_same_state = 0;                 // same command with a different / the same state before it
    int diff_lines = 0;                                           // lines that differ from the last output of the same command
    int new_errors = 0, errors_cleared = 0, repeat_errors = 0;
    int outcome_first = 0, outcome_changed = 0, outcome_repeated = 0;   // build / install / test results
    int changes = 0, void_changes = 0;                            // substantive file changes; rewrites of known content
    int state_changes = 0;                                        // shell commands that changed the environment (text rules)
    int experiments = 0;
    int tool_running = 0, tool_stopped = 0, tool_timeouts = 0;
    double tool_s = 0, tool_stopped_s = 0;
    double points = 0;
    void add(const Gain & o);
};

enum class ProgressVerdict { Warmup, Progress, Stall, ToolStoppage };
const char * to_string(ProgressVerdict v);

struct TurnVerdict {
    ProgressVerdict verdict = ProgressVerdict::Warmup;
    int turn = 0, turns_in_window = 0, turns_since_gain = 0;      // turns_since_gain: turns since one with points > 0
    Gain gain, window;                                            // this turn; the last cfg.window turns
    std::vector<std::string> reasons;                             // short labels of what this turn gained or repeated
    std::string json() const;                                     // one line
};

struct ProgressConfig {
    int window = 12;
    double min_points = 3.0;          // a window below this is a stall
    int stoppage_calls = 2;
    double timeout_s = 60;            // a Done call that ran at least this long with exit 124 / 137 / -1 is a timeout
    double w_read = 1.0, w_output = 1.0, w_rerun = 1.0, w_changed_same_state = 0.25, w_error = 1.0, w_cleared = 2.0;
    double w_outcome_first = 1.0, w_outcome_changed = 2.0, w_change = 2.0;
    bool diminish = false;            // variant for the evaluation: divide output points by 1 + earlier new outputs of the
    double latch_points = 0;          // version 2: after a stall verdict the verdict stays stall until this many points were gained since (0: off)
                                      // same program in the window (off: sustained use of one program is ordinary work)
};

class ProgressDetector {
public:
    explicit ProgressDetector(const ProgressConfig & cfg = ProgressConfig());
    TurnVerdict observe(const TurnObs & t);
    void reset_window();              // an intervention happened: verdicts restart from Warmup; what was seen stays seen
    const Gain & total() const { return total_; }
    const ProgressConfig & config() const { return cfg_; }
    uint64_t state_epoch() const { return epoch_; }

    // text rules, shared with the offline survey: does a shell command change files outside /tmp or build / install?
    static bool changes_state(const std::string & command);
    static const char * command_class(const std::string & command);   // "build", "install", "test" or ""
    static uint64_t error_signature(const std::string & output, int exit);   // 0: no error
    static uint64_t hash(const std::string & s);
    // The state of a `run` call when the turn's record is taken, from what the runtime knows without asking anyone:
    // ended by the time limit (exit 124 / 137 after at least 0.9 of the limit) = TimedOut; ended by another signal
    // (exit above 128) = Stopped; put in the background by the agent (trailing &, " & ", nohup) and returned 0 =
    // Running (what it printed so far is not its result); otherwise Done.
    static ToolState run_state(const std::string & command, int exit, double dur_s, double limit_s);

private:
    struct CmdSeen { uint64_t out = 0, state = 0, err = 0; int exit = 0, flaps = 0; std::vector<uint64_t> lines; };
    ProgressConfig cfg_;
    std::set<uint64_t> outputs_, errors_;
    std::map<std::string, uint64_t> reads_;                    // path:offset:limit -> content hash at the last read
    std::map<std::string, CmdSeen> cmds_;                      // normalised command -> last run
    std::map<std::string, std::set<uint64_t>> contents_;       // path -> every normalised content it had
    std::map<std::string, uint64_t> last_content_;
    std::set<std::string> edits_;                              // path + old hash + new hash
    uint64_t epoch_ = 1;                                       // counts what changed the environment
    bool latched_ = false; double latch_acc_ = 0;              // cfg.latch_points
    std::deque<Gain> win_;
    std::deque<std::map<std::string, int>> win_programs_;
    int since_gain_ = 0;
    Gain total_;
};

}  // namespace housho
