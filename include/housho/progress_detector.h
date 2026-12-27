#pragma once
// Progress detection as a module with a small interface: one record per finished turn in, a verdict out. The agent
// runtime (the intervention ladder, Agent::run) depends on this interface only. The detector that judges information
// gain is built on the integration branch; StubProgressDetector below is the existing stall rule (no file change and no
// new test outcome for N turns) behind the same interface, plus a plain reading of tool stoppage. It exists so that the
// ladder can be built and tested before the real detector is merged; it is NOT "the improved progress detection".
#include <memory>
#include <string>
#include <vector>

namespace housho {

struct ProgressTurn {                    // what one finished turn of an agent did (no text of the task, no model output)
    int turn = 0;
    int tool_calls = 0;                  // executed calls (repeats that were refused are not counted)
    int tool_stopped = 0;                // of them: the tool did not answer (timeout, killed, environment error)
    bool file_change = false;            // a file was written
    bool new_test_outcome = false;       // a test command gave an outcome not seen before
    int new_outputs = 0;                 // tool outputs whose content was not seen before in this session
    long generated = 0;                  // tokens generated in the turn
    std::vector<std::string> tried;      // "<call> -> <what came back>", one short line per executed call
};

struct ProgressVerdict {
    enum Kind { Progress, ReasoningStall, ToolStoppage, Undecided } kind = Undecided;
    std::string reason;                  // short, for the record
    std::vector<std::string> tried;      // the detector's record of the stalled stretch: what was tried and what came back (most recent last)
    int turns = 0;                       // turns of the stretch the verdict is about
};
inline const char * to_string(ProgressVerdict::Kind k) {
    return k == ProgressVerdict::Progress ? "progress" : k == ProgressVerdict::ReasoningStall ? "reasoning_stall" : k == ProgressVerdict::ToolStoppage ? "tool_stoppage" : "undecided";
}

class ProgressDetector {
public:
    virtual ~ProgressDetector() = default;
    virtual ProgressVerdict observe(const ProgressTurn & t) = 0;    // called once per finished turn, in order
    virtual void answered() = 0;         // the runtime acted on the last stall or stoppage verdict: the next stretch starts here
    virtual const char * name() const = 0;
};

class StubProgressDetector : public ProgressDetector {
public:
    explicit StubProgressDetector(int stall_turns) : n_(stall_turns > 0 ? stall_turns : 12) {}
    ProgressVerdict observe(const ProgressTurn & t) override {
        ProgressVerdict v;
        if (t.file_change || t.new_test_outcome) {
            clear();
            v.kind = ProgressVerdict::Progress; v.reason = t.file_change ? "file_change" : "test_outcome";
            return v;
        }
        turns_++; calls_ += t.tool_calls; stopped_ += t.tool_stopped;
        for (const std::string & s : t.tried) { tried_.push_back(s); if (tried_.size() > 24) tried_.erase(tried_.begin()); }
        v.turns = turns_;
        // the tool side is down, not the reasoning: at least two calls, and half or more of the stretch's calls did not answer
        if (turns_ >= 2 && stopped_ >= 2 && stopped_ * 2 >= calls_) { v.kind = ProgressVerdict::ToolStoppage; v.reason = "calls_without_answer"; v.tried = tried_; return v; }
        if (turns_ >= n_) { v.kind = ProgressVerdict::ReasoningStall; v.reason = "no_file_change_no_new_test_outcome"; v.tried = tried_; return v; }
        return v;
    }
    void answered() override { clear(); }
    const char * name() const override { return "stub"; }
private:
    void clear() { turns_ = calls_ = stopped_ = 0; tried_.clear(); }
    int n_, turns_ = 0, calls_ = 0, stopped_ = 0;
    std::vector<std::string> tried_;
};

// "": none (the runtime's built-in stall rule); "stub": StubProgressDetector. Other names: nullptr until that module is linked.
inline std::unique_ptr<ProgressDetector> make_progress_detector(const std::string & name, int stall_turns) {
    if (name == "stub") return std::make_unique<StubProgressDetector>(stall_turns);
    return nullptr;
}

}  // namespace housho
