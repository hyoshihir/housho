// Information-gain progress detector (include/housho/progress.h): the owner's fixed rules as checks. No model, no GPU.
#include "housho/progress.h"

#include <cstdio>
#include <string>

using namespace housho;

static int g_fail = 0;
static void check(bool ok, const std::string & what) {
    std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok) g_fail++;
}
static ToolObs run(const std::string & cmd, const std::string & out, int exit = 0, uint64_t env = 0) {
    ToolObs o; o.tool = "run"; o.command = cmd; o.output = out; o.exit = exit; o.env = env; return o;
}
static ToolObs rd(const std::string & path, const std::string & out, long off = 0, long lim = -1) {
    ToolObs o; o.tool = "read_file"; o.path = path; o.output = out; o.offset = off; o.limit = lim; return o;
}
static ToolObs wr(const std::string & path, const std::string & content) {
    ToolObs o; o.tool = "write_file"; o.path = path; o.content = content; return o;
}
static TurnVerdict one(ProgressDetector & d, int turn, ToolObs o, const std::string & prose = "") {
    TurnObs t; t.turn = turn; t.prose = prose; t.tools.push_back(std::move(o)); return d.observe(t);
}

int main() {
    {   // a bare write is not progress: same content again, and a change taken back
        ProgressDetector d;
        TurnVerdict a = one(d, 1, wr("a.c", "int x = 1;\n")), b = one(d, 2, wr("a.c", "int x = 1;  \n\n")), c = one(d, 3, wr("a.c", "int x = 2;\n")), e = one(d, 4, wr("a.c", "int x = 1;\n"));
        check(a.gain.changes == 1 && a.gain.points > 0, "first content of a file is a change");
        check(b.gain.changes == 0 && b.gain.void_changes == 1 && b.gain.points == 0, "the same content again (blanks apart) is not progress");
        check(c.gain.changes == 1, "new content is a change");
        check(e.gain.void_changes == 1 && e.gain.points == 0, "changing a file back to content it had is not progress");
        ToolObs ed; ed.tool = "edit_file"; ed.path = "b.c"; ed.old_content = "foo"; ed.content = "bar";
        ToolObs back = ed; back.old_content = "bar"; back.content = "foo";
        check(one(d, 5, ed).gain.changes == 1 && one(d, 6, back).gain.void_changes == 1 && one(d, 7, ed).gain.void_changes == 1, "an edit, its reversal and the edit again: one change");
        check(one(d, 8, rd("c.txt", "hello\n")).gain.new_reads == 1 && one(d, 9, wr("c.txt", "hello\n")).gain.void_changes == 1, "writing what a read showed the file to contain is not progress");
    }
    {   // the same build again is not progress; after a change of state it is a legitimate re-run
        ProgressDetector d;
        TurnVerdict a = one(d, 1, run("make -j4", "cc a.c\nerror: x undeclared\n", 2)), b = one(d, 2, run("make  -j4", "cc a.c\nerror: x undeclared\n", 2));
        check(a.gain.outcome_first == 1 && a.gain.new_errors == 1, "first build: a result and a new error");
        check(b.gain.outcome_repeated == 1 && b.gain.repeats_same_state == 1 && b.gain.repeat_errors == 1 && b.gain.points == 0, "the identical build on the same state: no points");
        one(d, 3, wr("a.c", "int x;\n"));
        TurnVerdict c = one(d, 4, run("make -j4", "cc a.c\nok\n", 0));
        check(c.gain.legit_reruns == 1 && c.gain.outcome_changed == 1 && c.gain.errors_cleared == 1 && c.gain.points >= 4, "after a file change the same command is a legitimate re-run; result changed, error cleared");
        TurnVerdict e = one(d, 5, run("make -j4", "cc a.c\nok\n", 0));
        check(e.gain.outcome_repeated == 1 && e.gain.points == 0, "and once more on that state: nothing");
        TurnVerdict f = one(d, 6, run("ls", "a.c\n", 0, 11)), g = one(d, 7, run("ls", "a.c\nb.c\n", 0, 12)), h = one(d, 8, run("ls", "a.c\nb.c\n", 0, 12));
        check(f.gain.new_outputs == 1 && g.gain.legit_reruns == 1 && g.gain.changed_outputs == 1 && g.gain.diff_lines == 1 && g.gain.points == 1, "caller's environment fingerprint differs: legitimate re-run, output diff counted");
        check(h.gain.repeats_same_state == 1 && h.gain.repeat_outputs == 1 && h.gain.points == 0, "same fingerprint, same output: repetition");
        check(one(d, 9, run("make install", "installed\n")).gain.state_changes == 1 && d.state_epoch() > 1, "a build or installation changes the state");
        check(one(d, 10, run("gcc -c b.c", "b.c:12:3: error: y undeclared at 0x7ffd1234\n", 1)).gain.new_errors == 1 &&
              one(d, 11, run("gcc -c  b.c -O2", "b.c:40:9: error: y undeclared at 0x7ffd9999\n", 1)).gain.repeat_errors == 1, "the same error at another line or address is the same error");
    }
    {   // verdicts: early exploration passes because it gains information; repetition is a stall; no exemption by position
        ProgressDetector d;
        TurnVerdict v;
        for (int i = 1; i <= 12; ++i) v = one(d, i, rd("src/f" + std::to_string(i) + ".c", "content " + std::to_string(i)));
        check(v.verdict == ProgressVerdict::Progress && v.window.new_reads == 12, "12 first turns that each read a new file: progress (measured, not exempted)");
        ProgressDetector e;
        for (int i = 1; i <= 11; ++i) v = one(e, i, run("ls", "a\n"));
        check(v.verdict == ProgressVerdict::Warmup, "fewer turns than the window: no verdict yet");
        v = one(e, 12, run("ls", "a\n"));
        check(v.verdict == ProgressVerdict::Stall && v.window.points == 1 && v.turns_since_gain == 11, "12 first turns of the same command with the same output: stall, also at the start of a session");
        e.reset_window();
        check(one(e, 13, run("ls", "a\n")).verdict == ProgressVerdict::Warmup, "after reset_window the verdict needs a full window again");
        ProgressConfig dc;
        dc.diminish = true;
        ProgressDetector f(dc);
        for (int i = 1; i <= 12; ++i) v = one(f, i, run("python3 poke.py " + std::to_string(i), "value " + std::to_string(i)));
        check(v.window.new_outputs == 12 && v.window.points > 3.0 && v.window.points < 3.2, "variant diminish: one program poked 12 times with new output gains 1 + 1/2 + ... + 1/12");
        ProgressDetector c2;
        for (int i = 1; i <= 12; ++i) v = one(c2, i, run("date +%N", "t" + std::to_string(i)));
        check(v.verdict == ProgressVerdict::Stall && v.window.changed_outputs == 11, "a command whose output changes by itself on the same state (a clock) does not pass as progress");
    }
    {   // tool stoppage is its own verdict
        ProgressDetector d;
        TurnVerdict v;
        for (int i = 1; i <= 12; ++i) {
            ToolObs o = run("python3 eval.py", "", 124);
            o.state = i % 4 == 0 ? ToolState::TimedOut : ToolState::Done;
            if (i % 4 != 0) o.exit = 0, o.output = "waiting\n", o.command = "sleep 1; cat log";
            o.dur_s = i % 4 == 0 ? 120 : 1;
            v = one(d, i, o);
        }
        check(v.verdict == ProgressVerdict::ToolStoppage && v.window.tool_timeouts == 3, "a window with little gain and calls that timed out: tool stoppage, not a reasoning stall");
        ToolObs r = run("make", ""); r.state = ToolState::Running;
        check(one(d, 13, r).gain.tool_running == 1, "a running tool is counted apart");
        check(one(d, 14, run("pytest -q", "1 failed\n", 1), "To verify the hypothesis that the cache is stale, run the tests.").gain.experiments == 1, "a run in a turn that states what is tested counts as an experiment");
        const std::string j = one(d, 15, run("echo hi", "hi\n")).json();
        check(j.find("\"verdict\":\"") != std::string::npos && j.find("\"window\":{") != std::string::npos && j.find("\"reasons\":[") != std::string::npos, "verdict as one JSON line");
    }
    check(ProgressDetector::changes_state("cat > /app/x.py <<'EOF'") && !ProgressDetector::changes_state("ls 2>&1 > /dev/null") && !ProgressDetector::changes_state("python3 t.py > /tmp/o.txt") &&
          ProgressDetector::changes_state("sed -i s/a/b/ f") && ProgressDetector::changes_state("pip install numpy") && !ProgressDetector::changes_state("grep -n 'a->b' f.c"), "state-changing shell commands by text rules");
    std::printf("PROGRESS_TEST %s\n", g_fail ? "FAILED" : "ALL PASS");
    return g_fail ? 1 : 0;
}
