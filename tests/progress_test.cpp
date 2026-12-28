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
    {   // the state of a run call, from command, exit status, duration and limit
        typedef ProgressDetector P;
        check(P::run_state("make -j4", 0, 12, 120) == ToolState::Done && P::run_state("make", 2, 3, 120) == ToolState::Done, "run_state: a command that returned (0 or an error status) is done");
        check(P::run_state("pytest -x", 124, 120.2, 120) == ToolState::TimedOut && P::run_state("pytest -x", 137, 119, 120) == ToolState::TimedOut, "run_state: 124 / 137 at the limit is a time-out");
        check(P::run_state("./crash", 137, 2, 120) == ToolState::Stopped && P::run_state("./crash", 139, 1, 120) == ToolState::Stopped && P::run_state("x", 143, 5, 120) == ToolState::Stopped,
              "run_state: killed well before the limit, or another signal, is stopped (not a time-out)");
        check(P::run_state("timeout 5 ./srv", 124, 5, 120) == ToolState::Done, "run_state: the command's own `timeout` (124 long before the limit) is its result, not the runtime's time-out");
        check(P::run_state("./server --port 80 &", 0, 0.1, 120) == ToolState::Running && P::run_state("nohup ./server > log 2>&1", 0, 0.1, 120) == ToolState::Running &&
              P::run_state("./server & sleep 1; curl localhost", 0, 1.2, 120) == ToolState::Running, "run_state: a command put in the background is running");
        check(P::run_state("make && make test", 0, 3, 120) == ToolState::Done && P::run_state("a 2>&1 | tail", 0, 1, 120) == ToolState::Done && P::run_state("./server &", 1, 0.1, 120) == ToolState::Done,
              "run_state: && and 2>&1 are not background; a background start that failed is done");
    }
    {   // environment fingerprint: the same command with the same output on another before-state is a legitimate re-run
        ProgressDetector d;
        one(d, 1, run("./check.sh", "3 failed\n", 1, 1001));
        TurnVerdict same = one(d, 2, run("./check.sh", "3 failed\n", 1, 1001)), other = one(d, 3, run("./check.sh", "3 failed\n", 1, 2002)), back = one(d, 4, run("./check.sh", "3 failed\n", 1, 2002));
        check(same.gain.repeats_same_state == 1 && same.gain.legit_reruns == 0 && same.gain.points == 0, "fingerprint unchanged: the repetition is a repeat on the same state, no points");
        check(other.gain.legit_reruns == 1 && other.gain.repeats_same_state == 0, "fingerprint changed: the same command is a legitimate re-run");
        check(back.gain.repeats_same_state == 1 && back.gain.points == 0, "fingerprint unchanged again: a repeat again");
        ProgressDetector e;
        one(e, 1, run("./check.sh", "3 failed\n", 1, 1001));
        TurnVerdict changed = one(e, 2, run("./check.sh", "1 failed\n", 1, 2002));
        check(changed.gain.legit_reruns == 1 && changed.gain.changed_outputs == 1 && changed.gain.points >= 1, "fingerprint changed and another output: full points of a re-run, not the damped same-state value");
    }
    {   // twelve turns of commands that are stopped: tool stoppage, not a reasoning stall; twelve running ones: no points, a stall
        ProgressDetector d, r;
        TurnVerdict v, w;
        for (int i = 1; i <= 12; ++i) {
            ToolObs o = run("./wait_for_service " + std::to_string(i), ""); o.exit = 143; o.state = ToolState::Stopped; o.dur_s = 20;
            v = one(d, i, o);
            ToolObs q = run("./server " + std::to_string(i) + " &", "started\n"); q.state = ToolState::Running; q.dur_s = 0.1;
            w = one(r, i, q);
        }
        check(v.verdict == ProgressVerdict::ToolStoppage && v.window.tool_stopped == 12 && v.window.points == 0, "12 stopped calls: verdict tool_stoppage, no points");
        check(w.verdict == ProgressVerdict::Stall && w.window.tool_running == 12 && w.window.points == 0, "12 background starts: counted as running, their output is no result, verdict stall");
    }
    {   // version 2, latch: a stall verdict is not taken back by one late turn that tips the window, only by fresh gain
        ProgressConfig c; c.window = 4; c.min_points = 2; c.latch_points = 2;
        ProgressConfig c0 = c; c0.latch_points = 0;
        ProgressDetector d(c), p(c0);
        std::string seq, seq0;
        for (int i = 1; i <= 7; ++i) {                           // the same command and output four times, then three new ones (1 point each)
            const std::string cmd = i <= 4 ? "probe" : "probe " + std::to_string(i), out = i <= 4 ? "same\n" : "new " + std::to_string(i) + "\n";
            seq += to_string(one(d, i, run(cmd, out)).verdict)[0];
            seq0 += to_string(one(p, i, run(cmd, out)).verdict)[0];
        }
        check(seq0 == "wwwsspp", "without latch the sliding window reads progress as soon as it holds 2 points: " + seq0);
        check(seq == "wwwsssp", "with latch the verdict stays stall until 2 points were gained since the last stall verdict: " + seq);
        d.reset_window();
        check(one(d, 8, run("z", "z\n")).verdict == ProgressVerdict::Warmup, "reset_window clears the latch");
    }
    std::printf("PROGRESS_TEST %s\n", g_fail ? "FAILED" : "ALL PASS");
    return g_fail ? 1 : 0;
}
