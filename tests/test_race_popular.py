"""Checks for bench/race_popular.py (card popular-engines-race-2): engine rotation, which failures stop
a level, Ollama's prompt count, per-competitor outcomes, the registered settings, and main() end to
end with stand-ins: no RAM cap, pressure and swap as the engine's failure, the pressure wait.

Run: .venv/bin/python tests/test_race_popular.py
"""
import importlib.util
import json
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PATH = os.environ.get("RACE_SCRIPT", os.path.join(ROOT, "bench", "race_popular.py"))
spec = importlib.util.spec_from_file_location("race_popular", PATH)
rp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rp)
rl = rp.rl
FAIL = []


def check(n, c, d=""):
    (print(f"  PASS  {n}") if c else (FAIL.append(n), print(f"  FAIL  {n}  {d}")))


print("1. round_engines: every live engine once, rotated")
three = ["bigrig", "llama-default", "ollama-default"]
firsts = [rp.round_engines(three, rd)[0] for rd in range(1, 13)]
check("each engine goes first 4 times in 12 scored rounds", all(firsts.count(e) == 4 for e in three), firsts)
check("every round runs every live engine once", all(sorted(rp.round_engines(three, rd)) == sorted(three) for rd in range(13)))
check("no engines, no runs", rp.round_engines([], 3) == [])

print("2. mac_state_kill: only the Mac's own state stops a level")
check("power", rp.mac_state_kill("power left AC"))
check("pressure still raised before a run", rp.mac_state_kill("memory pressure not normal before the run"))
check("critical pressure during a run is the engine's, not the Mac's", not rp.mac_state_kill("memory pressure critical"))
check("swap during a run is the engine's", not rp.mac_state_kill("swap grew 4.20 GB in this run"))
check("a timeout is not the Mac's state", not rp.mac_state_kill("timeout"))
check("no kill", not rp.mac_state_kill(None))

print("3. ollama_prompt_tokens: evaluated plus cached")
check("evaluated only", rp.ollama_prompt_tokens({"prompt_eval_count": 31}) == 31)
check("cached tokens count too", rp.ollama_prompt_tokens({"prompt_eval_count": 28, "prompt_eval_cached_count": 3}) == 31)
check("missing count is None, so the health check fails", rp.ollama_prompt_tokens({}) is None)

print("4. outcomes: did-not-run, failed-mid-race, raced")
scored = []
for rd in range(1, 13):
    scored.append({"round": rd, "config": "bigrig", "result": {"decode_tok_s": 16.0 + rd % 3, "ttft_long_s": 9.5}})
    scored.append({"round": rd, "config": "llama-default", "result": {"decode_tok_s": 8.0 + rd % 2, "ttft_long_s": 120.0 + rd}})
o = rp.outcomes(["bigrig", "llama-default"], {}, scored)
check("Ollama absent from round 0 survivors is did-not-run", o["ollama-default"] == {"outcome": "did-not-run"}, o)
check("llama.cpp raced, with a decode ratio near 2", o["llama-default"]["outcome"] == "raced"
      and 1.8 < o["llama-default"]["decode"]["ratio"] < 2.2, o["llama-default"])
check("decode decision present", o["llama-default"]["decision"] == "bigrig-faster", o["llama-default"])
check("first-token pairs the same engines", o["llama-default"]["decision_ttft_long"] == "bigrig-first-token-faster")
o2 = rp.outcomes(["bigrig", "llama-default", "ollama-default"], {"ollama-default": 5}, scored)
check("a competitor dropped in round 5 is failed-mid-race", o2["ollama-default"] == {"outcome": "failed-mid-race", "round": 5}, o2)

print("5. registered settings")
check("llama.cpp defaults: only context, one slot and no web UI", rp.LLAMA_DEFAULT_COMMON == ["-c", "4096", "-np", "1", "--no-webui"])
check("no tuning flag leaks into llama.cpp defaults",
      not any(f in rp.LLAMA_DEFAULT_COMMON for f in ("--no-repack", "-ngl", "-t", "--cpu-moe", "--n-cpu-moe")))
check("only the 24 GB level is registered, BigRig at its default", rp.BIGRIG_BUDGET == {0.0: None})
check("swap kill at 4 GB within a run", rp.SWAP_RUN_MAX_GB == 4.0)
check("no RAM cap constant is used by the race loop", "EXTRA_MEM_MAX_GB" not in open(PATH).read())
check("same BigRig commit as the llama.cpp race", rp.BIGRIG_COMMIT == "68175eac2300caf7b61131aa07ccd6073f97248a")
check("Ollama version pinned", rp.OLLAMA_VERSION == "0.40.19")
check("card id", rp.CARD == "popular-engines-race-2")


print("6. main() end to end with stand-in engines")
ROWS = [{"text": t + " " + " ".join(f"w{i}" for i in range(70)), "tokens": 80, "ttft_s": 1.0, "decode_tokens": 79,
         "decode_s": 1.0, "prompt_tokens": 30, "mlx_prompt_tokens": 30} for t in ("heat flows", "def fib(n):", "at 9:40 the train")]
SPEED = {"bigrig": (16.0, 9.5), "llama-default": (6.0, 130.0), "ollama-default": (5.0, 140.0)}


def run_main(level=0.0, fail=None, own=None, swap_left=None, pre_pressure=0):
    """fail: {(engine, round or None): 'bad'|'pressure'|'swap'|'power'}; own: extra RAM per engine (GB);
    swap_left: GB of swap each run of an engine leaves behind; pre_pressure: polls of raised pressure
    before the first run of round 1 (999 = it never returns to normal)."""
    work = tempfile.mkdtemp(prefix="race_popular_test_")
    state = {"base": 7.0, "swap": 2.0, "run": None, "rd": None, "pre": 0, "polls": 0}
    seen = []
    REAL = rp.subprocess.Popen

    def mode(e, rd):
        f = fail or {}
        return f.get((e, rd)) or f.get((e, None))

    class FakeProc:
        def __new__(cls, cmd, *x, **kw):
            if "--worker" not in cmd:
                return REAL(cmd, *x, **kw)
            return super().__new__(cls)

        def __init__(self, cmd, *x, **kw):
            a = cmd[2:]
            self.eng = a[a.index("--worker") + 1]
            self.out = a[a.index("--out") + 1]
            tag = os.path.basename(self.out)
            self.rd = int(tag.split("-r")[1][:2]) if tag.startswith("race-r") else -1
            seen.append((self.eng, self.rd, float(a[a.index("--balloon-gb") + 1]),
                         a[a.index("--budget") + 1] if "--budget" in a else None))
            self.mode = mode(self.eng, self.rd)
            state["run"], state["rd"] = self.eng, self.rd
            self.polls, self.pid, self.returncode = 0, 0, None

        def poll(self):
            self.polls += 1
            if self.polls < 3:
                return None
            dec, tl = SPEED[self.eng]
            rows = ROWS if self.mode != "bad" else [dict(ROWS[0], text="nothing useful " * 3)] + ROWS[1:]
            json.dump({"engine": "bigrig" if self.eng == "bigrig" else "llama", "rows": [dict(r, decode_tokens=dec) for r in rows],
                       "long": {"ttft_s": tl, "prompt_tokens": 1771, "mlx_prompt_tokens": 1771}, "decode_tok_s": dec,
                       "ttft_s": 1.0, "ttft_long_s": tl, "load_s": 3.0, "peak_mem_gb": 1.0, "balloon_req_gb": level,
                       "balloon_start_gb": level, "balloon_end_gb": level, "modules_outside_arm": []}, open(self.out, "w"))
            self._end()
            self.returncode = 0
            return 0

        def _end(self):
            state["swap"] += (swap_left or {}).get(self.eng, 0.0)
            state["run"] = None
            if self.rd == 1 and state["pre"] == 0 and pre_pressure:
                state["pre"] = pre_pressure      # raised pressure after round 1's first run

        def wait(self, timeout=None):
            self._end()
            self.returncode = -15
            return -15

    def fake_state():
        e, m = state["run"], (mode(state["run"], state["rd"]) if state["run"] else None)
        extra = 0.0 if e is None else (own or {}).get(e, 3.0)
        pressure = 4 if m == "pressure" else 1
        if e is None and state["pre"] > 0:
            state["polls"] += 1
            pressure = 2
            if state["pre"] < 999:
                state["pre"] -= 1
                if state["pre"] == 0:
                    state["pre"] = -1          # back to normal, never raised again
        return {"ac_power": m != "power", "swap_used_gb": state["swap"] + (4.5 if m == "swap" else 0.0),
                "pressure": pressure, "used_gb": state["base"] + extra}

    rp.subprocess.Popen = FakeProc
    saved = (rp.rl.mac_state, rp.time.sleep, rp.os.killpg, rp.rl.ct.scratch_home, rp.rl.ct.remove_home, rp.rl.ct.engine_reads_blob,
             rp.rl.wait_group)
    rp.rl.wait_group = lambda pgid, limit_s=60: 0.0
    rp.rl.mac_state = fake_state
    rp.time.sleep = lambda s: None
    rp.os.killpg = lambda pid, sig: None
    rp.rl.ct.scratch_home = lambda root: os.path.join(work, "home")
    rp.rl.ct.remove_home = lambda h: None
    rp.rl.ct.engine_reads_blob = lambda arm, env, model=None: True
    os.environ["LAB_RESULTS"], os.environ["LAB_RUN_DIR"] = os.path.join(work, "results.json"), work
    sys.argv = ["race_popular.py", "--balloon-gb", str(level)]
    code = None
    try:
        rp.main()
    except SystemExit as e:
        code = e.code
    finally:
        rp.subprocess.Popen = REAL
        (rp.rl.mac_state, rp.time.sleep, rp.os.killpg, rp.rl.ct.scratch_home, rp.rl.ct.remove_home, rp.rl.ct.engine_reads_blob,
         rp.rl.wait_group) = saved
    return json.load(open(os.path.join(work, "results.json"))), seen, code


def comp(r, c):
    return r["competitors"][c]


r, seen, code = run_main()
check("all three engines race 13 rounds", len(r["runs"]) == 39 and code is None, (len(r["runs"]), code))
check("no balloon", {s[2] for s in seen} == {0.0})
check("BigRig runs its default budget", {s[3] for s in seen if s[0] == "bigrig"} == {"default"})
check("both competitors raced", all(comp(r, c)["outcome"] == "raced" for c in rp.COMPETITORS), r["competitors"])
check("decode ratio vs llama.cpp is 16/6", abs(comp(r, "llama-default")["decode"]["ratio"] - 16 / 6) < 0.01, comp(r, "llama-default"))
check("every run records that memory had settled before it", all(x.get("settled") for x in r["runs"]))
r, seen, code = run_main(level=5.0)
check("the 16 GB level is refused", code == 3 and "no registered BigRig budget" in r.get("stopped_reason", "") and not seen,
      (code, r.get("stopped_reason")))
r, seen, code = run_main(own={"ollama-default": 15.0, "llama-default": 14.0})
check("engines taking 14-15 GB of their own are not killed: no RAM cap",
      all(comp(r, c)["outcome"] == "raced" for c in rp.COMPETITORS) and code is None, (r["competitors"], code))
check("...and their extra RAM is recorded", r["by_engine"]["ollama-default"]["median_peak_extra_gb"] == 15.0, r["by_engine"].get("ollama-default"))
r, seen, code = run_main(fail={("llama-default", None): "pressure"})
check("critical pressure in llama.cpp's round 0 is llama.cpp's did-not-run; the level goes on",
      comp(r, "llama-default") == {"outcome": "did-not-run"} and comp(r, "ollama-default")["outcome"] == "raced" and code is None,
      (r["competitors"], code))
check("...and llama.cpp is not run again", not any(s[0] == "llama-default" and s[1] >= 1 for s in seen))
r, seen, code = run_main(fail={("ollama-default", 4): "pressure"})
check("critical pressure in Ollama's round 4 is failed-mid-race", comp(r, "ollama-default") == {"outcome": "failed-mid-race", "round": 4},
      r["competitors"])
r, seen, code = run_main(fail={("ollama-default", 0): "swap"})
check("4.5 GB of swap growth in one run kills it: Ollama did-not-run", comp(r, "ollama-default") == {"outcome": "did-not-run"}
      and code is None, (r["competitors"], code))
r, seen, code = run_main(swap_left={"llama-default": 1.5})
check("swap left over by earlier runs is not counted against later runs (1.5 GB left by every llama.cpp run)",
      all(comp(r, c)["outcome"] == "raced" for c in rp.COMPETITORS) and code is None, (r["competitors"], code))
r, seen, code = run_main(fail={("bigrig", 2): "pressure"})
check("critical pressure in a BigRig run stops the level", code == 3 and "BigRig" in r.get("stopped_reason", ""), r.get("stopped_reason"))
r, seen, code = run_main(fail={("ollama-default", 3): "power"})
check("power off AC stops the level even in a competitor's run", code == 3 and "power" in r.get("stopped_reason", ""),
      (code, r.get("stopped_reason")))
r, seen, code = run_main(pre_pressure=5)
waited = [x for x in r["runs"] if x.get("pressure_polls")]
check("a run waits for raised pressure to return to normal, then runs", code is None and len(waited) == 1
      and waited[0]["pressure_polls"] == 5 and "result" in waited[0], (code, [(x["tag"], x.get("pressure_polls")) for x in waited]))
r, seen, code = run_main(pre_pressure=999)
check("pressure that never returns to normal stops the level as Mac state", code == 3
      and "pressure not normal" in r.get("stopped_reason", ""), (code, r.get("stopped_reason")))
r, seen, code = run_main(fail={("ollama-default", 0): "bad"})
check("Ollama answering badly in round 0 did not run; the race goes on", comp(r, "ollama-default") == {"outcome": "did-not-run"}
      and comp(r, "llama-default")["outcome"] == "raced" and code is None, (r["competitors"], code))
r, seen, code = run_main(fail={("bigrig", 2): "bad"})
check("a BigRig bad answer stops the level", code == 3 and "BigRig" in r.get("stopped_reason", ""), r.get("stopped_reason"))

print()
if FAIL:
    print(f"{len(FAIL)} FAILED: {FAIL}")
    sys.exit(1)
print("ALL TESTS PASSED")
