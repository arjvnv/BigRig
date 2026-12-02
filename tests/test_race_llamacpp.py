"""Checks for bench/race_llamacpp.py's pure parts: setting choice, round order, pairing, health, decision.

WHAT THESE GUARD
    Card llamacpp-race-today-3 waits before every run until the previous run's processes are gone
    and memory has settled, drops a raced setting killed for its own memory or time (its comparison
    becomes failed-mid-race), measures extra RAM from each run's own start, and races only sweep
    settings at least 1 GB under the limit. Like -today-1, it races each engine's fastest-decode setting AND its fastest
    long-prompt first-token setting, pairs decode on the first and first-token time on the second,
    and runs at a balloon of 5 GB or 0. Each check below fails if one of those rules is broken
    (verified by reinjecting each bug; see the card).

Run: .venv/bin/python tests/test_race_llamacpp.py
"""
import importlib.util
import json
import math
import os
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PATH = os.environ.get("RACE_SCRIPT", os.path.join(ROOT, "bench", "race_llamacpp.py"))
spec = importlib.util.spec_from_file_location("race_llamacpp", PATH)
rl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rl)
FAIL = []


def check(n, c, d=""):
    (print(f"  PASS  {n}") if c else (FAIL.append(n), print(f"  FAIL  {n}  {d}")))


def sweep_row(cfg, dec, ttft_long, unhealthy=()):
    return {"config": cfg, "result": {"decode_tok_s": dec, "ttft_long_s": ttft_long}, "unhealthy": list(unhealthy)}


print("1. choose: fastest decode and fastest first token, per engine, healthy only")
sweep = {
    "bigrig-6.1": sweep_row("bigrig-6.1", 12.0, 30.0),
    "bigrig-7.5": sweep_row("bigrig-7.5", 11.0, 25.0),
    "bigrig-9.0": sweep_row("bigrig-9.0", 13.0, 40.0, ["reply repeats itself"]),
    "llama-cmoe-t4": sweep_row("llama-cmoe-t4", 5.0, 120.0),
    "llama-ngl0-t8": sweep_row("llama-ngl0-t8", 7.0, 138.0),
    "llama-ncmoe34-t8": sweep_row("llama-ncmoe34-t8", 5.0, 101.0),
    "llama-ncmoe28-t4": {"config": "llama-ncmoe28-t4", "killed": "extra RAM 11.3 GB", "unhealthy": ["extra RAM"]},
}
ch = rl.choose(sweep)
check("BigRig fastest decode among healthy (9.0 is unhealthy)", ch["bigrig_decode"] == "bigrig-6.1", ch)
check("BigRig fastest first token is the smallest time, not the largest", ch["bigrig_ttft"] == "bigrig-7.5", ch)
check("llama.cpp fastest decode", ch["llama_decode"] == "llama-ngl0-t8", ch)
check("llama.cpp fastest first token", ch["llama_ttft"] == "llama-ncmoe34-t8", ch)
tight = dict(sweep)
tight["llama-ngl0-t8"] = dict(sweep["llama-ngl0-t8"], peak_extra_gb=10.4)      # healthy, but within 1 GB of the limit
tight["llama-ncmoe34-t8"] = dict(sweep["llama-ncmoe34-t8"], peak_extra_gb=10.0)  # exactly at the eligibility bar
cht = rl.choose(tight)
check("a setting above SWEEP_ELIGIBLE_GB is not raced", cht["llama_decode"] == "llama-cmoe-t4", cht)
check("a setting exactly at SWEEP_ELIGIBLE_GB is raced", cht["llama_ttft"] == "llama-ncmoe34-t8", cht)
check("eligibility bar is 1 GB under the kill limit", rl.SWEEP_ELIGIBLE_GB == rl.EXTRA_MEM_MAX_GB - 1.0)
check("an engine with no healthy setting gets None",
      rl.choose({"bigrig-6.1": sweep_row("bigrig-6.1", 1, 1, ["x"])})["bigrig_decode"] is None)

print("2. race_configs: every chosen setting once, decode settings first")
check("four distinct settings",
      rl.race_configs(ch) == ["bigrig-6.1", "llama-ngl0-t8", "bigrig-7.5", "llama-ncmoe34-t8"], rl.race_configs(ch))
same = {"bigrig_decode": "b", "llama_decode": "l", "bigrig_ttft": "b", "llama_ttft": "l"}
check("no repeats when each engine's two choices agree", rl.race_configs(same) == ["b", "l"], rl.race_configs(same))

print("3. round_order: rotation, and card -3's alternation for two settings")
check("two settings: [b, l] in even rounds", rl.round_order(["b", "l"], 0) == ["b", "l"] and rl.round_order(["b", "l"], 2) == ["b", "l"])
check("two settings: [l, b] in odd rounds", rl.round_order(["b", "l"], 1) == ["l", "b"])
four = ["a", "b", "c", "d"]
firsts = [rl.round_order(four, rd)[0] for rd in range(1, 13)]
check("four settings over 12 scored rounds: each goes first 3 times", all(firsts.count(x) == 3 for x in four), firsts)
check("every round runs every setting once", all(sorted(rl.round_order(four, rd)) == four for rd in range(13)))

print("4. pair_rows: same round, right settings, warm-up excluded by the caller")
scored = []
for rd in range(1, 4):
    for cfg, v in (("b", 10 + rd), ("l", 5 + rd), ("bt", 100 + rd), ("lt", 200 + rd)):
        scored.append({"round": rd, "config": cfg, "result": {"decode_tok_s": v, "ttft_long_s": v}})
scored.reverse()          # arrival order must not matter
b, l = rl.pair_rows(scored, "b", "l")
check("decode pairs b with l round by round", [r["decode_tok_s"] for r in b] == [11, 12, 13]
      and [r["decode_tok_s"] for r in l] == [6, 7, 8], (b, l))
bt, lt = rl.pair_rows(scored, "bt", "lt")
check("first-token pairs use the first-token settings", [r["ttft_long_s"] for r in bt] == [101, 102, 103]
      and [r["ttft_long_s"] for r in lt] == [201, 202, 203])
missing = [r for r in scored if not (r["round"] == 2 and r["config"] == "b")]   # round 2 lost its BigRig run
b2, l2 = rl.pair_rows(missing, "b", "l")
check("a round missing one side is left out of the pairs", [r["decode_tok_s"] for r in b2] == [11, 13]
      and [r["decode_tok_s"] for r in l2] == [6, 8], (b2, l2))

print("5. paired: the registered estimator, by hand")
br = [{"x": v} for v in (12.0, 11.0, 13.5, 12.2)]
lr = [{"x": v} for v in (10.0, 10.5, 11.0, 10.1)]
d = [math.log(a["x"]) - math.log(c["x"]) for a, c in zip(br, lr)]
m = sum(d) / len(d)
sd = math.sqrt(sum((x - m) ** 2 for x in d) / (len(d) - 1))
h = 3.182446305284263 * sd / math.sqrt(len(d))      # t(0.975, 3)
p = rl.paired(br, lr, "x")
check("ratio = exp(mean d)", abs(p["ratio"] - round(math.exp(m), 4)) < 1e-9, (p, math.exp(m)))
check("CI = exp(mean d +- t sd / sqrt n)", abs(p["lo"] - round(math.exp(m - h), 4)) < 2e-4
      and abs(p["hi"] - round(math.exp(m + h), 4)) < 2e-4, (p, math.exp(m - h), math.exp(m + h)))

print("6. unhealthy: the balloon check applies only when a balloon was asked for")
good_rows = [{"text": t + " " + " ".join(f"w{i}" for i in range(70)), "tokens": 80}
             for t in ("heat flows", "def fib(n):", "at 9:40 the train")]


def res(req, start, end, engine="bigrig"):
    r = {"engine": engine, "rows": good_rows, "long": {}, "balloon_start_gb": start, "balloon_end_gb": end,
         "modules_outside_arm": []}
    if req is not None:
        r["balloon_req_gb"] = req
    return r


check("no balloon asked, none held: healthy", rl.unhealthy(res(0.0, 0.0, 0.0)) == [], rl.unhealthy(res(0.0, 0.0, 0.0)))
check("5 GB asked, none held: unhealthy", any("balloon" in w for w in rl.unhealthy(res(5.0, 0.0, 0.0))))
check("5 GB asked, shrank to 4.0: unhealthy", any("balloon" in w for w in rl.unhealthy(res(5.0, 5.0, 4.0))))
check("5 GB asked, held 4.9: healthy", rl.unhealthy(res(5.0, 5.0, 4.9)) == [], rl.unhealthy(res(5.0, 5.0, 4.9)))
check("an old record without balloon_req_gb is still checked", any("balloon" in w for w in rl.unhealthy(res(None, 0.0, 0.0))))
bad = res(0.0, 0.0, 0.0)
bad["rows"] = [dict(good_rows[0], text="no keyword here " * 3)] + good_rows[1:]
check("the reply checks still run without a balloon", any("lacks" in w for w in rl.unhealthy(bad)), rl.unhealthy(bad))

print("7. decide: the registered bars")
mk = lambda r, lo, hi: {"ratio": r, "lo": lo, "hi": hi}
check("1.14 (1.07-1.22) is bigrig-faster", rl.decide(mk(1.14, 1.07, 1.22), mk(1, 0.9, 1.1))["decision"] == "bigrig-faster")
check("1.08 (1.02-1.14) is no-claim (under 10%)", rl.decide(mk(1.08, 1.02, 1.14), mk(1, 0.9, 1.1))["decision"] == "no-claim")
check("upper bound under 1 is llama-faster", rl.decide(mk(0.9, 0.85, 0.95), mk(1, 0.9, 1.1))["decision"] == "llama-faster")
check("first token: CI under 1 means BigRig sooner",
      rl.decide(mk(1, 0.9, 1.1), mk(0.58, 0.55, 0.60))["decision_ttft_long"] == "bigrig-first-token-faster")
check("first token: CI across 1 is no-claim", rl.decide(mk(1, 0.9, 1.1), mk(0.95, 0.85, 1.05))["decision_ttft_long"] == "no-claim")

print("8. run_extra: growth from the run's own start")
check("own growth, not growth since the level started",
      rl.run_extra({"used_gb": 16.0}, {"used_gb": 19.5}) == 3.5)

print("9. settled, mac_state_kill, comparison, wait_group")
check("5 readings within 0.25 GB have settled", rl.settled([15.9, 12.0, 6.1, 5.5, 5.45, 5.4, 5.42, 5.41]))
check("a falling series has not settled", not rl.settled([15.9, 14.0, 12.1, 9.0, 7.2, 6.0]))
check("fewer than 5 readings have not settled", not rl.settled([5.4, 5.4, 5.4, 5.4]))
check("an engine's own memory kill is not the Mac's state", not rl.mac_state_kill("extra RAM 11.38 GB"))
check("swap, pressure and power are", all(rl.mac_state_kill(k) for k in ("swap grew 1.2 GB", "memory pressure critical", "power left AC")))
sc = [{"round": rd, "config": c, "result": {"decode_tok_s": v + rd % 2}} for rd in range(1, 13) for c, v in (("b", 16.0), ("l", 8.0))]
cmp_ok = rl.comparison(sc, {}, "b", "l", "decode_tok_s")
check("a comparison with both settings raced has a ratio", cmp_ok["outcome"] == "raced" and 1.8 < cmp_ok["ratio"] < 2.2, cmp_ok)
cmp_drop = rl.comparison(sc, {"l": 3}, "b", "l", "decode_tok_s")
check("a dropped setting makes its comparison failed-mid-race, no ratio",
      cmp_drop == {"outcome": "failed-mid-race", "config": "l", "round": 3}, cmp_drop)
g = subprocess.Popen(["sleep", "1.5"], start_new_session=True)
t0 = time.time()
waited = rl.wait_group(g.pid)
g.wait()
t1 = time.time()
check("wait_group(0) returns at once and signals nothing (0 would mean this process's own group)",
      rl.wait_group(0, limit_s=0.5) == 0.0 and time.time() - t1 < 0.1)
check("wait_group on this process's own group returns at once", rl.wait_group(os.getpgrp(), limit_s=0.5) == 0.0)
check("wait_group returns only after the group has exited", time.time() - t0 >= 1.2 and waited >= 1.0, (time.time() - t0, waited))

print("10. main() end to end with stand-ins: lingering memory, a setting dropped mid-race, Mac state")
ROWS = [{"text": t + " " + " ".join(f"w{i}" for i in range(70)), "tokens": 80, "ttft_s": 1.0, "decode_tokens": 79,
         "decode_s": 1.0, "prompt_tokens": 30, "mlx_prompt_tokens": 30} for t in ("heat flows", "def fib(n):", "at 9:40 the train")]
SPEED = {"bigrig-6.1": (16.0, 9.5), "bigrig-7.5": (17.0, 9.6), "bigrig-9.0": (17.2, 9.7), "llama-cmoe-t4": (5.9, 108.0),
         "llama-cmoe-t8": (6.0, 109.0), "llama-ngl0-t8": (8.8, 125.0), "llama-ncmoe34-t4": (6.5, 98.0),
         "llama-ncmoe34-t8": (6.7, 99.0), "llama-ncmoe28-t4": (4.7, 89.0), "llama-ncmoe28-t8": (5.2, 90.0)}


def run_main(own, linger_gb=10.0, kill_in_race=None, mac_kill_in_race=None):
    """own: GB of a run's own growth per config (default 4.0). After a killed run, memory stays
    `linger_gb` higher for 3 readings. kill_in_race: (config, round) whose run blows the memory
    limit. mac_kill_in_race: (config, round) that triggers critical pressure."""
    work = tempfile.mkdtemp(prefix="race_llamacpp_test_")
    state = {"base": 5.4, "run": None, "linger": 0, "mac": False}
    waits = []
    REAL = rl.subprocess.Popen

    class FakeProc:
        def __new__(cls, cmd, *x, **kw):
            if "--worker" not in cmd:
                return REAL(cmd, *x, **kw)
            return super().__new__(cls)

        def __init__(self, cmd, *x, **kw):
            a = cmd[2:]
            self.out = a[a.index("--out") + 1]
            tag = os.path.basename(self.out)
            self.name = tag.split("-", 2)[2][:-5] if tag.startswith("race-r") else tag[len("sweep-"):-5]
            self.rd = int(tag[6:8]) if tag.startswith("race-r") else -1
            self.extra = own.get(self.name, 4.0)
            self.pid = 40000 + len(waits) + int(time.time() * 1000) % 1000
            if kill_in_race == (self.name, self.rd):
                self.extra = 11.5
            state["mac"] = mac_kill_in_race == (self.name, self.rd)
            state["run"], self.polls, self.returncode = self, 0, None

        def poll(self):
            self.polls += 1
            if self.polls < 3:
                return None
            dec, tl = SPEED[self.name]
            json.dump({"engine": "bigrig" if self.name.startswith("bigrig") else "llama",
                       "rows": [dict(r, decode_tokens=dec) for r in ROWS],
                       "long": {"ttft_s": tl, "prompt_tokens": 1771, "mlx_prompt_tokens": 1771}, "decode_tok_s": dec,
                       "ttft_s": 1.0, "ttft_long_s": tl, "peak_mem_gb": 1.0, "balloon_req_gb": 5.0, "balloon_start_gb": 5.0,
                       "balloon_end_gb": 5.0, "modules_outside_arm": []}, open(self.out, "w"))
            self.returncode, state["run"] = 0, None
            return 0

        def wait(self, timeout=None):
            state["run"], state["linger"], self.returncode = None, 3, -15
            return -15

    def fake_state():
        run = state["run"]
        if run is None and state["linger"] > 0:
            state["linger"] -= 1
            used = state["base"] + linger_gb
        else:
            used = state["base"] + (run.extra if run else 0.0)
        return {"ac_power": True, "swap_used_gb": 0.0, "pressure": 4 if (run and state["mac"]) else 1, "used_gb": used}

    saved = (rl.subprocess.Popen, rl.mac_state, rl.time.sleep, rl.os.killpg, rl.wait_group,
             rl.ct.scratch_home, rl.ct.remove_home, rl.ct.engine_reads_blob)
    rl.subprocess.Popen, rl.mac_state, rl.time.sleep = FakeProc, fake_state, (lambda s: None)
    rl.os.killpg, rl.wait_group = (lambda pid, sig: None), (lambda pgid, limit_s=60: (waits.append(pgid), 0.0)[1])
    rl.ct.scratch_home, rl.ct.remove_home = (lambda root: os.path.join(work, "home")), (lambda h: None)
    rl.ct.engine_reads_blob = lambda arm, env, model=None: True
    os.environ["LAB_RESULTS"], os.environ["LAB_RUN_DIR"] = os.path.join(work, "results.json"), work
    sys.argv, code = ["race_llamacpp.py", "--balloon-gb", "5"], None
    try:
        rl.main()
    except SystemExit as e:
        code = e.code
    finally:
        (rl.subprocess.Popen, rl.mac_state, rl.time.sleep, rl.os.killpg, rl.wait_group,
         rl.ct.scratch_home, rl.ct.remove_home, rl.ct.engine_reads_blob) = saved
    res = json.load(open(os.path.join(work, "results.json")))
    res["_waits"] = waits
    return res, code


heavy = {"llama-ncmoe34-t4": 11.3, "llama-ncmoe34-t8": 11.4}
r, code = run_main(heavy)
sw = r["sweep"]
check("the setting after a killed one is measured from settled memory, so it is killed too",
      sw["llama-ncmoe34-t8"]["killed"] is not None and sw["llama-ncmoe34-t8"]["used_before_gb"] < 6.0,
      (sw["llama-ncmoe34-t8"].get("killed"), sw["llama-ncmoe34-t8"].get("used_before_gb")))
check("...settling waited at least the 5 readings", sw["llama-ncmoe34-t8"]["settle_s"] >= 0 and sw["llama-ncmoe34-t8"]["settled"])
n_runs = len([x for x in list(r["sweep"].values()) + r["race"] if "tag" in x])
check("main waits for each run's process group to exit, once per run", len(r["_waits"]) == n_runs and len(set(r["_waits"])) == n_runs,
      (len(r["_waits"]), n_runs))
check("neither heavy setting is raced", not {"llama-ncmoe34-t4", "llama-ncmoe34-t8"} & set(r["race_configs"]), r["race_configs"])
check("the level completes with both comparisons raced", code is None and r["decode"]["outcome"] == "raced"
      and r["ttft_long"]["outcome"] == "raced", (code, r.get("stopped_reason")))
r, code = run_main({}, kill_in_race=("llama-ncmoe28-t4", 4))   # llama.cpp's fastest first-token setting here
check("a raced setting killed for its own memory is dropped, not a stop", code is None and r["dropped"] == {"llama-ncmoe28-t4": 4},
      (code, r.get("dropped"), r.get("stopped_reason")))
check("...its comparison is failed-mid-race", r["decision_ttft_long"] == "failed-mid-race"
      and r["ttft_long"] == {"outcome": "failed-mid-race", "config": "llama-ncmoe28-t4", "round": 4}, r.get("ttft_long"))
check("...the other comparison is still decided", r["decode"]["outcome"] == "raced" and r["decision"] == "bigrig-faster",
      (r.get("decode"), r.get("decision")))
check("...and the dropped setting is not run again", not any(x["config"] == "llama-ncmoe28-t4" and x["round"] > 4 for x in r["race"]))
r, code = run_main({}, mac_kill_in_race=("llama-ngl0-t8", 2))
check("critical memory pressure in the race stops the level", code == 3 and "pressure" in str(r.get("stopped_reason")), r.get("stopped_reason"))

print("11. the card's constants")
check("card id", rl.CARD == "llamacpp-race-today-3", rl.CARD)
check("main arm is today's engine", rl.BIGRIG_COMMITS["main"] == "68175eac2300caf7b61131aa07ccd6073f97248a")
check("12 scored rounds", rl.RACE_ROUNDS == 12)

print()
if FAIL:
    print(f"{len(FAIL)} FAILED: {FAIL}")
    sys.exit(1)
print("ALL TESTS PASSED")
