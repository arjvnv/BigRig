"""Checks for bench/race_llamacpp.py's pure parts: setting choice, round order, pairing, health, decision.

WHAT THESE GUARD
    Card llamacpp-race-today-2 measures extra RAM from each run's own start and races only sweep
    settings at least 1 GB under the limit. Like -today-1, it races each engine's fastest-decode setting AND its fastest
    long-prompt first-token setting, pairs decode on the first and first-token time on the second,
    and runs at a balloon of 5 GB or 0. Each check below fails if one of those rules is broken
    (verified by reinjecting each bug; see the card).

Run: .venv/bin/python tests/test_race_llamacpp.py
"""
import importlib.util
import math
import os
import sys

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

print("9. the card's constants")
check("card id", rl.CARD == "llamacpp-race-today-2", rl.CARD)
check("main arm is today's engine", rl.BIGRIG_COMMITS["main"] == "68175eac2300caf7b61131aa07ccd6073f97248a")
check("12 scored rounds", rl.RACE_ROUNDS == 12)

print()
if FAIL:
    print(f"{len(FAIL)} FAILED: {FAIL}")
    sys.exit(1)
print("ALL TESTS PASSED")
