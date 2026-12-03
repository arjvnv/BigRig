"""Race for card `popular-engines-race-2`: BigRig against llama.cpp and Ollama, each as a user runs it.

WHY THIS RACE
    llamacpp-race-today-3 races BigRig against llama.cpp with llama.cpp tuned (its best of seven
    settings). Most people never tune: they run `llama-server -m model.gguf` or Ollama with its
    defaults. This race measures what those users get, on the same Mac, model, prompts and timing
    rule, on this 24 GB Mac as it is (--balloon-gb 0) and nowhere else.

WHY 24 GB ONLY, AND WHY NO RAM CAP (card -1 was voided by its plumbing trial, 2026-12-03)
    llama.cpp 0.9.0 and Ollama size themselves to the GPU memory limit of the real machine, so a
    balloon cannot show them a 16 GB Mac. And a per-run RAM cap below what an engine takes at its
    defaults measures whether it fit the cap, not what a user gets. Each engine here uses what it
    chooses; a run is stopped only for the Mac's safety (critical pressure, runaway swap) or time.

ENGINES (each a fresh process per run)
    bigrig          today's main (68175ea), packed blob, as a user runs it here: no budget flag
                    (its default, 35% of installed memory).
    llama-default   llama-server 0.9.0 with only -c 4096 -np 1 --no-webui: every other setting is
                    llama.cpp's default (GPU layers, threads, mmap, repacking, flash attention).
    ollama-default  `ollama serve` 0.40.19 with no environment settings, on a model created from
                    the same GGUF with one line, PARAMETER num_ctx 4096. Plain `ollama serve`, not
                    the Homebrew service, which adds OLLAMA_FLASH_ATTENTION=1 and q8_0 KV cache.
    The context is set to 4096 tokens everywhere so the long prompt (1,771 tokens) is never cut.

SAME INPUT, SAME TIMING
    The prompts, rendering, greedy settings and the timing rule are race_llamacpp's: the MLX
    tokenizer renders the chat text (thinking off), the GGUF engines get it raw, and their prompt
    token counts must equal MLX's. Decode tok/s = tokens advanced between the first and last
    streamed token over the wall time between them.

ROUNDS AND HEALTH
    Round 0 is a discarded warm-up and the load check: an engine that fails it (refuses to load,
    crashes, drives memory pressure critical, swaps more than 4 GB, times out, or answers badly)
    did not run, and no ratio is computed for it. Rounds 1-12 run every engine that passed, in an
    order rotated each round. A competitor that fails a scored round is dropped (failed-mid-race,
    no ratio). A BigRig failure stops the level; so does the Mac's own state (power off AC, or
    memory pressure that does not return to normal before a run).

MEMORY
    Before every run: the previous run's processes gone (race_llamacpp.wait_group), memory pressure
    back to normal (at most PRESSURE_WAIT_S polls), then memory in use settled
    (race_llamacpp.settle_memory). During a run, each second: critical pressure, swap more than
    SWAP_RUN_MAX_GB above the run's own start, or 900 s kills the run, and it is that engine's
    failure. There is no RAM cap: extra RAM and swap growth are recorded, not judged.

ESTIMATOR
    For each competitor C: BigRig/C decode ratio = exp(mean over rounds of
    ln(BigRig decode tok/s) - ln(C decode tok/s)) with a 95% t interval over the 12 rounds; the
    same on long-prompt time to first token. Bars as race_llamacpp.decide.
"""
import argparse
import atexit
import http.client
import importlib.util
import json
import os
import signal
import statistics
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


rl = _load("race_llamacpp", os.path.join(ROOT, "bench", "race_llamacpp.py"))
CARD = "popular-engines-race-2"
ESTIMATOR_ID = rl.ESTIMATOR_ID
BIGRIG_COMMIT = rl.BIGRIG_COMMITS["main"]
LLAMA_DEFAULT_COMMON = ["-c", "4096", "-np", "1", "--no-webui"]
OLLAMA = "/opt/homebrew/bin/ollama"
OLLAMA_VERSION = "0.40.19"
OLLAMA_PORT = 18934
OLLAMA_MODEL = "bigrig-race/qwen36-35b-a3b-ud-q4kxl"
GGUF_SHA256 = "707a55a8a4397ecde44de0c499d3e68c1ad1d240d1da65826b4949d1043f4450"
CTX = 4096
BIGRIG_BUDGET = {0.0: None}                 # level (balloon GB) -> budget; 24 GB only (see docstring)
ENGINES = ["bigrig", "llama-default", "ollama-default"]
COMPETITORS = ["llama-default", "ollama-default"]
RACE_ROUNDS = 12
MAC_STATE_KILLS = ("power left AC", "memory pressure not normal before the run")
SWAP_RUN_MAX_GB = 4.0                       # swap growth within one run that kills it (safety, not a rule of the race)
PRESSURE_WAIT_S = 180                       # polls (1 s) waiting for pressure to return to normal before a run


# ---------------------------------------------------------------- pure parts (tested)

def round_engines(alive: list, rd: int) -> list:
    """Every live engine once, rotated by round (race_llamacpp.round_order)."""
    return rl.round_order(alive, rd) if alive else []


def mac_state_kill(killed) -> bool:
    """A stop caused by the Mac itself (power off AC, or pressure still raised before a run starts),
    which stops the level, as opposed to what happens during an engine's run (critical pressure,
    swap, timeout, crash), which is that engine's failure."""
    return bool(killed) and any(str(killed).startswith(k) for k in MAC_STATE_KILLS)


def ollama_prompt_tokens(final: dict):
    """Prompt tokens Ollama read: evaluated plus served from its prompt cache. None if absent."""
    if final.get("prompt_eval_count") is None:
        return None
    return int(final["prompt_eval_count"]) + int(final.get("prompt_eval_cached_count") or 0)


def outcomes(alive_after_r0: list, dropped: dict, scored: list) -> dict:
    """Per competitor: 'did-not-run', 'failed-mid-race' or the paired decode and first-token
    results against BigRig with the registered decisions."""
    out = {}
    for c in COMPETITORS:
        if c not in alive_after_r0:
            out[c] = {"outcome": "did-not-run"}
        elif c in dropped:
            out[c] = {"outcome": "failed-mid-race", "round": dropped[c]}
        else:
            b, o = rl.pair_rows(scored, "bigrig", c)
            dec, ttft = rl.paired(b, o, "decode_tok_s"), rl.paired(b, o, "ttft_long_s")
            out[c] = {"outcome": "raced", "decode": dec, "ttft_long": ttft, **rl.decide(dec, ttft)}
    return out


# ---------------------------------------------------------------- workers

def worker_llama_default(out: str, balloon_gb: float):
    rl.LLAMA_COMMON = list(LLAMA_DEFAULT_COMMON)   # this worker process only: llama.cpp's defaults
    return rl.worker_llama([], out, balloon_gb)


def _ollama_req(method, path, body=None, timeout=rl.RUN_TIMEOUT_S):
    conn = http.client.HTTPConnection("127.0.0.1", OLLAMA_PORT, timeout=timeout)
    conn.request(method, path, json.dumps(body) if body is not None else None,
                 {"Content-Type": "application/json"})
    return conn, conn.getresponse()


def ollama_events(prompt: str, n: int, final: dict):
    """Stream /api/generate raw; yields (text, tokens so far), one token per chunk."""
    conn, resp = _ollama_req("POST", "/api/generate", {
        "model": OLLAMA_MODEL, "prompt": prompt, "raw": True, "stream": True,
        "options": {"temperature": 0.0, "top_k": 1, "seed": 0, "num_predict": n}})
    if resp.status != 200:
        raise RuntimeError(f"ollama HTTP {resp.status}: {resp.read()[:300]!r}")
    g = 0
    for raw in resp:
        line = raw.decode("utf-8", "replace").strip()
        if not line:
            continue
        ev = json.loads(line)
        if ev.get("error"):
            raise RuntimeError(f"ollama: {ev['error']}")
        if not ev.get("done"):
            g += 1                      # one chunk per generated token; checked against eval_count
        else:
            final.update({k: ev.get(k) for k in ("eval_count", "prompt_eval_count",
                                                 "prompt_eval_cached_count", "done_reason")})
        yield ev.get("response", ""), g
    conn.close()


def worker_ollama(out: str, balloon_gb: float):
    cdc = rl._load("climb_decode", os.path.join(ROOT, "bench", "climb_decode.py"))
    from bigrig_engine.calibrate import phys_footprint_gb
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(rl.MODEL)

    def render(content):
        return tok.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)

    env = {k: v for k, v in os.environ.items() if not k.startswith("OLLAMA_")}
    env["OLLAMA_HOST"] = f"127.0.0.1:{OLLAMA_PORT}"
    balloon, b0 = cdc.start_balloon(balloon_gb) if balloon_gb > 0 else (None, 0.0)
    srv, peak = None, None
    try:
        t0 = time.perf_counter()
        srv = subprocess.Popen([OLLAMA, "serve"], env=env, stdin=subprocess.DEVNULL,
                               stdout=open(out + ".server.log", "w"), stderr=subprocess.STDOUT)
        while True:
            if srv.poll() is not None:
                raise RuntimeError(f"ollama serve exited {srv.returncode} while starting")
            try:
                c, r = _ollama_req("GET", "/api/version", timeout=2)
                if r.status == 200:
                    version = json.loads(r.read()).get("version")
                    c.close()
                    break
            except OSError:
                pass
            time.sleep(0.5)
        if version != OLLAMA_VERSION:
            raise RuntimeError(f"ollama is {version}, not {OLLAMA_VERSION}")
        c, r = _ollama_req("POST", "/api/generate", {"model": OLLAMA_MODEL, "stream": False})
        body = r.read()
        c.close()
        if r.status != 200:
            raise RuntimeError(f"ollama load HTTP {r.status}: {body[:300]!r}")
        load_s = time.perf_counter() - t0
        pids = process_tree(srv.pid)    # the runner child exists once the model is loaded
        peak = rl.Peak(lambda: sum(phys_footprint_gb(p) for p in pids))

        def reply(content, n):
            p, final = render(content), {}
            t = time.perf_counter()
            res = rl.timed(ollama_events(p, n, final), t)
            res.update(prompt=p, prompt_tokens=ollama_prompt_tokens(final), eval_count=final.get("eval_count"),
                       done_reason=final.get("done_reason"),
                       mlx_prompt_tokens=len(tok(p, add_special_tokens=False)["input_ids"]))
            return res

        reply(cdc.WARMUP, rl.MAX_TOKENS)
        rows = [reply(p, rl.MAX_TOKENS) for p in cdc.PROMPTS]
        long = reply(rl.long_prompt(), rl.LONG_MAX_TOKENS)
        b1 = phys_footprint_gb(balloon.pid) if balloon else 0.0
    finally:
        if peak:
            peak.stop()
        if srv and srv.poll() is None:
            srv.terminate()
            try:
                srv.wait(timeout=30)
            except subprocess.TimeoutExpired:
                srv.kill()
        if balloon:
            balloon.stdin.close()
            balloon.wait(timeout=30)
    res = rl.summarise(rows, long, {"engine": "ollama", "version": version, "load_s": round(load_s, 2),
                                    "peak_mem_gb": round(peak.value, 3), "balloon_req_gb": balloon_gb,
                                    "balloon_start_gb": round(b0, 2), "balloon_end_gb": round(b1, 2)})
    json.dump(res, open(out, "w"), indent=1)


def process_tree(pid: int) -> list:
    """A process and its descendants, read once (Ollama runs the model in a child process)."""
    pids, todo = [], [pid]
    while todo:
        p = todo.pop()
        pids.append(p)
        kids = subprocess.run(["pgrep", "-P", str(p)], capture_output=True, text=True).stdout.split()
        todo.extend(int(k) for k in kids)
    return pids


# ---------------------------------------------------------------- setup (once, never timed)

def setup_ollama():
    """Create the Ollama model from the race GGUF. The GGUF's sha256 is known (verified
    2026-11-11), so its blob is hard-linked into Ollama's store under that name first; `ollama
    create` then finds the blob present and does not copy 22 GB. Prints what it did."""
    store = os.path.expanduser("~/.ollama/models/blobs")
    os.makedirs(store, exist_ok=True)
    blob = os.path.join(store, "sha256-" + GGUF_SHA256)
    if not os.path.exists(blob):
        os.link(rl.GGUF, blob)
    print("blob:", blob, "same inode as GGUF:", os.stat(blob).st_ino == os.stat(rl.GGUF).st_ino)
    mf = os.path.join(ROOT, ".lab", "ollama-race.Modelfile")   # .lab is git-excluded
    with open(mf, "w") as f:
        f.write(f"FROM {rl.GGUF}\nPARAMETER num_ctx {CTX}\n")
    env = {k: v for k, v in os.environ.items() if not k.startswith("OLLAMA_")}
    env["OLLAMA_HOST"] = f"127.0.0.1:{OLLAMA_PORT}"
    srv = subprocess.Popen([OLLAMA, "serve"], env=env, stdin=subprocess.DEVNULL,
                           stdout=open(os.path.join(ROOT, ".lab", "ollama-setup.log"), "w"),
                           stderr=subprocess.STDOUT)
    try:
        time.sleep(3)
        r = subprocess.run([OLLAMA, "create", OLLAMA_MODEL, "-f", mf], env=env, capture_output=True, text=True)
        print(r.stdout[-2000:], r.stderr[-2000:])
        print("blob links after create:", os.stat(blob).st_nlink)
    finally:
        srv.terminate()
        srv.wait(timeout=30)


# ---------------------------------------------------------------- orchestration

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", choices=["bigrig", "llama-default", "ollama-default"])
    ap.add_argument("--arm-dir")
    ap.add_argument("--budget")
    ap.add_argument("--out")
    ap.add_argument("--balloon-gb", type=float, default=rl.BALLOON_GB)
    ap.add_argument("--setup-ollama", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="plumbing only: one run per engine; never a result")
    a = ap.parse_args()
    if a.setup_ollama:
        return setup_ollama()
    if a.worker == "bigrig":
        budget = None if a.budget in (None, "default") else float(a.budget)
        return rl.worker_bigrig(a.arm_dir, budget, a.out, a.balloon_gb)
    if a.worker == "llama-default":
        return worker_llama_default(a.out, a.balloon_gb)
    if a.worker == "ollama-default":
        return worker_ollama(a.out, a.balloon_gb)

    res_path = os.environ.get("LAB_RESULTS") or a.out
    work = os.environ.get("LAB_RUN_DIR") or os.path.dirname(os.path.abspath(res_path))
    level = a.balloon_gb
    start = rl.mac_state()
    res = {"estimator_id": ESTIMATOR_ID, "card": CARD, "complete": False, "balloon_gb": level,
           "mac_start": start, "runs": []}

    def save():
        json.dump(res, open(res_path, "w"), indent=1)

    def stop(reason):
        res.update(stopped_reason=reason, mac_end=rl.mac_state())
        save()
        print(f"STOPPED: {reason}", flush=True)
        sys.exit(3)

    if not start["ac_power"]:
        stop("not on AC power")
    if rl.LLAMA_VERSION not in subprocess.run([rl.LLAMA, "--version"], stdout=subprocess.PIPE,
                                              stderr=subprocess.STDOUT, text=True).stdout:
        stop(f"llama-server is not {rl.LLAMA_VERSION}")
    if os.path.getsize(rl.GGUF) != rl.GGUF_BYTES:
        stop("GGUF size changed")
    if level not in BIGRIG_BUDGET:
        stop(f"no registered BigRig budget for balloon {level} GB")
    arm_dir = os.path.realpath(os.path.join(work, "bigrig_arm"))
    os.makedirs(arm_dir)
    tar = subprocess.run(["git", "-C", ROOT, "archive", BIGRIG_COMMIT, "bigrig_engine"],
                         capture_output=True, check=True).stdout
    subprocess.run(["tar", "-x", "-C", arm_dir], input=tar, check=True)
    budget = BIGRIG_BUDGET[level]
    res["bigrig"] = {"commit": BIGRIG_COMMIT, "budget_gb": budget,
                     "engine_tree": rl.sh(["git", "-C", ROOT, "rev-parse", f"{BIGRIG_COMMIT}:bigrig_engine"]).strip()}
    res["llama"] = {"version": rl.LLAMA_VERSION, "flags": LLAMA_DEFAULT_COMMON}
    res["ollama"] = {"version": OLLAMA_VERSION, "model": OLLAMA_MODEL, "num_ctx": CTX}
    home = rl.ct.scratch_home(ROOT)
    atexit.register(rl.ct.remove_home, home)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    env = rl.worker_env(home)
    if not rl.ct.engine_reads_blob(arm_dir, env):
        stop("BigRig would not read the packed blob")
    configs = {"bigrig": ["--worker", "bigrig", "--arm-dir", arm_dir, "--budget", "default" if budget is None else str(budget)],
               "llama-default": ["--worker", "llama-default"], "ollama-default": ["--worker", "ollama-default"]}

    def one(name, tag):
        out = os.path.join(work, tag + ".json")
        pressure_polls = 0
        while rl.mac_state()["pressure"] > 1:
            if pressure_polls >= PRESSURE_WAIT_S:
                return {"engine": name, "tag": tag, "killed": "memory pressure not normal before the run",
                        "exit": None, "pressure_polls": pressure_polls, "unhealthy": ["pressure before the run"]}
            time.sleep(1.0)
            pressure_polls += 1
        before, settle_s, was_settled = rl.settle_memory()
        p = subprocess.Popen([sys.executable, os.path.abspath(__file__), *configs[name], "--balloon-gb", str(level),
                              "--out", out], cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                             stdout=open(out + ".log", "w"), stderr=subprocess.STDOUT, start_new_session=True)
        t0, killed, peak_extra, swap_max = time.time(), None, 0.0, 0.0
        while p.poll() is None:
            time.sleep(1.0)
            st = rl.mac_state()
            peak_extra = max(peak_extra, rl.run_extra(before, st))
            swap_max = max(swap_max, st["swap_used_gb"] - before["swap_used_gb"])
            killed = ("power left AC" if not st["ac_power"] else "memory pressure critical" if st["pressure"] >= 4
                      else f"swap grew {swap_max:.2f} GB in this run" if swap_max > SWAP_RUN_MAX_GB
                      else "timeout" if time.time() - t0 > rl.RUN_TIMEOUT_S else None)
            if killed:
                os.killpg(p.pid, signal.SIGTERM)
                try:
                    p.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid, signal.SIGKILL)
                    p.wait()
                break
        group_s = rl.wait_group(p.pid)
        r = {"engine": name, "tag": tag, "killed": killed, "exit": p.returncode, "wall_s": round(time.time() - t0, 1),
             "pressure_polls": pressure_polls, "used_before_gb": before["used_gb"], "swap_before_gb": before["swap_used_gb"], "settle_s": settle_s, "settled": was_settled, "group_exit_s": group_s, "peak_extra_gb": round(peak_extra, 3),
             "swap_growth_max_gb": round(swap_max, 3)}
        if not killed and p.returncode == 0 and os.path.exists(out):
            r["result"] = json.load(open(out))
            r["unhealthy"] = rl.unhealthy(r["result"])
        else:
            r["unhealthy"] = [killed or f"exit {p.returncode}"]
        line = (f"{tag}: {r['result']['decode_tok_s']} tok/s, ttft {r['result']['ttft_s']} s, long ttft "
                f"{r['result']['ttft_long_s']} s" if "result" in r else f"{tag}: no result")
        print(line + (f"  UNHEALTHY {r['unhealthy']}" if r["unhealthy"] else ""), flush=True)
        return r

    if a.smoke:
        res["smoke"] = [one(e, f"smoke-{e}") for e in ENGINES]
        res["mac_end"] = rl.mac_state()
        save()
        return
    alive, dropped = list(ENGINES), {}
    for rd in range(RACE_ROUNDS + 1):
        for name in round_engines([e for e in alive if e not in dropped], rd):
            r = one(name, f"race-r{rd:02d}-{name}")
            r["round"] = rd
            res["runs"].append(r)
            save()
            if mac_state_kill(r["killed"]):
                stop(f"{r['tag']}: {r['killed']}")
            if r["unhealthy"]:
                if name == "bigrig":
                    stop(f"BigRig run {r['tag']} unhealthy: {r['unhealthy']}")
                if rd == 0:
                    alive.remove(name)
                else:
                    dropped[name] = rd
        if rd == 0:
            res["ran_round0"] = list(alive)
    scored = [{"round": r["round"], "config": r["engine"], "result": r["result"]}
              for r in res["runs"] if r["round"] >= 1 and "result" in r and not r["unhealthy"]]
    res["competitors"] = outcomes(res["ran_round0"], dropped, scored)
    res["by_engine"] = {}
    for e in ENGINES:
        rows = [r for r in res["runs"] if r["engine"] == e and r["round"] >= 1 and "result" in r and not r["unhealthy"]]
        if rows:
            res["by_engine"][e] = {f"median_{k}": round(statistics.median(r["result"][k] for r in rows), 4)
                                   for k in ("decode_tok_s", "ttft_s", "ttft_long_s", "load_s", "peak_mem_gb")}
            res["by_engine"][e].update(n=len(rows), median_peak_extra_gb=round(statistics.median(r["peak_extra_gb"] for r in rows), 3),
                                       max_swap_growth_gb=round(max(r["swap_growth_max_gb"] for r in rows), 3))
    res.update(complete=True, mac_end=rl.mac_state())
    res["swap_growth_gb"] = round(res["mac_end"]["swap_used_gb"] - start["swap_used_gb"], 3)
    save()
    print(json.dumps({"ran_round0": res["ran_round0"], "competitors": res["competitors"]}, indent=1))


if __name__ == "__main__":
    main()
