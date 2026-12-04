"""Batched generation -- tested against mlx_lm serving each prompt alone.

WHY THIS FILE EXISTS
    generate_batch gave every layer a BatchKVCache. Qwen3.6 is a hybrid (qwen3_5 in mlx_lm):
    three of every four layers are linear attention and keep their state in an ArraysCache, so
    the first such layer raised "'BatchKVCache' object is not subscriptable" and batching never
    ran on the model BigRig is benchmarked on. The server caught the error and quietly served
    every request one at a time.

THE ORACLE IS NOT THE CODE UNDER TEST
    Each row of a batch is compared token for token with mlx_lm's own generate_step run on that
    prompt alone, with the caches mlx_lm builds for itself. Tiny models with random weights in
    float32, so no download is needed and the top-1/top-2 margins are far above the reduction-
    order noise that makes bfloat16 batches differ (see Session.stream_batch).

    Prompts of different lengths, so rows are left-padded: if the padding leaked into either the
    attention or the recurrent state, the short rows would diverge from the oracle. A prefill
    step smaller than the prompts, so the recurrent state is carried across prefill chunks.

    Three layouts: Qwen3.6's hybrid, OLMoE's attention-only (no make_cache), and gpt-oss's
    sliding window shorter than the prompts. Tokens are checked, then the logits themselves,
    because a small padding leak can leave greedy tokens unchanged. Cache kinds that are not
    handled must be refused by name, so the server serves them one at a time.
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import mlx.core as mx                                                     # noqa: E402
from mlx_lm.generate import generate_step                                 # noqa: E402
from mlx_lm.models import gpt_oss, olmoe, qwen3_5_moe                     # noqa: E402
from mlx_lm.models.cache import (ArraysCache, BatchKVCache,               # noqa: E402
                                 BatchRotatingKVCache, CacheList, KVCache,
                                 RotatingKVCache, make_prompt_cache)

from bigrig_engine import batch as bb                                     # noqa: E402

FAIL = []


def check(n, c, d=""):
    (print(f"  PASS  {n}") if c else (FAIL.append(n), print(f"  FAIL  {n}  {d}")))


def hybrid_model():
    """Qwen3.6's architecture, shrunk: 8 layers, every 4th full attention, 8 experts top-2."""
    mx.random.seed(0)
    text = dict(model_type="qwen3_5_moe_text", hidden_size=64, intermediate_size=128,
                num_hidden_layers=8, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                vocab_size=101, linear_num_value_heads=4, linear_num_key_heads=2,
                linear_key_head_dim=16, linear_value_head_dim=16, linear_conv_kernel_dim=4,
                full_attention_interval=4, num_experts=8, num_experts_per_tok=2,
                moe_intermediate_size=32, shared_expert_intermediate_size=32,
                rope_parameters={"rope_type": "default", "rope_theta": 10000.0,
                                 "partial_rotary_factor": 0.25, "mrope_section": [1, 1, 0]})
    m = qwen3_5_moe.Model(qwen3_5_moe.ModelArgs(model_type="qwen3_5_moe", text_config=text))
    mx.eval(m.parameters())
    return m


def attention_model():
    """OLMoE's architecture, shrunk: attention only, and no make_cache of its own."""
    mx.random.seed(1)
    m = olmoe.Model(olmoe.ModelArgs(model_type="olmoe", hidden_size=64, num_hidden_layers=3,
                                    intermediate_size=64, num_attention_heads=4,
                                    rms_norm_eps=1e-5, vocab_size=101, num_key_value_heads=4,
                                    num_experts=8, num_experts_per_tok=2))
    mx.eval(m.parameters())
    return m


def window_model():
    """gpt-oss's architecture, shrunk: sliding-window (4 tokens) and full layers alternating."""
    mx.random.seed(2)
    m = gpt_oss.Model(gpt_oss.ModelArgs(
        num_hidden_layers=4, num_local_experts=4, num_experts_per_tok=2, vocab_size=101,
        hidden_size=64, intermediate_size=64, head_dim=16, num_attention_heads=4,
        num_key_value_heads=2, sliding_window=4, rope_theta=10000,
        layer_types=["sliding_attention", "full_attention"] * 2))
    mx.eval(m.parameters())
    return m


def alone(model, prompt, n):
    """mlx_lm's own greedy generation for one prompt: the oracle."""
    out = []
    for tok, _ in generate_step(mx.array(prompt), model, max_tokens=n):
        out.append(int(tok))
    return out


def batched(model, prompts, n, step):
    try:
        return bb.generate_batch(model, prompts, n, prefill_step=step), None
    except Exception as e:                    # a crash is a failed check, not a crashed suite
        return None, f"{type(e).__name__}: {e}"


PROMPTS = [[5, 17, 3, 44, 90, 12, 7, 61, 2], [33, 8, 71, 19], [64, 1, 50, 23, 9, 88]]
N = 10

print("=" * 84)
print("1. A HYBRID MODEL (QWEN3.6'S LAYOUT) BATCHES, AND EVERY ROW MATCHES IT SERVED ALONE")
print("=" * 84)
hm = hybrid_model()
kinds = {type(c).__name__ for c in hm.make_cache()}
check("the tiny model really is hybrid (linear + full attention caches)",
      kinds == {"ArraysCache", "KVCache"}, str(kinds))
ref = [alone(hm, p, N) for p in PROMPTS]
check("the oracle produced full replies", all(len(r) == N for r in ref), str(ref))
got, err = batched(hm, PROMPTS, N, step=3)
check("batch of 3, mixed lengths, prefill in steps of 3: runs", err is None, err or "")
for i, p in enumerate(PROMPTS):
    check(f"  row {i} ({len(p)}-token prompt) == mlx_lm alone", got is not None and got[i] == ref[i],
          f"{got[i] if got else None} vs {ref[i]}")
got1, err1 = batched(hm, PROMPTS[1:2], N, step=128)
check("batch of 1 == mlx_lm alone", err1 is None and got1 == [ref[1]], err1 or str(got1))
got2, err2 = batched(hm, [PROMPTS[1], PROMPTS[1]], N, step=128)
check("two identical prompts give identical rows",
      err2 is None and got2[0] == got2[1] == ref[1], err2 or str(got2))
lim, errl = batched(hm, PROMPTS, [3, N, 1], step=4)
check("per-row limits are honoured", errl is None and [len(r) for r in lim] == [3, N, 1]
      and lim[0] == ref[0][:3] and lim[1] == ref[1] and lim[2] == ref[2][:1], errl or str(lim))

caches = bb._batch_caches(hm, [2, 0, 1])
check("linear layers get an ArraysCache that knows the padding",
      all(isinstance(c, ArraysCache) and c.left_padding.tolist() == [2, 0, 1]
          for c, l in zip(caches, hm.layers) if l.is_linear))
check("full-attention layers get a BatchKVCache",
      all(isinstance(c, BatchKVCache) for c, l in zip(caches, hm.layers) if not l.is_linear))

print()
print("=" * 84)
print("2. AN ATTENTION-ONLY MODEL WITH NO make_cache STILL BATCHES THE OLD WAY")
print("=" * 84)
am = attention_model()
check("the tiny model has no make_cache of its own", not hasattr(am, "make_cache"))
aref = [alone(am, p, N) for p in PROMPTS]
agot, aerr = batched(am, PROMPTS, N, step=3)
check("batch of 3, mixed lengths: runs", aerr is None, aerr or "")
for i, p in enumerate(PROMPTS):
    check(f"  row {i} ({len(p)}-token prompt) == mlx_lm alone",
          agot is not None and agot[i] == aref[i], f"{agot[i] if agot else None} vs {aref[i]}")
check("every layer gets a BatchKVCache",
      all(isinstance(c, BatchKVCache) for c in bb._batch_caches(am, [0, 1])))

print()
print("=" * 84)
print("3. A SLIDING-WINDOW MODEL (GPT-OSS'S LAYOUT) BATCHES, WINDOW SHORTER THAN THE PROMPTS")
print("=" * 84)
gm = window_model()
gkinds = [type(c).__name__ for c in gm.make_cache()]
check("the tiny model has sliding-window layers", "RotatingKVCache" in gkinds, str(gkinds))
WPROMPTS = PROMPTS + [[4, 9, 16, 25, 36, 49, 64, 81, 100, 3, 7]]      # 11 tokens > window of 4
wref = [alone(gm, p, 12) for p in WPROMPTS]
for step in (3, 128):
    wgot, werr = batched(gm, WPROMPTS, 12, step=step)
    check(f"batch of 4, prefill step {step}: every row == mlx_lm alone",
          werr is None and wgot == wref, werr or f"{wgot} vs {wref}")
check("sliding-window layers get a BatchRotatingKVCache",
      all(isinstance(c, BatchRotatingKVCache) for c, k in zip(bb._batch_caches(gm, [0, 1]), gkinds)
          if k == "RotatingKVCache"))

print()
print("=" * 84)
print("4. THE NUMBERS, NOT JUST THE TOKENS: LAST-POSITION LOGITS EQUAL THE MODEL RUN ALONE")
print("=" * 84)
# Greedy tokens survive a small padding leak (0.00065-0.002 in the logits on a tiny mamba did not
# flip one). The logits show it. A batch changes the matmul shapes and so the float32 reduction
# order, which moves logits by ~5e-7 with no leak at all; 1e-4 sits >100x above that noise and
# below the smallest leak seen. The reinjected-padding mutants land far above it.
TOL = 1e-4
for name, m in (("hybrid", hm), ("attention-only", am), ("sliding-window", gm)):
    toks, pads, _ = bb._pad_left(PROMPTS, 0)
    lb = m(toks, cache=bb._batch_caches(m, pads))[:, -1, :]
    worst = 0.0
    for i, p in enumerate(PROMPTS):
        la = m(mx.array(p)[None], cache=make_prompt_cache(m))[0, -1, :]
        worst = max(worst, mx.abs(lb[i] - la).max().item())
    check(f"{name}: max |batched - alone| over 3 rows {worst:.1e} < {TOL:.0e}", worst < TOL,
          f"{worst:.3e}")

print()
print("=" * 84)
print("5. WHAT IS NOT HANDLED IS REFUSED BY NAME, SO THE SERVER SERVES IT ONE AT A TIME")
print("=" * 84)


class _Fake:
    """A model whose make_cache returns `caches`, from a module NOT known to mask padding."""
    layers = [object()]

    def __init__(self, caches):
        self.caches = caches

    def make_cache(self):
        return self.caches


for label, caches, needle in (
        ("recurrent layers that ignore padding (mamba, rwkv7, ...)", [ArraysCache(2)], "padding"),
        ("a sliding window that keeps its first tokens", [RotatingKVCache(8, keep=4)],
         "RotatingKVCache"),
        ("a list of caches in one layer", [CacheList(KVCache(), KVCache())], "CacheList")):
    try:
        bb._batch_caches(_Fake(caches), [0])
        check(f"refused: {label}", False, "no error raised")
    except ValueError as e:
        check(f"refused: {label}", needle in str(e), str(e))

print()
print("=" * 84)
print("ALL TESTS PASSED" if not FAIL else f"{len(FAIL)} FAILURES: " + ", ".join(FAIL))
print("=" * 84)
sys.exit(1 if FAIL else 0)
