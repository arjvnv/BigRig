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
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import mlx.core as mx                                                     # noqa: E402
from mlx_lm.generate import generate_step                                 # noqa: E402
from mlx_lm.models import olmoe, qwen3_5_moe                              # noqa: E402
from mlx_lm.models.cache import (ArraysCache, BatchKVCache,               # noqa: E402
                                 RotatingKVCache)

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
print("3. A CACHE KIND THAT IS NOT HANDLED IS REFUSED BY NAME, NOT RUN WRONGLY")
print("=" * 84)
# A sliding-window cache given a plain BatchKVCache would attend past its window and answer
# wrongly with no error. Refusing sends the server to its one-at-a-time fallback instead.


class _Sliding:
    layers = [object()]

    def make_cache(self):
        return [RotatingKVCache(max_size=8)]


try:
    bb._batch_caches(_Sliding(), [0])
    check("RotatingKVCache is refused", False, "no error raised")
except ValueError as e:
    check("RotatingKVCache is refused, naming the cache", "RotatingKVCache" in str(e), str(e))

print()
print("=" * 84)
print("ALL TESTS PASSED" if not FAIL else f"{len(FAIL)} FAILURES: " + ", ".join(FAIL))
print("=" * 84)
sys.exit(1 if FAIL else 0)
