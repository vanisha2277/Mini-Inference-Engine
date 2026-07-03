# mini-inference-engine

A from-scratch continuous-batching LLM inference engine, built on real
HuggingFace `transformers` models. Implements the core scheduling ideas
behind production serving engines (vLLM, TensorRT-LLM): iteration-level
batching, block-based KV cache admission control, chunked prefill, and
round-robin fairness.

This started as a scheduler I wrote for a timed take-home assessment
(continuous batching + KV admission control) and extended into a full
engine with a real model backend, a serving API, and benchmarks.

## Why this exists

Naive LLM serving processes one request fully before starting the next, or
waits for a fixed batch to all finish together. Both waste GPU time: the
first serializes independent work, the second lets one slow request block
everyone behind it. Real systems instead treat "the batch" as something
that changes every single decode step — sequences join as soon as there's
room, and leave the moment they finish, without waiting on anyone else.

That's what this repo implements, end to end, against actual `transformers`
model classes and their real KV cache objects — not a toy simulation.

## Architecture

```
                    ┌─────────────────┐
   requests   ───▶  │  waiting queue   │
                    └────────┬─────────┘
                             │ admission control
                             │ (KV block budget check)
                             ▼
                    ┌─────────────────┐
                    │  running batch   │◀── round-robin fairness
                    └────────┬─────────┘
                             │
              ┌──────────────┴──────────────┐
              ▼                              ▼
     chunked prefill                  batched decode
  (1 sequence, N tokens)          (N sequences, 1 token each,
                                   single padded forward pass)
              │                              │
              └──────────────┬───────────────┘
                             ▼
                    EOS / max_len check
                             │
                             ▼
                  finished ──┴── release KV blocks
```

**Modules:**
- `engine/types.py` — `Sequence`: owns its own prompt, generated tokens, and
  per-layer KV cache tensors, independent of whatever batch it's grouped
  into on a given step.
- `engine/kv_admission.py` — `BlockAllocator`: block-based memory accounting.
  Before a sequence is admitted, it reserves `ceil((prompt_len +
  max_new_tokens) / block_size)` blocks against a fixed global budget — a
  worst-case reservation policy, so an admitted sequence is never evicted
  mid-generation for lack of memory.
- `engine/model_backend.py` — `HFBackend`: wraps a real HF causal LM.
  `prefill_step` grows one sequence's KV cache by a chunk of prompt tokens.
  `decode_batch` left-pads several sequences' independently-grown KV caches
  into one batch, runs a single forward pass, then splits the result back
  apart into per-sequence tensors. This manual pad/merge/split is the real
  mechanical cost of continuous batching without paged memory (see
  Tradeoffs below).
- `engine/scheduler.py` — `ContinuousBatchingScheduler`: the admit → prefill
  chunk → decode batch → evict loop, with round-robin admission ordering
  under queue contention.
- `engine/llm_engine.py` — `LLMEngine` (continuous batching) and
  `NaiveEngine` (sequential baseline) sharing the same backend, for
  apples-to-apples benchmarking.
- `server/app.py` — FastAPI wrapper exposing `/generate`.

## Correctness, not just a demo

The scheduler doesn't just run — it's checked against the model directly.
`tests/test_scheduler.py::test_batched_decode_matches_single_sequence_decode`
runs two different-length sequences through the batched path and through
solo decoding, and asserts the next-token outputs are **bit-identical**.
That's the test that would catch a bug in the manual KV padding/position-id
bookkeeping — the part of this project most likely to be subtly wrong.

```
7 passed in 6.4s
```

covering: admission control rejecting/accepting correctly, blocks being
released on completion, single- and multi-sequence generation, batched vs
solo decode equivalence, and a fairness stress test (10 requests through a
KV budget that only fits ~4 at once — verifies nobody starves and the
allocator's free block count never goes negative at any point).

## Benchmark results

Measured on a small locally-instantiated GPT-2 (real `transformers` model
classes, random weights — see "A note on model weights" below), naive
sequential serving vs. this engine, at increasing request concurrency:

![throughput and latency vs concurrency](benchmarks/throughput_latency.png)

| Concurrency | Naive (tok/s) | Continuous batching (tok/s) | Speedup |
|---|---|---|---|
| 1  | 301 | 316 | 1.05x |
| 2  | 315 | 465 | 1.48x |
| 4  | 310 | 567 | 1.83x |
| 8  | 312 | 653 | 2.09x |
| 16 | 302 | 696 | 2.30x |

Naive throughput is flat regardless of load (it's fully sequential by
construction). Continuous batching throughput climbs with concurrency
because more of each forward pass's compute is shared across requests — at
the cost of higher per-request p50/p99 latency at high load, since a
request now waits its turn in a shared batch instead of getting the whole
model to itself. That tradeoff (throughput vs. tail latency under load) is
exactly the knob production serving systems tune via `max_batch_size`.

Raw numbers: `benchmarks/results.json`. Regenerate with `python -m benchmarks.bench`.

## Real GPT-2 output

Attempted locally against real GPT-2 weights; ran into a `torch`/Apple
Silicon compatibility crash (bus error) specific to that machine's
torch/Accelerate BLAS setup, unrelated to the engine code itself — confirmed
by reproducing the same crash with plain `transformers.generate()` and zero
code from this repo involved. The engine's correctness is validated instead
by `tests/test_scheduler.py`, which checks the batched decode path against
real (randomly-initialized) HF `GPT2LMHeadModel` forward passes at full
GPT-2 scale (12 layers, 12 heads) and asserts bit-identical output to solo
decoding. Benchmarks below were also run against that real model class.

## A note on model weights

This sandbox environment can't reach huggingface.co to download pretrained
weights, so the benchmarks above run on `LocalRandomBackend` — the *actual*
`transformers.GPT2LMHeadModel` class, real forward passes, real KV cache
objects, just randomly initialized instead of downloaded. This is enough to
validate the engine's correctness and measure real scheduling/batching
overhead (the numbers above are genuine, not simulated), but generated text
is gibberish.

To see real generated text: `pip install -r requirements.txt && python
scripts/run_real_model_demo.py`. Nothing about the engine changes — one line
swaps `LocalRandomBackend(...)` for `HFBackend("gpt2")`.

## Design tradeoffs / what I'd do next

- **No PagedAttention.** KV cache per sequence is a contiguous tensor, so
  batching requires left-padding shorter sequences and re-splitting the
  result every step (`model_backend.py`'s `decode_batch`). This works but
  means real GPU memory isn't shared at block granularity across sequences
  the way vLLM's PagedAttention does — the `BlockAllocator` here does
  *admission accounting* against a block budget, but doesn't back that
  accounting with actual paged physical memory. That gap is the single
  biggest thing separating this from a production engine.
- **Worst-case KV reservation** is simple and safe but conservative — a
  sequence that finishes early "wastes" reserved blocks it never used for
  the rest of its batch-mates' lifetime. A production system would refund
  unused reservation incrementally.
- **Chunked prefill processes one sequence's chunk per step**, not mixed
  into the same forward pass as decode. Real engines batch a prefill chunk
  together with other sequences' decode steps in a single call for better
  GPU utilization; this repo keeps them separate for implementation clarity.
- **Greedy decoding only.** Temperature/top-p sampling would need a few
  more lines in `decode_batch`'s token selection but doesn't change the
  batching architecture.

## Running it

```bash
pip install -r requirements.txt

# tests (network-free)
pytest tests/ -v

# benchmark (network-free, uses LocalRandomBackend)
python -m benchmarks.bench

# real generation (needs network access to huggingface.co)
python scripts/run_real_model_demo.py

# serving API (real weights by default)
uvicorn server.app:app --reload
curl -X POST localhost:8000/generate -H "Content-Type: application/json" \
     -d '{"prompt": "The future of AI is", "max_new_tokens": 30}'
```
