"""
Benchmark: continuous batching vs naive one-at-a-time serving.

Measures throughput (tokens/sec) and per-request latency (p50/p99) as a
function of concurrent request load, for both engines, using identical
prompts/config so the comparison is apples-to-apples.

Run with: python -m benchmarks.bench
"""
import sys, os, time, json, statistics
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engine.model_backend import LocalRandomBackend
from engine.llm_engine import LLMEngine, NaiveEngine
from engine.types import GenerationConfig


def make_prompts(n, vocab_size, min_len=8, max_len=40, seed=0):
    import random
    rng = random.Random(seed)
    prompts = []
    for _ in range(n):
        length = rng.randint(min_len, max_len)
        # avoid eos token (vocab_size - 1) inside the prompt
        prompts.append([rng.randint(1, vocab_size - 2) for _ in range(length)])
    return prompts


def run_one(engine, prompts, gen_config):
    t0 = time.perf_counter()
    results = engine.generate_batch(prompts, gen_config)
    t1 = time.perf_counter()

    wall_time = t1 - t0
    total_output_tokens = sum(s.num_output_tokens for s in results)
    throughput = total_output_tokens / wall_time if wall_time > 0 else 0

    latencies = [(s.finish_time - s.arrival_time) for s in results if s.finish_time]
    latencies.sort()
    p50 = latencies[len(latencies) // 2] if latencies else 0
    p99 = latencies[int(len(latencies) * 0.99)] if latencies else 0

    ttft = [(s.first_token_time - s.arrival_time) for s in results if s.first_token_time]
    ttft.sort()
    p50_ttft = ttft[len(ttft) // 2] if ttft else 0

    return {
        "wall_time_s": round(wall_time, 3),
        "total_output_tokens": total_output_tokens,
        "throughput_tok_s": round(throughput, 2),
        "latency_p50_s": round(p50, 3),
        "latency_p99_s": round(p99, 3),
        "ttft_p50_s": round(p50_ttft, 3),
    }


def main():
    VOCAB = 1000
    backend = LocalRandomBackend(n_layer=4, n_head=4, n_embd=128, vocab_size=VOCAB)
    gen_config = GenerationConfig(max_new_tokens=20)

    concurrency_levels = [1, 2, 4, 8, 16]
    results = {"naive": [], "continuous_batching": []}

    for n in concurrency_levels:
        prompts = make_prompts(n, VOCAB, seed=42)

        naive = NaiveEngine(backend)
        r_naive = run_one(naive, prompts, gen_config)
        r_naive["concurrency"] = n
        results["naive"].append(r_naive)
        print(f"[naive]  n={n:3d}  throughput={r_naive['throughput_tok_s']:8.2f} tok/s  "
              f"p50_latency={r_naive['latency_p50_s']:.3f}s  p99={r_naive['latency_p99_s']:.3f}s")

        cb_engine = LLMEngine(backend, max_batch_size=8, total_kv_blocks=256, block_size=16, prefill_chunk_size=16)
        r_cb = run_one(cb_engine, prompts, gen_config)
        r_cb["concurrency"] = n
        results["continuous_batching"].append(r_cb)
        print(f"[cbatch] n={n:3d}  throughput={r_cb['throughput_tok_s']:8.2f} tok/s  "
              f"p50_latency={r_cb['latency_p50_s']:.3f}s  p99={r_cb['latency_p99_s']:.3f}s")
        print()

    out_path = os.path.join(os.path.dirname(__file__), "results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved raw results to {out_path}")
    return results


if __name__ == "__main__":
    main()
