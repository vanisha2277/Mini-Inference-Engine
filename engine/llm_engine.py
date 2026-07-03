"""
High-level entry points:

  - LLMEngine: continuous-batching engine (backend + scheduler wired together).
  - NaiveEngine: processes requests strictly one-at-a-time, start to finish,
    before starting the next. This is the "before" picture -- what serving
    looks like without any of the scheduling machinery in this repo. It
    exists purely so benchmarks/bench.py has an honest baseline to compare
    against.
"""
from typing import List, Optional
import time

from .types import Sequence, GenerationConfig
from .scheduler import ContinuousBatchingScheduler


class LLMEngine:
    def __init__(self, backend, max_batch_size: int = 8, total_kv_blocks: int = 512,
                 block_size: int = 16, prefill_chunk_size: int = 32):
        self.backend = backend
        self.scheduler = ContinuousBatchingScheduler(
            backend,
            max_batch_size=max_batch_size,
            total_kv_blocks=total_kv_blocks,
            block_size=block_size,
            prefill_chunk_size=prefill_chunk_size,
        )

    def add_request(self, prompt_token_ids: List[int], gen_config: Optional[GenerationConfig] = None) -> Sequence:
        seq = Sequence(prompt_token_ids=prompt_token_ids, gen_config=gen_config or GenerationConfig())
        self.scheduler.add_request(seq)
        return seq

    def generate_batch(self, prompts: List[List[int]], gen_config: Optional[GenerationConfig] = None) -> List[Sequence]:
        """Submit several prompts at once and run the scheduler until all
        finish. This is the call the benchmark and the FastAPI server use.
        """
        for p in prompts:
            self.add_request(p, gen_config)
        return self.scheduler.run_to_completion()


class NaiveEngine:
    """No batching, no admission control, no scheduling: process each prompt
    completely (prefill fully, then decode token-by-token to completion)
    before starting the next. This is the natural thing you'd write first,
    and it's the baseline continuous batching is measured against.
    """

    def __init__(self, backend):
        self.backend = backend

    def generate_batch(self, prompts: List[List[int]], gen_config: Optional[GenerationConfig] = None) -> List[Sequence]:
        gen_config = gen_config or GenerationConfig()
        results = []
        for prompt in prompts:
            seq = Sequence(prompt_token_ids=prompt, gen_config=gen_config)
            self.backend.prefill_step(seq, chunk_size=len(prompt))  # whole prompt at once
            seq.first_token_time = time.time()
            while (
                seq.num_output_tokens < seq.gen_config.max_new_tokens
                and (not seq.output_token_ids or seq.output_token_ids[-1] != self.backend.eos_token_id)
            ):
                self.backend._decode_single(seq)
            seq.finish_time = time.time()
            results.append(seq)
        return results
