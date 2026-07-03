"""Core data types for the continuous-batching inference engine."""
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, List
import itertools
import time


class SeqStatus(Enum):
    WAITING = "waiting"      # in queue, not yet admitted (no KV cache allocated)
    RUNNING = "running"      # admitted, actively being decoded
    FINISHED = "finished"    # hit EOS or max_new_tokens


@dataclass
class GenerationConfig:
    max_new_tokens: int = 64
    temperature: float = 1.0
    top_p: float = 1.0
    greedy: bool = True  # greedy decoding by default (deterministic, simpler to benchmark)


_id_counter = itertools.count()


@dataclass
class Sequence:
    """
    Tracks one in-flight generation request end-to-end: its prompt, its
    generated output so far, its own KV cache tensors, and scheduling metadata.

    Each Sequence owns its KV cache as plain tensors (per-layer key/value),
    independent of any particular batch it happens to be grouped into on a
    given engine step. This is what lets the scheduler freely add/remove
    sequences from the running batch every iteration (continuous batching)
    without sequences stepping on each other's cache state.
    """
    prompt_token_ids: List[int]
    gen_config: GenerationConfig = field(default_factory=GenerationConfig)

    seq_id: int = field(default_factory=lambda: next(_id_counter))
    output_token_ids: List[int] = field(default_factory=list)
    status: SeqStatus = SeqStatus.WAITING

    # Per-layer KV cache tensors, populated after this seq's first forward pass.
    # List index = layer index. Each tensor: [1, num_heads, seq_len, head_dim]
    kv_keys: Optional[List] = None
    kv_values: Optional[List] = None

    # bookkeeping for benchmarks / fairness
    arrival_time: float = field(default_factory=time.time)
    first_token_time: Optional[float] = None
    finish_time: Optional[float] = None
    num_blocks_reserved: int = 0
    prefill_progress: int = 0  # how many prompt tokens have been fed so far (chunked prefill)

    @property
    def num_prompt_tokens(self) -> int:
        return len(self.prompt_token_ids)

    @property
    def num_output_tokens(self) -> int:
        return len(self.output_token_ids)

    @property
    def total_tokens(self) -> int:
        return self.num_prompt_tokens + self.num_output_tokens

    @property
    def is_prefill_complete(self) -> bool:
        return self.prefill_progress >= self.num_prompt_tokens

    @property
    def kv_len(self) -> int:
        """Current length of this sequence's KV cache (0 if not yet allocated)."""
        if self.kv_keys is None:
            return 0
        return self.kv_keys[0].shape[2]

    def is_finished(self) -> bool:
        return self.status == SeqStatus.FINISHED

    def last_token(self) -> int:
        if self.output_token_ids:
            return self.output_token_ids[-1]
        return self.prompt_token_ids[-1]
