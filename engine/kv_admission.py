"""
Block-based admission control for KV cache memory.

Real GPU-serving engines (vLLM, TensorRT-LLM, etc.) can't just let every
incoming request start decoding immediately -- the KV cache for all
concurrently-running sequences has to fit in a fixed memory budget. If you
admit too many long requests at once, you either OOM mid-generation (bad) or
have to preempt/evict a sequence that's already partway through (worse).

This module implements the standard fix: carve the KV cache budget into
fixed-size "blocks", and before admitting a sequence into the running batch,
reserve enough blocks to cover its *worst case* length (prompt + max_new_tokens).
If there isn't enough free budget, the sequence stays in the waiting queue.
This is a conservative (worst-case) reservation policy -- it can leave some
memory idle if sequences finish early, but it guarantees no admitted sequence
is ever evicted mid-generation for lack of memory.
"""
from .types import Sequence


class AdmissionRejected(Exception):
    pass


class BlockAllocator:
    def __init__(self, total_blocks: int, block_size: int = 16):
        self.total_blocks = total_blocks
        self.block_size = block_size
        self.free_blocks = total_blocks
        self._reservations = {}  # seq_id -> blocks reserved

    def blocks_needed(self, num_tokens: int) -> int:
        return (num_tokens + self.block_size - 1) // self.block_size

    def can_admit(self, seq: Sequence) -> bool:
        worst_case_len = seq.num_prompt_tokens + seq.gen_config.max_new_tokens
        needed = self.blocks_needed(worst_case_len)
        return needed <= self.free_blocks

    def admit(self, seq: Sequence) -> None:
        worst_case_len = seq.num_prompt_tokens + seq.gen_config.max_new_tokens
        needed = self.blocks_needed(worst_case_len)
        if needed > self.free_blocks:
            raise AdmissionRejected(
                f"seq {seq.seq_id} needs {needed} blocks, only {self.free_blocks} free "
                f"({self.total_blocks} total)"
            )
        self.free_blocks -= needed
        self._reservations[seq.seq_id] = needed
        seq.num_blocks_reserved = needed

    def release(self, seq: Sequence) -> None:
        needed = self._reservations.pop(seq.seq_id, 0)
        self.free_blocks += needed
        seq.num_blocks_reserved = 0

    def utilization(self) -> float:
        return 1.0 - (self.free_blocks / self.total_blocks)

    def __repr__(self) -> str:
        return (
            f"BlockAllocator(free={self.free_blocks}/{self.total_blocks}, "
            f"util={self.utilization():.1%})"
        )
