"""
Iteration-level (continuous batching) scheduler.

Classic request-level batching waits for a fixed group of requests to ALL
finish before starting the next group -- so a batch of 8 requests runs only
as fast as its slowest member, and GPU sits idle waiting for stragglers.

Continuous batching instead makes the "batch" a moving target: at every
single decode step, any sequence that has finished is evicted and any
sequence waiting in the queue is admitted, as long as memory allows. The
scheduler below implements that loop, plus two things that come up
immediately in practice once you try to do this for real:

  1. Admission control (via BlockAllocator) -- you can't admit unboundedly
     many sequences just because a slot in the batch is free; you have to
     make sure their worst-case KV memory actually fits.
  2. Fairness -- with a queue longer than MAX_BATCH_SIZE, naive FIFO
     admission can let a few long sequences monopolize the batch. This
     scheduler uses round-robin admission ordering so waiting requests
     don't starve behind whichever requests happened to arrive first.
"""
from collections import deque
from typing import List, Optional, Deque
import time

from .types import Sequence, SeqStatus
from .kv_admission import BlockAllocator


class ContinuousBatchingScheduler:
    def __init__(
        self,
        backend,
        max_batch_size: int = 8,
        total_kv_blocks: int = 512,
        block_size: int = 16,
        prefill_chunk_size: int = 32,
    ):
        self.backend = backend
        self.max_batch_size = max_batch_size
        self.prefill_chunk_size = prefill_chunk_size
        self.allocator = BlockAllocator(total_kv_blocks, block_size)

        self.waiting: Deque[Sequence] = deque()
        self.running: List[Sequence] = []
        self.finished: List[Sequence] = []

        self._round_robin_cursor = 0

    def add_request(self, seq: Sequence) -> None:
        self.waiting.append(seq)

    def has_pending_work(self) -> bool:
        return bool(self.waiting) or bool(self.running)

    # ------------------------------------------------------------------ #
    def _try_admit(self) -> None:
        """Pull sequences from the waiting queue into the running batch,
        respecting both max_batch_size and KV block admission control.
        Round-robin: rotate which end of the queue we prefer so a burst of
        long-lived requests can't perpetually starve latecomers.
        """
        if not self.waiting or len(self.running) >= self.max_batch_size:
            return

        # Rotate the waiting deque by the round-robin cursor before scanning,
        # so admission order isn't strict FIFO when the queue is contended.
        rotate_by = self._round_robin_cursor % max(len(self.waiting), 1)
        self.waiting.rotate(-rotate_by)

        still_waiting = deque()
        while self.waiting and len(self.running) < self.max_batch_size:
            seq = self.waiting.popleft()
            if self.allocator.can_admit(seq):
                self.allocator.admit(seq)
                seq.status = SeqStatus.RUNNING
                self.running.append(seq)
            else:
                still_waiting.append(seq)

        still_waiting.extend(self.waiting)
        self.waiting = still_waiting
        self._round_robin_cursor += 1

    def _check_finished(self) -> None:
        still_running = []
        for seq in self.running:
            hit_eos = (
                seq.is_prefill_complete
                and seq.output_token_ids
                and seq.output_token_ids[-1] == self.backend.eos_token_id
            )
            hit_max_len = seq.num_output_tokens >= seq.gen_config.max_new_tokens
            if seq.is_prefill_complete and (hit_eos or hit_max_len):
                seq.status = SeqStatus.FINISHED
                seq.finish_time = time.time()
                self.allocator.release(seq)
                self.finished.append(seq)
            else:
                still_running.append(seq)
        self.running = still_running

    # ------------------------------------------------------------------ #
    def step(self) -> dict:
        """Run exactly one scheduling iteration: admit, prefill-or-decode,
        evict. Returns a small dict of stats for benchmarking/observability.
        """
        self._try_admit()

        needs_prefill = [s for s in self.running if not s.is_prefill_complete]
        ready_to_decode = [s for s in self.running if s.is_prefill_complete]

        # Chunked prefill: process ONE prefill chunk this step so a very long
        # prompt can't block decode progress of everyone else for multiple
        # full seconds. Interleaving prefill and decode across steps is what
        # "chunked prefill" buys you in a real engine.
        if needs_prefill:
            seq = needs_prefill[0]
            was_first_token = seq.num_output_tokens
            self.backend.prefill_step(seq, self.prefill_chunk_size)
            if seq.is_prefill_complete and seq.first_token_time is None:
                seq.first_token_time = time.time()

        if ready_to_decode:
            self.backend.decode_batch(ready_to_decode)
            for seq in ready_to_decode:
                if seq.first_token_time is None:
                    seq.first_token_time = time.time()

        self._check_finished()

        return {
            "running": len(self.running),
            "waiting": len(self.waiting),
            "finished_total": len(self.finished),
            "kv_utilization": self.allocator.utilization(),
            "prefilling": len(needs_prefill),
            "decoding": len(ready_to_decode),
        }

    def run_to_completion(self, max_steps: int = 100_000) -> List[Sequence]:
        steps = 0
        while self.has_pending_work() and steps < max_steps:
            self.step()
            steps += 1
        return self.finished
