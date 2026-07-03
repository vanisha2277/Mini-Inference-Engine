import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from engine.types import Sequence, GenerationConfig, SeqStatus
from engine.model_backend import LocalRandomBackend
from engine.kv_admission import BlockAllocator, AdmissionRejected
from engine.scheduler import ContinuousBatchingScheduler


@pytest.fixture(scope="module")
def backend():
    return LocalRandomBackend(n_layer=2, n_head=2, n_embd=32, vocab_size=200)


def make_seq(backend, prompt_len=5, max_new_tokens=6):
    prompt = [i % (backend.eos_token_id) + 1 for i in range(prompt_len)]  # avoid eos in prompt
    return Sequence(
        prompt_token_ids=prompt,
        gen_config=GenerationConfig(max_new_tokens=max_new_tokens),
    )


# --------------------------------------------------------------------- #
# KV admission control
# --------------------------------------------------------------------- #
def test_admission_control_rejects_when_full():
    allocator = BlockAllocator(total_blocks=4, block_size=4)
    seq = Sequence(prompt_token_ids=[1, 2], gen_config=GenerationConfig(max_new_tokens=2))
    # needs ceil((2+2)/4) = 1 block
    assert allocator.can_admit(seq)
    allocator.admit(seq)
    assert allocator.free_blocks == 3

    big_seq = Sequence(prompt_token_ids=list(range(20)), gen_config=GenerationConfig(max_new_tokens=10))
    # needs ceil(30/4) = 8 blocks, only 3 free -> must be rejected
    assert not allocator.can_admit(big_seq)
    with pytest.raises(AdmissionRejected):
        allocator.admit(big_seq)


def test_admission_release_frees_blocks():
    allocator = BlockAllocator(total_blocks=4, block_size=4)
    seq = Sequence(prompt_token_ids=[1, 2], gen_config=GenerationConfig(max_new_tokens=2))
    allocator.admit(seq)
    assert allocator.free_blocks == 3
    allocator.release(seq)
    assert allocator.free_blocks == 4


# --------------------------------------------------------------------- #
# End-to-end scheduler correctness against the real (randomly-initialized)
# HF model classes -- validates the manual KV cache padding/splitting logic
# actually produces coherent per-sequence generations.
# --------------------------------------------------------------------- #
def test_single_sequence_generates_expected_token_count(backend):
    seq = make_seq(backend, prompt_len=5, max_new_tokens=6)
    sched = ContinuousBatchingScheduler(backend, max_batch_size=4, total_kv_blocks=64, block_size=8)
    sched.add_request(seq)
    finished = sched.run_to_completion()
    assert len(finished) == 1
    assert finished[0].num_output_tokens <= 6
    assert finished[0].status == SeqStatus.FINISHED


def test_batched_decode_matches_single_sequence_decode(backend):
    """The core correctness check: running two sequences together through
    decode_batch (padded, batched forward pass) must produce IDENTICAL next
    tokens to running each sequence alone through _decode_single. If the
    manual left-padding / position_ids / attention_mask bookkeeping in
    HFBackend.decode_batch were wrong, this is what would catch it.
    """
    seq_a = make_seq(backend, prompt_len=4, max_new_tokens=1)
    seq_b = make_seq(backend, prompt_len=7, max_new_tokens=1)  # different length on purpose

    # Run each alone
    for s in (seq_a, seq_b):
        backend.prefill_step(s, chunk_size=100)
    solo_a = backend._decode_single(seq_a)

    seq_b2 = make_seq(backend, prompt_len=7, max_new_tokens=1)
    backend.prefill_step(seq_b2, chunk_size=100)
    solo_b = backend._decode_single(seq_b2)

    # Run together, fresh sequences with identical prompts to seq_a/seq_b above
    seq_a2 = make_seq(backend, prompt_len=4, max_new_tokens=1)
    seq_b3 = make_seq(backend, prompt_len=7, max_new_tokens=1)
    for s in (seq_a2, seq_b3):
        backend.prefill_step(s, chunk_size=100)
    batched_tokens = backend.decode_batch([seq_a2, seq_b3])

    assert batched_tokens[0] == solo_a, "batched decode diverged from solo decode for seq_a"
    assert batched_tokens[1] == solo_b, "batched decode diverged from solo decode for seq_b"


def test_multiple_sequences_different_lengths_all_finish(backend):
    sched = ContinuousBatchingScheduler(backend, max_batch_size=4, total_kv_blocks=128, block_size=8)
    seqs = [make_seq(backend, prompt_len=3 + i, max_new_tokens=4 + i) for i in range(5)]
    for s in seqs:
        sched.add_request(s)
    finished = sched.run_to_completion()
    assert len(finished) == 5
    assert all(s.status == SeqStatus.FINISHED for s in finished)


def test_fairness_no_starvation_under_contention(backend):
    """With more requests than max_batch_size and a tight KV budget, every
    request should still eventually get admitted and finish -- nothing should
    starve forever behind a long-running sequence.
    """
    sched = ContinuousBatchingScheduler(
        backend, max_batch_size=2, total_kv_blocks=32, block_size=4, prefill_chunk_size=8
    )
    seqs = [make_seq(backend, prompt_len=3, max_new_tokens=3) for _ in range(8)]
    for s in seqs:
        sched.add_request(s)
    finished = sched.run_to_completion(max_steps=5000)
    assert len(finished) == 8


def test_admission_control_never_exceeds_budget(backend):
    """Stress test: throw more concurrent long requests at the scheduler than
    the KV budget can hold at once, and assert free_blocks never goes
    negative at any point during the run (i.e. admission control actually
    prevents oversubscription, it doesn't just log a warning).
    """
    allocator_snapshots = []
    sched = ContinuousBatchingScheduler(
        backend, max_batch_size=8, total_kv_blocks=20, block_size=4, prefill_chunk_size=8
    )
    seqs = [make_seq(backend, prompt_len=5, max_new_tokens=5) for _ in range(10)]
    for s in seqs:
        sched.add_request(s)

    steps = 0
    while sched.has_pending_work() and steps < 5000:
        sched.step()
        allocator_snapshots.append(sched.allocator.free_blocks)
        steps += 1

    assert all(f >= 0 for f in allocator_snapshots)
    assert len(sched.finished) == 10
