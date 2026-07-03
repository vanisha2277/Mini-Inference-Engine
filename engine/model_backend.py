"""
Thin wrapper around a real HuggingFace causal LM that exposes exactly the two
primitives a continuous-batching scheduler needs:

  - prefill_step(seq, chunk_size): feed up to `chunk_size` prompt tokens for
    ONE sequence, building up its KV cache incrementally. This is what makes
    "chunked prefill" possible -- a long prompt doesn't have to be processed
    in one go, blocking every other sequence's decode step behind it.

  - decode_batch(seqs): given several sequences that have each already been
    fully prefilled (each with its own, possibly different-length, KV cache),
    do ONE padded, batched forward pass to advance all of them by a single
    token. This is the actual "continuous batching" payoff: N independent
    decode steps become 1 GPU call instead of N.

HuggingFace's Cache objects don't natively support merging together several
independently-grown per-sequence caches into one ragged batch, so this module
does it manually: left-pad each sequence's (keys, values) to the batch's max
length, run the batched step, then slice the result back apart into
per-sequence tensors again. This manual reconstruction is the main technical
cost paid at every step, and is exactly the kind of overhead PagedAttention
(block tables instead of padded contiguous tensors) was invented to avoid --
see the README for more on that tradeoff.
"""
from typing import List
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

from .types import Sequence


class HFBackend:
    def __init__(self, model_name: str = "gpt2", device: str = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(model_name).to(self.device)
        self.model.eval()
        self.num_layers = self.model.config.num_hidden_layers if hasattr(
            self.model.config, "num_hidden_layers"
        ) else self.model.config.n_layer

    @property
    def eos_token_id(self) -> int:
        return self.tokenizer.eos_token_id

    def encode(self, text: str) -> List[int]:
        return self.tokenizer.encode(text)

    def decode(self, token_ids: List[int]) -> str:
        return self.tokenizer.decode(token_ids, skip_special_tokens=True)

    # ---------------------------------------------------------------- #
    # Prefill: process one sequence's prompt, optionally in chunks
    # ---------------------------------------------------------------- #
    @torch.no_grad()
    def prefill_step(self, seq: Sequence, chunk_size: int) -> None:
        """Feed the next `chunk_size` (or fewer) prompt tokens for `seq`,
        growing its KV cache. Does not sample a token unless the whole
        prompt has now been consumed, in which case it also returns the
        first generated token via seq.output_token_ids.
        """
        start = seq.prefill_progress
        end = min(start + chunk_size, seq.num_prompt_tokens)
        chunk = seq.prompt_token_ids[start:end]

        input_ids = torch.tensor([chunk], device=self.device)
        past_len = seq.kv_len
        attn_mask = torch.ones(1, past_len + len(chunk), dtype=torch.long, device=self.device)
        position_ids = torch.arange(past_len, past_len + len(chunk), device=self.device).unsqueeze(0)

        past = self._build_cache_for_one(seq)
        out = self.model(
            input_ids=input_ids,
            attention_mask=attn_mask,
            position_ids=position_ids,
            past_key_values=past,
            use_cache=True,
        )
        self._store_cache_for_one(seq, out.past_key_values)
        seq.prefill_progress = end

        if seq.is_prefill_complete:
            next_token = int(torch.argmax(out.logits[0, -1, :]).item())
            seq.output_token_ids.append(next_token)

    def _build_cache_for_one(self, seq: Sequence):
        if seq.kv_keys is None:
            return DynamicCache()
        cache = DynamicCache()
        for i in range(self.num_layers):
            cache.update(seq.kv_keys[i], seq.kv_values[i], i)
        return cache

    def _store_cache_for_one(self, seq: Sequence, cache) -> None:
        seq.kv_keys = [layer.keys for layer in cache.layers]
        seq.kv_values = [layer.values for layer in cache.layers]

    # ---------------------------------------------------------------- #
    # Decode: batch several already-prefilled sequences, advance by 1 token
    # ---------------------------------------------------------------- #
    @torch.no_grad()
    def decode_batch(self, seqs: List[Sequence]) -> List[int]:
        """Advance every sequence in `seqs` by exactly one token via a
        single padded batched forward pass. Returns the new token id for
        each sequence, in the same order as `seqs`.
        """
        if not seqs:
            return []
        if len(seqs) == 1:
            return [self._decode_single(seqs[0])]

        batch_size = len(seqs)
        kv_lens = [s.kv_len for s in seqs]
        max_len = max(kv_lens)

        input_ids = torch.tensor([[s.last_token()] for s in seqs], device=self.device)

        padded_keys = [[] for _ in range(self.num_layers)]
        padded_values = [[] for _ in range(self.num_layers)]
        attn_mask_rows = []
        position_ids_rows = []

        for s, kv_len in zip(seqs, kv_lens):
            pad_amount = max_len - kv_len
            for layer_idx in range(self.num_layers):
                k, v = s.kv_keys[layer_idx], s.kv_values[layer_idx]  # [1, heads, kv_len, head_dim]
                if pad_amount > 0:
                    pad_shape = list(k.shape)
                    pad_shape[2] = pad_amount
                    k = torch.cat([torch.zeros(pad_shape, dtype=k.dtype, device=k.device), k], dim=2)
                    v = torch.cat([torch.zeros(pad_shape, dtype=v.dtype, device=v.device), v], dim=2)
                padded_keys[layer_idx].append(k)
                padded_values[layer_idx].append(v)
            mask_row = [0] * pad_amount + [1] * (kv_len + 1)  # +1 for the new token about to be fed
            attn_mask_rows.append(mask_row)
            position_ids_rows.append(kv_len)  # true (unpadded) position of the new token

        batched_cache = DynamicCache()
        for layer_idx in range(self.num_layers):
            batched_cache.update(
                torch.cat(padded_keys[layer_idx], dim=0),
                torch.cat(padded_values[layer_idx], dim=0),
                layer_idx,
            )
        attention_mask = torch.tensor(attn_mask_rows, dtype=torch.long, device=self.device)
        position_ids = torch.tensor(position_ids_rows, device=self.device).unsqueeze(1)

        out = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=batched_cache,
            use_cache=True,
        )

        next_tokens = torch.argmax(out.logits[:, -1, :], dim=-1).tolist()

        # Split the merged batch cache back apart into each sequence's own
        # (unpadded) tensors so next step's batch composition can differ freely.
        for i, (s, kv_len) in enumerate(zip(seqs, kv_lens)):
            pad_amount = max_len - kv_len
            new_keys, new_values = [], []
            for layer_idx in range(self.num_layers):
                full_k = out.past_key_values.layers[layer_idx].keys[i : i + 1]
                full_v = out.past_key_values.layers[layer_idx].values[i : i + 1]
                new_keys.append(full_k[:, :, pad_amount:, :].contiguous())
                new_values.append(full_v[:, :, pad_amount:, :].contiguous())
            s.kv_keys = new_keys
            s.kv_values = new_values
            s.output_token_ids.append(int(next_tokens[i]))

        return [int(t) for t in next_tokens]

    @torch.no_grad()
    def _decode_single(self, seq: Sequence) -> int:
        input_ids = torch.tensor([[seq.last_token()]], device=self.device)
        past_len = seq.kv_len
        attn_mask = torch.ones(1, past_len + 1, dtype=torch.long, device=self.device)
        position_ids = torch.tensor([[past_len]], device=self.device)
        cache = self._build_cache_for_one(seq)
        out = self.model(
            input_ids=input_ids,
            attention_mask=attn_mask,
            position_ids=position_ids,
            past_key_values=cache,
            use_cache=True,
        )
        self._store_cache_for_one(seq, out.past_key_values)
        next_token = int(torch.argmax(out.logits[0, -1, :]).item())
        seq.output_token_ids.append(next_token)
        return next_token


class LocalRandomBackend(HFBackend):
    """
    Same interface as HFBackend (prefill_step, decode_batch -- the exact code
    the scheduler calls), but backed by a small, randomly-initialized GPT-2
    built from a HF config instead of a downloaded checkpoint. Real
    transformers model classes, real forward pass, real KV cache format --
    it just skips the network call to fetch pretrained weights and a
    pretrained tokenizer, so it can run anywhere (including this sandbox).

    Output text will be gibberish (random weights), which is expected -- this
    is for validating engine correctness and measuring scheduling/batching
    overhead, not generation quality. Swap in HFBackend("gpt2") for real text.
    """

    def __init__(self, n_layer=4, n_head=4, n_embd=128, vocab_size=1000, device: str = None):
        from transformers import GPT2Config, GPT2LMHeadModel

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        config = GPT2Config(
            n_layer=n_layer,
            n_head=n_head,
            n_embd=n_embd,
            vocab_size=vocab_size,
            n_positions=1024,
            bos_token_id=0,
            eos_token_id=vocab_size - 1,
        )
        self.model = GPT2LMHeadModel(config).to(self.device)
        self.model.eval()
        self.num_layers = n_layer
        self._eos_token_id = vocab_size - 1
        self.tokenizer = None

    @property
    def eos_token_id(self) -> int:
        return self._eos_token_id

    def encode(self, text: str):
        raise NotImplementedError("LocalRandomBackend has no real tokenizer; pass token ids directly.")

    def decode(self, token_ids):
        return " ".join(str(t) for t in token_ids)

