"""
Run this locally (or in Colab) once you have network access to huggingface.co
to see the engine generate real text with real GPT-2 weights. Nothing about
the engine code changes between this and the sandbox testing -- only the
backend swaps from LocalRandomBackend to HFBackend("gpt2").

    pip install -r requirements.txt
    python scripts/run_real_model_demo.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engine.model_backend import HFBackend
from engine.llm_engine import LLMEngine
from engine.types import GenerationConfig

PROMPTS = [
    "The future of AI is",
    "In a world where robots",
    "The best way to learn programming is",
    "Once upon a time,",
]


def main():
    backend = HFBackend("gpt2")
    engine = LLMEngine(backend, max_batch_size=4, total_kv_blocks=256, block_size=16)

    gen_config = GenerationConfig(max_new_tokens=30)
    prompt_ids = [backend.encode(p) for p in PROMPTS]

    print(f"Submitting {len(PROMPTS)} prompts concurrently through the continuous-batching engine...\n")
    results = engine.generate_batch(prompt_ids, gen_config)

    for prompt, seq in zip(PROMPTS, results):
        text = backend.decode(seq.output_token_ids)
        print(f"PROMPT: {prompt}")
        print(f"OUTPUT: {text}")
        print(f"({seq.num_output_tokens} tokens, {seq.finish_time - seq.arrival_time:.2f}s)\n")


if __name__ == "__main__":
    main()
