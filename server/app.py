"""
FastAPI serving layer.

Run with: uvicorn server.app:app --reload
Then:     curl -X POST localhost:8000/generate -H "Content-Type: application/json" \
              -d '{"prompt": "The future of AI is", "max_new_tokens": 30}'

By default this loads real GPT-2 weights (needs network access to
huggingface.co). Set MODEL_NAME env var to use a different checkpoint, or
set USE_LOCAL_RANDOM=1 to run with the network-free random-weight backend
for smoke-testing the API without downloading anything.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi import FastAPI
from pydantic import BaseModel

from engine.model_backend import HFBackend, LocalRandomBackend
from engine.llm_engine import LLMEngine
from engine.types import GenerationConfig

app = FastAPI(title="mini-inference-engine")

MODEL_NAME = os.environ.get("MODEL_NAME", "gpt2")
USE_LOCAL_RANDOM = os.environ.get("USE_LOCAL_RANDOM", "0") == "1"

_backend = None
_engine = None


def get_engine():
    global _backend, _engine
    if _engine is None:
        _backend = (
            LocalRandomBackend(n_layer=4, n_head=4, n_embd=128, vocab_size=1000)
            if USE_LOCAL_RANDOM
            else HFBackend(MODEL_NAME)
        )
        _engine = LLMEngine(_backend, max_batch_size=8, total_kv_blocks=512, block_size=16)
    return _engine


class GenerateRequest(BaseModel):
    prompt: str
    max_new_tokens: int = 32


class GenerateResponse(BaseModel):
    text: str
    prompt_tokens: int
    output_tokens: int
    latency_s: float


@app.post("/generate", response_model=GenerateResponse)
def generate(req: GenerateRequest):
    engine = get_engine()
    prompt_ids = engine.backend.encode(req.prompt)
    gen_config = GenerationConfig(max_new_tokens=req.max_new_tokens)
    seq = engine.add_request(prompt_ids, gen_config)
    engine.scheduler.run_to_completion()

    text = engine.backend.decode(seq.output_token_ids)
    latency = (seq.finish_time - seq.arrival_time) if seq.finish_time else 0.0
    return GenerateResponse(
        text=text,
        prompt_tokens=seq.num_prompt_tokens,
        output_tokens=seq.num_output_tokens,
        latency_s=round(latency, 3),
    )


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_NAME if not USE_LOCAL_RANDOM else "local-random"}
