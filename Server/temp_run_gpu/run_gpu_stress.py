"""
Long-running load generator for the vLLM OpenAI-compatible endpoint.

Reads connection info from the same environment variables that
`Server/vLLM/start_qwen2.5.sh` exports:
- VLLM_HOST (default: 0.0.0.0)
- PORT or VLLM_PORT_DEFAULT (default: 5519)
- VLLM_API_KEY (default: "EMPTY")

Goal: keep the model busy (near 100% GPU util) by continuously issuing
chat completion requests with moderate length and configurable
concurrency. Stop with Ctrl+C.
"""

import asyncio
import os
import random
import time
from typing import Any, Dict, List

from openai import AsyncOpenAI, OpenAIError


# Defaults aligned with start_qwen2.5.sh + config.yaml
HOST = os.getenv("VLLM_HOST", "127.0.0.1")
PORT = os.getenv("VLLM_PORT", "9719")
API_KEY = os.getenv("VLLM_API_KEY", "sk-254368")
MODEL_NAME = os.getenv("VLLM_MODEL", "/root/mount/Models/Qwen/Qwen2.5-3B-Instruct")  

# Tuning knobs via env for quick experiments
CONCURRENCY = int(os.getenv("CONCURRENCY", "8"))  # number of parallel loops
MAX_TOKENS = int(os.getenv("MAX_TOKENS", "512"))  # target generation length
PROMPT_REPEAT = int(os.getenv("PROMPT_REPEAT", "3"))  # lengthen the prompt to load the model

BASE_URL = f"http://{HOST}:{PORT}/v1"

PROMPT_CHUNKS: List[str] = [
    "Explain step-by-step how to design a distributed system for real-time analytics with strict SLAs.",
    "Derive a concise yet detailed plan for multi-hop reasoning over noisy knowledge bases.",
    "Simulate a long-form code review highlighting edge cases, race conditions, and performance bottlenecks.",
    "Produce an in-depth tutorial that interleaves math proofs with implementation details in Python.",
]


def build_messages() -> List[Dict[str, Any]]:
    """Construct a moderately heavy prompt to drive GPU utilization."""
    chunk = random.choice(PROMPT_CHUNKS)
    repeated = (" " + chunk) * PROMPT_REPEAT
    system = (
        "You are a meticulous, verbose AI that explains every intermediate "
        "step, explores alternative solutions, and justifies trade-offs."
    )
    user = (
        f"{chunk}\n\nPlease expand with numbered sections, code snippets, "
        f"and a concluding summary. Extra context:{repeated}"
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


async def run_once(client: AsyncOpenAI, worker_id: int, req_id: int) -> int:
    """Send one chat completion request; return total tokens."""
    try:
        resp = await client.chat.completions.create(
            model=MODEL_NAME,
            messages=build_messages(),
            temperature=0.9,
            top_p=0.95,
            max_tokens=MAX_TOKENS,
            presence_penalty=0.3,
            frequency_penalty=0.0,
            timeout=300,
        )
        total_tokens = resp.usage.total_tokens if resp.usage else 0
        print(
            f"[worker {worker_id}] req {req_id} done | "
            f"prompt={resp.usage.prompt_tokens if resp.usage else 'n/a'} "
            f"gen={resp.usage.completion_tokens if resp.usage else 'n/a'} "
            f"total={total_tokens}"
        )
        return total_tokens
    except OpenAIError as e:
        print(f"[worker {worker_id}] req {req_id} failed: {e}")
    except Exception as e:  # noqa: BLE001
        print(f"[worker {worker_id}] req {req_id} crashed: {e}")
    return 0


async def worker_loop(client: AsyncOpenAI, worker_id: int) -> None:
    req_id = 0
    while True:
        req_id += 1
        await run_once(client, worker_id, req_id)


async def main() -> None:
    print(
        f"Connecting to {BASE_URL} with MODEL={MODEL_NAME}, "
        f"CONCURRENCY={CONCURRENCY}, MAX_TOKENS={MAX_TOKENS}"
    )
    client = AsyncOpenAI(base_url=BASE_URL, api_key=API_KEY, timeout=300)

    tasks = [asyncio.create_task(worker_loop(client, i)) for i in range(CONCURRENCY)]
    # Keep running until interrupted
    start = time.time()
    try:
        await asyncio.gather(*tasks)
    except asyncio.CancelledError:
        pass
    except KeyboardInterrupt:
        elapsed = time.time() - start
        print(f"\nStopped after {elapsed:.1f}s")
    finally:
        for t in tasks:
            t.cancel()


if __name__ == "__main__":
    asyncio.run(main())

