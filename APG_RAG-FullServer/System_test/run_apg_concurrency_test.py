#!/usr/bin/env python3
import argparse
import asyncio
import json
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional

try:
    import httpx
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "Missing dependency: httpx. Install with `pip install -r llm_backend/requirements.txt`."
    ) from exc


DEFAULT_BASE_URL = "http://127.0.0.1:5500"
DEFAULT_DATASET = "/root/mount/ReasoningRAG/APG_RAG/dataset/hotpotqa_sample/dev_sample_100.jsonl"


def _load_questions(path: Path, limit: int) -> List[str]:
    questions: List[str] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            question = item.get("question")
            if not question:
                continue
            questions.append(str(question))
            if len(questions) >= limit:
                break
    return questions


async def _iter_sse_payloads(response: httpx.Response) -> Iterable[str]:
    buffer = ""
    async for chunk in response.aiter_text():
        if not chunk:
            continue
        buffer += chunk
        while "\n\n" in buffer:
            event, buffer = buffer.split("\n\n", 1)
            data_lines = []
            for line in event.splitlines():
                if line.startswith("data:"):
                    data_lines.append(line[5:].lstrip())
            if not data_lines:
                continue
            data = "\n".join(data_lines).strip()
            if data:
                yield data


async def _login(
    client: httpx.AsyncClient, base_url: str, email: str, password: str
) -> str:
    resp = await client.post(
        f"{base_url}/api/token",
        json={"email": email, "password": password},
    )
    resp.raise_for_status()
    data = resp.json()
    token = data.get("access_token")
    if not token:
        raise RuntimeError("Login succeeded but access_token missing.")
    return token


async def _run_single(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    base_url: str,
    headers: Dict[str, str],
    question: str,
    idx: int,
    concurrency: int,
) -> Dict[str, object]:
    payload = {"messages": [{"role": "user", "content": question}]}
    async with sem:
        start_ts = time.time()
        start_wall = time.perf_counter()
        status = "error"
        timings: Dict[str, object] = {}
        error_message: Optional[str] = None
        request_id: Optional[str] = None

        async with client.stream(
            "POST",
            f"{base_url}/api/apg",
            headers=headers,
            json=payload,
        ) as resp:
            if resp.status_code != 200:
                error_message = f"HTTP {resp.status_code}"
            else:
                async for data in _iter_sse_payloads(resp):
                    if data == "[DONE]":
                        continue
                    try:
                        packet = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    request_id = request_id or packet.get("request_id")
                    event = packet.get("event")
                    payload_data = packet.get("payload", {}) if isinstance(packet, dict) else {}
                    if event == "apg_error":
                        error_message = payload_data.get("message")
                    if event == "apg_done":
                        status = payload_data.get("status", "ok")
                        timings = payload_data.get("timings", {}) or {}
                        break

        end_wall = time.perf_counter()
        end_ts = time.time()
        return {
            "run_type": "concurrency",
            "idx": idx,
            "question": question,
            "status": status,
            "error": error_message,
            "elapsed_sec": round(end_wall - start_wall, 3),
            "timings": timings,
            "request_id": request_id,
            "started_at": start_ts,
            "ended_at": end_ts,
            "concurrency": concurrency,
        }


async def _run_all(args: argparse.Namespace) -> None:
    dataset_path = Path(args.dataset)
    if not dataset_path.exists():
        raise SystemExit(f"Dataset not found: {dataset_path}")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    total_needed = args.requests + max(args.warmup, 0)
    questions = _load_questions(dataset_path, total_needed)
    if not questions:
        raise SystemExit("No questions loaded from dataset.")

    print(
        f"Starting APG concurrency test: warmup={args.warmup}, "
        f"requests={args.requests}, concurrency={args.concurrency}",
        flush=True,
    )

    timeout = httpx.Timeout(connect=args.timeout, read=None, write=args.timeout, pool=args.timeout)
    async with httpx.AsyncClient(timeout=timeout) as client:
        token = await _login(
            client, args.base_url.rstrip("/"), args.email, args.password
        )
        headers = {"Authorization": f"Bearer {token}"}
        print("Login succeeded, starting requests...", flush=True)

        records: List[Dict[str, object]] = []

        if args.warmup > 0:
            warmup_sem = asyncio.Semaphore(1)
            for idx, question in enumerate(questions[: args.warmup]):
                print(f"[warmup] {idx + 1}/{args.warmup} starting", flush=True)
                record = await _run_single(
                    client,
                    warmup_sem,
                    args.base_url.rstrip("/"),
                    headers,
                    question,
                    idx,
                    args.concurrency,
                )
                record["is_warmup"] = True
                records.append(record)
                print(
                    f"[warmup] {idx + 1}/{args.warmup} done "
                    f"(status={record.get('status')}, elapsed={record.get('elapsed_sec')}s)",
                    flush=True,
                )

        sem = asyncio.Semaphore(args.concurrency)
        start_idx = args.warmup
        main_questions = questions[start_idx : start_idx + args.requests]
        tasks = []
        for offset, question in enumerate(main_questions):
            idx = start_idx + offset
            tasks.append(
                asyncio.create_task(
                    _run_single(
                        client,
                        sem,
                        args.base_url.rstrip("/"),
                        headers,
                        question,
                        idx,
                        args.concurrency,
                    )
                )
            )

        if tasks:
            completed = 0
            total = len(tasks)
            progress_every = max(1, int(args.progress_every))
            for task in asyncio.as_completed(tasks):
                record = await task
                record["is_warmup"] = False
                records.append(record)
                completed += 1
                if completed % progress_every == 0 or completed == total:
                    print(
                        f"[main] {completed}/{total} done "
                        f"(last status={record.get('status')}, elapsed={record.get('elapsed_sec')}s)",
                        flush=True,
                    )

    with output_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Saved results to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run APG concurrency test.")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--requests", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--concurrency", type=int, default=5)
    parser.add_argument("--email", default="admin")
    parser.add_argument("--password", default="123456")
    parser.add_argument(
        "--progress-every",
        type=int,
        default=5,
        help="Print progress every N completed requests (default: 5).",
    )
    parser.add_argument(
        "--output",
        default=None,
    )
    parser.add_argument("--timeout", type=float, default=600)
    args = parser.parse_args()
    if args.output is None:
        args.output = f"System_test/results/concurrency_run_{args.concurrency}.jsonl"

    asyncio.run(_run_all(args))


if __name__ == "__main__":
    main()
