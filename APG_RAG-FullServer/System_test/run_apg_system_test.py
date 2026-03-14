#!/usr/bin/env python3
import argparse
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


def _iter_sse_payloads(response: httpx.Response) -> Iterable[str]:
    buffer = ""
    for chunk in response.iter_text():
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


def _login(
    client: httpx.Client, base_url: str, email: str, password: str
) -> str:
    resp = client.post(
        f"{base_url}/api/token",
        json={"email": email, "password": password},
    )
    resp.raise_for_status()
    data = resp.json()
    token = data.get("access_token")
    if not token:
        raise RuntimeError("Login succeeded but access_token missing.")
    return token


def _run_single(
    client: httpx.Client,
    base_url: str,
    headers: Dict[str, str],
    question: str,
    idx: int,
) -> Dict[str, object]:
    payload = {"messages": [{"role": "user", "content": question}]}
    start_ts = time.time()
    start_wall = time.perf_counter()
    status = "error"
    timings: Dict[str, object] = {}
    error_message: Optional[str] = None
    request_id: Optional[str] = None

    with client.stream(
        "POST",
        f"{base_url}/api/apg",
        headers=headers,
        json=payload,
    ) as resp:
        if resp.status_code != 200:
            error_message = f"HTTP {resp.status_code}"
        else:
            for data in _iter_sse_payloads(resp):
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
        "run_type": "single",
        "idx": idx,
        "question": question,
        "status": status,
        "error": error_message,
        "elapsed_sec": round(end_wall - start_wall, 3),
        "timings": timings,
        "request_id": request_id,
        "started_at": start_ts,
        "ended_at": end_ts,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run APG system test (single-thread).")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--email", default="admin")
    parser.add_argument("--password", default="123456")
    parser.add_argument(
        "--output",
        default="System_test/results/single_run.jsonl",
    )
    parser.add_argument("--timeout", type=float, default=600)
    args = parser.parse_args()

    dataset_path = Path(args.dataset)
    if not dataset_path.exists():
        raise SystemExit(f"Dataset not found: {dataset_path}")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    total_needed = args.limit + max(args.warmup, 0)
    questions = _load_questions(dataset_path, total_needed)
    if not questions:
        raise SystemExit("No questions loaded from dataset.")

    timeout = httpx.Timeout(connect=args.timeout, read=None, write=args.timeout, pool=args.timeout)
    with httpx.Client(timeout=timeout) as client:
        token = _login(client, args.base_url.rstrip("/"), args.email, args.password)
        headers = {"Authorization": f"Bearer {token}"}

        total = min(len(questions), total_needed)
        with output_path.open("w", encoding="utf-8") as handle:
            for idx, question in enumerate(questions[:total]):
                is_warmup = idx < args.warmup
                stage = "warmup" if is_warmup else "run"
                print(
                    f"[{idx + 1}/{total}] {stage} question_len={len(question)}",
                    flush=True,
                )
                record = _run_single(
                    client,
                    args.base_url.rstrip("/"),
                    headers,
                    question,
                    idx,
                )
                record["is_warmup"] = is_warmup
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                status = record.get("status")
                elapsed = record.get("elapsed_sec")
                error = record.get("error")
                if error:
                    print(
                        f"[{idx + 1}/{total}] {stage} status={status} elapsed={elapsed}s error={error}",
                        flush=True,
                    )
                else:
                    print(
                        f"[{idx + 1}/{total}] {stage} status={status} elapsed={elapsed}s",
                        flush=True,
                    )

    print(f"Saved results to {output_path}")


if __name__ == "__main__":
    main()
