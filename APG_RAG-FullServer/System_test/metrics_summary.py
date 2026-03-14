#!/usr/bin/env python3
import argparse
import csv
import json
from pathlib import Path
from statistics import mean
from typing import Dict, Iterable, List, Optional


def _load_records(paths: Iterable[Path]) -> List[Dict[str, object]]:
    records: List[Dict[str, object]] = []
    for path in paths:
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(record, dict):
                    record["_source"] = str(path)
                    records.append(record)
    return records


def _timing_value(record: Dict[str, object], key: str) -> float:
    timings = record.get("timings") or {}
    if not isinstance(timings, dict):
        return 0.0
    value = timings.get(key, 0.0)
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _compute_single(records: List[Dict[str, object]]) -> Optional[Dict[str, float]]:
    usable = [
        r
        for r in records
        if not r.get("is_warmup")
        and r.get("status") == "ok"
        and r.get("run_type") == "single"
    ]
    if not usable:
        return None

    avg_e2e = mean(float(r.get("elapsed_sec", 0.0)) for r in usable)
    avg_retrieval = mean(_timing_value(r, "retrieval_api_sec") for r in usable)
    avg_denoise = mean(
        _timing_value(r, "sentence_filter_sec") + _timing_value(r, "refiner_sec")
        for r in usable
    )
    avg_apg_infer = mean(
        _timing_value(r, "planning_sec")
        + _timing_value(r, "answer_sec")
        + _timing_value(r, "retrieve_node_reason_sec")
        + _timing_value(r, "graph_reason_sec")
        for r in usable
    )
    return {
        "samples": float(len(usable)),
        "avg_end_to_end_sec": round(avg_e2e, 3),
        "avg_retrieval_sec": round(avg_retrieval, 3),
        "avg_denoise_sec": round(avg_denoise, 3),
        "avg_apg_infer_sec": round(avg_apg_infer, 3),
    }


def _compute_concurrency(records: List[Dict[str, object]]) -> List[Dict[str, float]]:
    groups: Dict[int, List[Dict[str, object]]] = {}
    for record in records:
        if record.get("run_type") != "concurrency":
            continue
        if record.get("is_warmup"):
            continue
        concurrency = record.get("concurrency")
        if concurrency is None:
            source = str(record.get("_source", ""))
            if "concurrency_run_" in source:
                try:
                    concurrency = int(source.split("concurrency_run_")[1].split(".")[0])
                except (IndexError, ValueError):
                    concurrency = None
        if concurrency is None:
            continue
        try:
            concurrency = int(concurrency)
        except (TypeError, ValueError):
            continue
        groups.setdefault(concurrency, []).append(record)

    rows: List[Dict[str, float]] = []
    for concurrency, items in sorted(groups.items(), key=lambda x: x[0]):
        usable = [r for r in items if r.get("status") == "ok"]
        if not usable:
            continue
        avg_e2e = mean(float(r.get("elapsed_sec", 0.0)) for r in usable)
        start_times = [float(r.get("started_at", 0.0)) for r in usable if r.get("started_at")]
        end_times = [float(r.get("ended_at", 0.0)) for r in usable if r.get("ended_at")]
        span = max(end_times) - min(start_times) if start_times and end_times else 0.0
        throughput = (len(usable) / span) if span > 0 else 0.0
        rows.append(
            {
                "concurrency": float(concurrency),
                "samples": float(len(usable)),
                "avg_end_to_end_sec": round(avg_e2e, 3),
                "throughput_req_per_sec": round(throughput, 3),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize APG system test results.")
    parser.add_argument(
        "--results-dir",
        default="System_test/results",
        help="Directory containing *.jsonl results",
    )
    parser.add_argument(
        "--output-md",
        default="System_test/results/summary.md",
    )
    parser.add_argument(
        "--output-csv",
        default="System_test/results/summary.csv",
    )
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    paths = sorted(results_dir.glob("*.jsonl"))
    records = _load_records(paths)

    single_summary = _compute_single(records)
    concurrency_rows = _compute_concurrency(records)

    output_md = Path(args.output_md)
    output_md.parent.mkdir(parents=True, exist_ok=True)
    lines: List[str] = ["# System Test Summary", ""]
    if single_summary:
        lines.extend(
            [
                "## Single-run",
                f"- Samples: {int(single_summary['samples'])}",
                f"- Avg end-to-end: {single_summary['avg_end_to_end_sec']} s",
                f"- Avg retrieval: {single_summary['avg_retrieval_sec']} s",
                f"- Avg denoise: {single_summary['avg_denoise_sec']} s",
                f"- Avg APG inference: {single_summary['avg_apg_infer_sec']} s",
                "",
            ]
        )
    else:
        lines.extend(["## Single-run", "- No valid records found.", ""])

    lines.append("## Concurrency")
    if concurrency_rows:
        lines.append("| concurrency | samples | avg_end_to_end_s | throughput_req_s |")
        lines.append("| --- | --- | --- | --- |")
        for row in concurrency_rows:
            lines.append(
                f"| {int(row['concurrency'])} | {int(row['samples'])} | {row['avg_end_to_end_sec']} | {row['throughput_req_per_sec']} |"
            )
    else:
        lines.append("- No valid concurrency records found.")

    output_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    output_csv = Path(args.output_csv)
    with output_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["section", "key", "value"])
        if single_summary:
            writer.writerow(["single", "samples", int(single_summary["samples"])])
            writer.writerow(["single", "avg_end_to_end_sec", single_summary["avg_end_to_end_sec"]])
            writer.writerow(["single", "avg_retrieval_sec", single_summary["avg_retrieval_sec"]])
            writer.writerow(["single", "avg_denoise_sec", single_summary["avg_denoise_sec"]])
            writer.writerow(["single", "avg_apg_infer_sec", single_summary["avg_apg_infer_sec"]])
        for row in concurrency_rows:
            writer.writerow([f"concurrency_{int(row['concurrency'])}", "samples", int(row["samples"])])
            writer.writerow(
                [f"concurrency_{int(row['concurrency'])}", "avg_end_to_end_sec", row["avg_end_to_end_sec"]]
            )
            writer.writerow(
                [
                    f"concurrency_{int(row['concurrency'])}",
                    "throughput_req_per_sec",
                    row["throughput_req_per_sec"],
                ]
            )

    print(f"Saved summary to {output_md} and {output_csv}")


if __name__ == "__main__":
    main()
