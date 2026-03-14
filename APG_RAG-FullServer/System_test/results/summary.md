# System Test Summary

## Single-run
- Samples: 30
- Avg end-to-end: 11.437 s
- Avg retrieval: 2.769 s
- Avg denoise: 0.601 s
- Avg APG inference: 7.98 s

## Concurrency
| concurrency | samples | avg_end_to_end_s | throughput_req_s |
| --- | --- | --- | --- |
| 5 | 50 | 31.131 | 0.154 |
| 10 | 50 | 66.034 | 0.134 |
| 20 | 50 | 107.895 | 0.159 |
