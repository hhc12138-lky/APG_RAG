# System Test Summary

## Single-run
- Samples: 30
- Avg end-to-end: 185.818 s
- Avg retrieval: 62.171 s
- Avg denoise: 55.426 s
- Avg APG inference: 119.187 s

## Concurrency
| concurrency | samples | avg_end_to_end_s | throughput_req_s |
| --- | --- | --- | --- |
| 5 | 50 | 231.542 | 0.021 |
| 10 | 50 | 521.72 | 0.018 |
| 20 | 26 | 611.589 | 0.02 |
