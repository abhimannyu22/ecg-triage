| Model | Size (MB) | Test AUROC 12-lead | Test AUROC Lead I | Latency p50 (ms) | Latency p95 (ms) |
|---|---|---|---|---|---|
| PyTorch (.pt) | 5.08 | - | - | - | - |
| ONNX float32 | 5.10 | 0.9261 | 0.8358 | 6.97 | 11.32 |
| ONNX int8 | 1.36 | 0.9258 | 0.8343 | 1.59 | 3.37 |

PyTorch vs ONNX float32 max probability difference (200 test ECGs): 1.79e-07
Latency: model only (no preprocessing), batch of 1, 1 CPU thread, 300 timed runs after 20 warm-up runs.
Hardware: laptop with a 10th-generation Intel Core i3 CPU, Windows, Python 3.14, ONNX Runtime on the CPU.
