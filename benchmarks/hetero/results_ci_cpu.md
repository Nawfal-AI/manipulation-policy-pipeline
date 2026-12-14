# Heterogeneous Inference Benchmark

- **CPU:** AMD EPYC 9V74 80-Core Processor (4 logical cores)
- **GPU:** none
- **Software:** torch 2.15.0+cpu, onnxruntime 1.32.0, providers ['AzureExecutionProvider', 'CPUExecutionProvider']
- **Method:** 30 warm-up iterations, 300 timed iterations per cell, CUDA synchronised, model = BC policy (8 -> 128 -> 128 -> 2)
- Skipped rows mean the hardware / execution provider was not present on this machine.

## Batch size = 1

| Target | p50 (ms) | p95 (ms) | p99 (ms) | Throughput (samples/s) |
|---|---|---|---|---|
| cpu_fp32 | 0.0215 | 0.0226 | 0.0311 | 45,721 |
| gpu_fp16 | - | - | - | no CUDA device |
| onnx_cpu | 0.0092 | 0.0111 | 0.0179 | 105,471 |
| onnx_cpu_int8 | 0.0115 | 0.0136 | 0.0165 | 84,695 |
| onnx_cuda | - | - | - | CUDAExecutionProvider not available |
| onnx_tensorrt_fp16 | - | - | - | TensorrtExecutionProvider not available |

## Batch size = 32

| Target | p50 (ms) | p95 (ms) | p99 (ms) | Throughput (samples/s) |
|---|---|---|---|---|
| cpu_fp32 | 0.0362 | 0.0387 | 0.054 | 866,638 |
| gpu_fp16 | - | - | - | no CUDA device |
| onnx_cpu | 0.0209 | 0.0221 | 0.0331 | 1,503,364 |
| onnx_cpu_int8 | 0.0192 | 0.0199 | 0.0301 | 1,638,793 |
| onnx_cuda | - | - | - | CUDAExecutionProvider not available |
| onnx_tensorrt_fp16 | - | - | - | TensorrtExecutionProvider not available |

## Batch size = 256

| Target | p50 (ms) | p95 (ms) | p99 (ms) | Throughput (samples/s) |
|---|---|---|---|---|
| cpu_fp32 | 0.0997 | 0.1181 | 0.1261 | 2,517,224 |
| gpu_fp16 | - | - | - | no CUDA device |
| onnx_cpu | 0.0856 | 0.0969 | 0.114 | 2,925,283 |
| onnx_cpu_int8 | 0.0533 | 0.0634 | 0.0687 | 4,729,142 |
| onnx_cuda | - | - | - | CUDAExecutionProvider not available |
| onnx_tensorrt_fp16 | - | - | - | TensorrtExecutionProvider not available |
