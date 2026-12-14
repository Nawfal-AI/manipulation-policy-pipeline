# Heterogeneous Inference Benchmark

- **CPU:** Intel(R) Xeon(R) CPU @ 2.00GHz (4 logical cores)
- **GPU:** Tesla T4
- **Software:** torch 2.11.0+cu130, onnxruntime 1.32.0, providers ['TensorrtExecutionProvider', 'CUDAExecutionProvider', 'CPUExecutionProvider']
- **Method:** 30 warm-up iterations, 300 timed iterations per cell, CUDA synchronised, model = BC policy (8 -> 128 -> 128 -> 2)
- Skipped rows mean the hardware / execution provider was not present on this machine.

## Batch size = 1

| Target | p50 (ms) | p95 (ms) | p99 (ms) | Throughput (samples/s) |
|---|---|---|---|---|
| cpu_fp32 | 0.0534 | 0.0843 | 0.118 | 17,154 |
| gpu_fp16 | 0.1322 | 0.1647 | 0.244 | 7,327 |
| onnx_cpu | 0.0168 | 0.0266 | 0.0376 | 54,376 |
| onnx_cpu_int8 | 0.03 | 0.0444 | 0.0521 | 31,358 |
| onnx_cuda | 0.0845 | 0.1209 | 0.175 | 11,018 |
| onnx_tensorrt_fp16 | - | - | - | TensorRT libraries not loadable; ORT fell back to CUDA EP |

## Batch size = 32

| Target | p50 (ms) | p95 (ms) | p99 (ms) | Throughput (samples/s) |
|---|---|---|---|---|
| cpu_fp32 | 0.0972 | 0.1874 | 0.2116 | 297,494 |
| gpu_fp16 | 0.1589 | 0.2097 | 0.3204 | 193,097 |
| onnx_cpu | 0.0402 | 0.0565 | 0.0669 | 766,768 |
| onnx_cpu_int8 | 0.0507 | 0.0739 | 0.0966 | 611,323 |
| onnx_cuda | 0.1092 | 0.1263 | 0.1395 | 287,734 |
| onnx_tensorrt_fp16 | - | - | - | TensorRT libraries not loadable; ORT fell back to CUDA EP |

## Batch size = 256

| Target | p50 (ms) | p95 (ms) | p99 (ms) | Throughput (samples/s) |
|---|---|---|---|---|
| cpu_fp32 | 0.1763 | 0.2625 | 0.3389 | 1,372,678 |
| gpu_fp16 | 0.1417 | 0.1873 | 0.3154 | 1,722,458 |
| onnx_cpu | 0.1195 | 0.1712 | 0.2253 | 2,036,829 |
| onnx_cpu_int8 | 0.1326 | 0.1825 | 0.2433 | 1,855,845 |
| onnx_cuda | 0.1211 | 0.166 | 0.2091 | 2,022,462 |
| onnx_tensorrt_fp16 | - | - | - | TensorRT libraries not loadable; ORT fell back to CUDA EP |
