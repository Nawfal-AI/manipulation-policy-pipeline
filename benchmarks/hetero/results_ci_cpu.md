# Heterogeneous Inference Benchmark

- **CPU:** Intel(R) Xeon(R) 6973P-C (4 logical cores)
- **GPU:** none
- **Software:** torch 2.15.0+cpu, onnxruntime 1.32.0, providers ['AzureExecutionProvider', 'CPUExecutionProvider']
- **Method:** 30 warm-up iterations, 300 timed iterations per cell, CUDA synchronised, model = BC policy (8 -> 128 -> 128 -> 2)
- Skipped rows mean the hardware / execution provider was not present on this machine.

## Batch size = 1

| Target | p50 (ms) | p95 (ms) | p99 (ms) | Throughput (samples/s) |
|---|---|---|---|---|
| cpu_fp32 | 0.0194 | 0.0247 | 0.0398 | 48,794 |
| gpu_fp16 | - | - | - | no CUDA device |
| onnx_cpu | 0.0072 | 0.0092 | 0.0117 | 123,324 |
| onnx_cpu_int8 | 0.0099 | 0.0102 | 0.0139 | 98,968 |
| onnx_cuda | - | - | - | CUDAExecutionProvider not available |
| onnx_tensorrt_fp16 | - | - | - | TensorrtExecutionProvider not available |

## Batch size = 32

| Target | p50 (ms) | p95 (ms) | p99 (ms) | Throughput (samples/s) |
|---|---|---|---|---|
| cpu_fp32 | 0.0311 | 0.0372 | 0.0497 | 986,303 |
| gpu_fp16 | - | - | - | no CUDA device |
| onnx_cpu | 0.0152 | 0.0176 | 0.0296 | 2,000,716 |
| onnx_cpu_int8 | 0.0158 | 0.0162 | 0.0268 | 1,995,962 |
| onnx_cuda | - | - | - | CUDAExecutionProvider not available |
| onnx_tensorrt_fp16 | - | - | - | TensorrtExecutionProvider not available |

## Batch size = 256

| Target | p50 (ms) | p95 (ms) | p99 (ms) | Throughput (samples/s) |
|---|---|---|---|---|
| cpu_fp32 | 0.0866 | 0.0978 | 0.1042 | 2,907,228 |
| gpu_fp16 | - | - | - | no CUDA device |
| onnx_cpu | 0.0695 | 0.0869 | 0.093 | 3,517,630 |
| onnx_cpu_int8 | 0.0547 | 0.0702 | 0.0766 | 4,443,969 |
| onnx_cuda | - | - | - | CUDAExecutionProvider not available |
| onnx_tensorrt_fp16 | - | - | - | TensorrtExecutionProvider not available |
