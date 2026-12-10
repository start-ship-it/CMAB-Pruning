<img width="50%" height="50%" alt="Figure7a_01" src="https://github.com/user-attachments/assets/339505de-b00f-4fa3-bd89-4d04e2f6d1ab" />
<img width="50%" height="50%" alt="Figure7b_01" src="https://github.com/user-attachments/assets/b3e9ad2f-9c7c-4c9e-abcb-0f2ffe65bfe3" />
<img width="50%" height="50%" alt="Fig_Qwen3_GQA_Only_01" src="https://github.com/user-attachments/assets/bda03a25-7c6b-49b6-b77a-7a193c41b37b" />

### ⚡ 2:4 Structured Sparsity Kernel Speedup (M-Scaling)

Speedup ratios (`Dense Latency / 2:4 Sparse Latency`) across sequence lengths $M \in [1, 65536]$ using PyTorch `to_sparse_semi_structured` on NVIDIA Sparse Tensor Cores (values exceeding the `1.00x` break-even point are highlighted in **bold**):

**1. LLaVA-v1.6-Mistral-7B (GQA Architecture)**

| M (Tokens) | `q/o_proj` | `k/v_proj` | `up/gate_proj` | `down_proj` |
| :---: | :---: | :---: | :---: | :---: |
| 1 | 0.03x | 0.02x | 0.09x | 0.13x |
| 64 | 0.05x | 0.03x | 0.17x | 0.19x |
| 256 | 0.10x | 0.03x | 0.34x | 0.26x |
| 512 | 0.17x | 0.05x | 0.67x | 0.48x |
| 1024 | 0.34x | 0.10x | 1.00x | **1.16x** |
| 2048 | 0.66x | 0.17x | **1.80x** | **1.88x** |
| 4096 | **1.33x** | 0.30x | **1.65x** | **2.03x** |
| 8192 | **1.84x** | 0.67x | **1.61x** | **1.74x** |
| 16384 | **1.68x** | **1.35x** | **1.57x** | **1.59x** |
| 32768 | **1.58x** | **1.79x** | **1.57x** | **1.55x** |
| 65536 | **1.54x** | **1.65x** | **1.56x** | **1.54x** |

**2. LLaVA-1.5-7B (MHA Architecture)**

| M (Tokens) | `q/o_proj` | `k/v_proj` | `up/gate_proj` | `down_proj` |
| :---: | :---: | :---: | :---: | :---: |
| 1 | 0.03x | 0.03x | 0.09x | 0.10x |
| 64 | 0.05x | 0.05x | 0.17x | 0.14x |
| 256 | 0.10x | 0.08x | 0.34x | 0.21x |
| 512 | 0.17x | 0.16x | 0.51x | 0.38x |
| 1024 | 0.29x | 0.32x | 1.00x | 0.81x |
| 2048 | 0.65x | 0.65x | **1.66x** | **1.77x** |
| 4096 | **1.32x** | **1.33x** | **1.76x** | **2.06x** |
| 8192 | **1.81x** | **1.82x** | **1.65x** | **1.75x** |
| 16384 | **1.65x** | **1.65x** | **1.58x** | **1.62x** |
| 32768 | **1.58x** | **1.58x** | **1.56x** | **1.57x** |
| 65536 | **1.55x** | **1.57x** | **1.56x** | **1.54x** |

**3. Qwen3-VL-8B-Instruct (GQA Architecture)**

| M (Tokens) | `q/o_proj` | `k/v_proj` | `up/gate_proj` | `down_proj` |
| :---: | :---: | :---: | :---: | :---: |
| 1 | 0.03x | 0.02x | 0.10x | 0.11x |
| 64 | 0.05x | 0.03x | 0.17x | 0.16x |
| 256 | 0.10x | 0.03x | 0.35x | 0.23x |
| 512 | 0.17x | 0.05x | 0.67x | 0.43x |
| 1024 | 0.34x | 0.10x | 1.00x | **1.01x** |
| 2048 | 0.67x | 0.17x | **1.66x** | **1.92x** |
| 4096 | **1.35x** | 0.34x | **1.77x** | **2.08x** |
| 8192 | **1.85x** | 0.68x | **1.64x** | **1.77x** |
| 16384 | **1.68x** | **1.39x** | **1.57x** | **1.63x** |
| 32768 | **1.59x** | **1.79x** | **1.57x** | **1.59x** |
| 65536 | **1.56x** | **1.63x** | **1.56x** | **1.57x** |

*Note: **Bold** values indicate speedups exceeding the 1.00x break-even threshold over dense execution.*
