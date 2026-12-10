import time
import warnings

import torch
from torch.sparse import to_sparse_semi_structured

warnings.filterwarnings("ignore")


def create_2_4_mask(tensor):
    reshaped = tensor.view(-1, 4)
    _, indices = reshaped.abs().topk(2, dim=1, largest=False)
    mask = torch.ones_like(reshaped, dtype=torch.bool)
    mask.scatter_(1, indices, False)
    return (reshaped * mask).view_as(tensor)


def measure_latency(func, *args, num_iters=1000, warmup=200):
    # Increase warmup iterations to ensure cuSPARSELt kernels are fully compiled and cached
    for _ in range(warmup):
        func(*args)
    torch.cuda.synchronize()

    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)

    start_event.record()
    for _ in range(num_iters):
        func(*args)
    end_event.record()
    torch.cuda.synchronize()

    return start_event.elapsed_time(end_event) / num_iters


@torch.no_grad()  # Disable gradient computation for pure forward inference benchmarking
def run_benchmark(M, K, N):
    print(f"[{M:^4} x {K}] * [{K} x {N:^4}]", end=" | ")

    # Ensure aligned memory allocation to trigger Tensor Core execution
    X = torch.randn(M, K, dtype=torch.float16, device="cuda")
    W_dense = torch.randn(N, K, dtype=torch.float16, device="cuda")

    W_24_sparse = create_2_4_mask(W_dense)
    W_compressed = to_sparse_semi_structured(W_24_sparse)

    def forward_dense():
        return torch.matmul(X, W_dense.t())

    def forward_sparse():
        return torch.matmul(X, W_compressed.t())

    lat_dense = measure_latency(forward_dense)
    lat_sparse = measure_latency(forward_sparse)

    speedup = lat_dense / lat_sparse

    # Format output
    print(
        f"Dense: {lat_dense:6.4f} ms | Sparse: {lat_sparse:6.4f} ms | Speedup: {speedup:5.2f}x"
    )

    # Release VRAM
    del X, W_dense, W_24_sparse, W_compressed
    torch.cuda.empty_cache()


def main():
    print("=" * 60)
    print(f"🚀 GPU: {torch.cuda.get_device_name(0)}")
    print(
        f"🔥 PyTorch cuSPARSELt backend available: {torch.backends.cusparselt.is_available()}"
    )
    print("=" * 60)

    # Scale K and N up to 8192 to saturate RTX 5090 compute throughput
    K = 8192
    N = 8192

    # Sweep across different sequence lengths (M)
    # M=1 simulates autoregressive decoding; M=128~2048 simulates prompt prefill

    # m_values = [1, 16, 64, 256, 1024, 4096]

    # print("Dimension (M x K * K x N) | Benchmark Result")
    # print("-" * 60)

    # for M in m_values:
    #     run_benchmark(M, K, N)

    m_values = [1, 256, 1024, 4096, 8192, 16384]

    print("Dimension (M x K * K x N) | Benchmark Result")
    print("-" * 65)
    print(
        f"{'Dimension (M x K x N)':<22} | {'Dense (ms)':<10} | {'Sparse (ms)':<10} | {'Speedup'}"
    )
    print("-" * 65)

    for M in m_values:
        run_benchmark(M, K, N)

    print("-" * 60)
    print("💡 Reference Notes:")
    print(
        "1. Speedups < 1.0x at small M indicate kernel launch overhead exceeding compute time or memory-bandwidth bottlenecks."
    )
    print(
        "2. As M increases and speedup approaches 1.5x–1.8x, underlying Sparse Tensor Cores are effectively utilized."
    )


if __name__ == "__main__":
    main()
