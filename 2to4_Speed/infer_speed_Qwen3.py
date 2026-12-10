import numpy as np
import torch
from torch.sparse import to_sparse_semi_structured
from transformers import AutoModelForImageTextToText


@torch.no_grad()
def sweep_m_dimensions(model_path):
    print(f"🚀 Loading model for M-Scaling stress test: {model_path}")
    model = AutoModelForImageTextToText.from_pretrained(
        model_path, device_map="cuda", torch_dtype=torch.bfloat16, trust_remote_code=True
    )

    # Extract the first layer as a representative hardware proxy
    target_modules = {}
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear) and "model.layers.0." in name:
            layer_type = name.split(".")[-1]
            if layer_type in ["q_proj", "k_proj", "up_proj", "down_proj"]:
                target_modules[layer_type] = module

    # Define M dimensions to sweep (from autoregressive decoding to long-context prefill)
    m_list = [1, 64, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536]

    # Print table header
    print(
        f"\n{'M (Tokens)':<10} | {'q/o_proj':<10} | {'k/v_proj':<10} | {'up/gate':<10} | {'down_proj':<10}"
    )
    print("-" * 65)

    for m in m_list:
        speedups = {}
        for layer_type, module in target_modules.items():
            W_dense = module.weight
            X = torch.randn(m, W_dense.shape[1], device="cuda", dtype=torch.bfloat16)

            # Dense warmup and latency benchmarking
            for _ in range(10):
                torch.matmul(X, W_dense.t())
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(50):
                torch.matmul(X, W_dense.t())
            end.record()
            torch.cuda.synchronize()
            dense_time = start.elapsed_time(end) / 50

            # Sparse compression, warmup, and latency benchmarking
            W_compressed = to_sparse_semi_structured(W_dense)
            for _ in range(10):
                torch.matmul(X, W_compressed.t())
            start.record()
            for _ in range(50):
                torch.matmul(X, W_compressed.t())
            end.record()
            torch.cuda.synchronize()
            sparse_time = start.elapsed_time(end) / 50

            speedups[layer_type] = dense_time / sparse_time

        # Format and print speedup for the current M dimension
        print(
            f"{m:<10} | {speedups['q_proj']:<10.2f}x | {speedups['k_proj']:<10.2f}x | {speedups['up_proj']:<10.2f}x | {speedups['down_proj']:<10.2f}x"
        )


if __name__ == "__main__":
    # Ensure the model path is valid
    sweep_m_dimensions("./qwen3-vl-cma-Log-2to4-sparse")
