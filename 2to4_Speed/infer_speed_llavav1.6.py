import time
import warnings

import torch
from torch.sparse import to_sparse_semi_structured
from transformers import LlavaNextForConditionalGeneration

warnings.filterwarnings("ignore")


@torch.no_grad()
def sweep_m_dimensions_llava(model_path):
    print(f"🚀 Loading LLaVA-v1.6-Mistral model for M-Scaling stress test: {model_path}")

    # Load using LLaVA-v1.6's dedicated LlavaNext class
    model = LlavaNextForConditionalGeneration.from_pretrained(
        model_path,
        device_map="cuda",
        torch_dtype=torch.bfloat16,  # Optimal precision for RTX 5090
        low_cpu_mem_usage=True,
    )

    # --- Dynamic Layer Path Probing ---
    if hasattr(model.language_model, "layers"):
        target_layer = model.language_model.layers[0]
    elif hasattr(model.language_model, "model") and hasattr(model.language_model.model, "layers"):
        target_layer = model.language_model.model.layers[0]
    else:
        raise AttributeError(
            "Unable to locate Transformer layers in the model. Please check the model architecture."
        )
    # ----------------------------------

    # Extract representative linear modules (4 core projection types aligned with the benchmark table)
    target_modules = {
        "q_proj": target_layer.self_attn.q_proj,
        "k_proj": target_layer.self_attn.k_proj,
        "up_proj": target_layer.mlp.up_proj,
        "down_proj": target_layer.mlp.down_proj,
    }

    # Define M dimensions to sweep (from autoregressive decoding to long-context prefill)
    m_list = [1, 64, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536]

    print("\n📊 LLaVA-Mistral-7B M-Scaling Hardware Kernel Benchmark")
    print(
        f"{'M (Tokens)':<10} | {'q/o_proj':<10} | {'k/v_proj':<10} | {'up/gate':<10} | {'down_proj':<10}"
    )
    print("-" * 65)

    for m in m_list:
        speedups = {}
        for layer_type, module in target_modules.items():
            if not isinstance(module, torch.nn.Linear):
                speedups[layer_type] = 0.0
                continue

            in_features = module.weight.shape[1]

            # NVIDIA Sparse Tensor Cores require input dimensions to be multiples of 8
            if in_features % 8 != 0:
                speedups[layer_type] = 0.0
                continue

            try:
                # Clear VRAM fragmentation to prevent OOM at large M dimensions
                torch.cuda.empty_cache()

                # Generate synthetic input tensor
                X = torch.randn(m, in_features, device="cuda", dtype=torch.bfloat16)
                W_dense = module.weight

                # 1. Dense baseline benchmark (including warmup)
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

                # 2. Compressed 2:4 sparse inference benchmark (including warmup)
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

                # Explicitly release VRAM
                del X
                del W_compressed

            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    speedups[layer_type] = -1.0  # OOM marker
                    torch.cuda.empty_cache()

        # Output formatting helper
        def fmt(val):
            if val == -1.0:
                return "OOM"
            elif val == 0.0:
                return "N/A"
            return f"{val:.2f}x"

        print(
            f"{m:<10} | {fmt(speedups.get('q_proj', 0)):<10} | {fmt(speedups.get('k_proj', 0)):<10} | {fmt(speedups.get('up_proj', 0)):<10} | {fmt(speedups.get('down_proj', 0)):<10}"
        )

    print("-" * 65)


if __name__ == "__main__":
    # Path to the 2:4 pruned LLaVA-v1.6 model checkpoint
    sweep_m_dimensions_llava("./llava-v1.6-mistral-7b-cma-2-4-sparse")
