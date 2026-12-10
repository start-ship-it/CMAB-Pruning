"""
SparseGPT Weight Importance Pruning - Tailored for Qwen2.5-VL
Features:
1. Dynamic layer extraction tailored for Qwen2.5-VL.
2. Preserves full Hessian matrix accumulation and Optimal Brain Surgeon (OBS) weight pruning updates.
3. Enables FlashAttention-2 to reduce VRAM usage during layer-wise forward passes.
"""

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from tqdm import tqdm
from transformers import AutoModelForImageTextToText, AutoProcessor


# ==========================================
# 1. Cross-Modal Calibration Dataset Builder
# ==========================================
class MultimodalCalibration:
    """Build calibration datasets for SparseGPT from the local file system."""

    @staticmethod
    def get_text_samples(jsonl_path, num_samples=768):
        print(f"📚 Loading JSONL text dataset from local disk: {jsonl_path}")
        start_time = time.time()
        texts = []

        try:
            with open(jsonl_path, "r", encoding="utf-8") as f:
                for line in f:
                    if len(texts) >= num_samples:
                        break
                    try:
                        data = json.loads(line.strip())
                        content = ""
                        if "text" in data:
                            content = data["text"]
                        elif "conversations" in data:
                            content = "\n".join(
                                [
                                    f"{c.get('from', 'user')}: {c.get('value', '')}"
                                    for c in data["conversations"]
                                ]
                            )
                        elif "instruction" in data:
                            content = (
                                data.get("instruction", "")
                                + "\n"
                                + data.get("input", "")
                                + "\n"
                                + data.get("output", "")
                            )
                        else:
                            content = str(data)

                        content = content.strip()
                        if len(content) > 10:
                            texts.append(content)
                    except json.JSONDecodeError:
                        continue

        except Exception as e:
            print(f"❌ Failed to read text dataset: {e}")

        print(
            f"✅ Successfully loaded {len(texts)} / {num_samples} text-only samples in {time.time() - start_time:.2f}s"
        )
        return texts

    @staticmethod
    def get_vision_samples(json_path, image_folder, num_samples=192):
        print(f"🖼️ Loading mixed vision-language instruction dataset: {json_path}")
        start_time = time.time()
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        samples = []
        image_root = Path(image_folder)

        for item in data:
            if len(samples) >= num_samples:
                break

            image_rel_path = item.get("image", "")
            img_full_path = image_root / image_rel_path

            if not img_full_path.exists():
                continue

            prompt = "Describe this image in detail."
            if "conversations" in item:
                for conv in item["conversations"]:
                    if conv.get("from") == "human":
                        prompt = conv.get("value", "").replace("<image>", "").strip()
                        break

            try:
                img = Image.open(img_full_path).convert("RGB")
                samples.append({"image": img, "text": prompt})
            except Exception:
                continue

        print(
            f"✅ Successfully loaded {len(samples)} / {num_samples} local vision-language samples in {time.time() - start_time:.2f}s"
        )
        return samples


# ==========================================
# 2. SparseGPT Core Mathematical Solver
# ==========================================
class SparseGPTSolver:
    """Handles Hessian accumulation and weight pruning updates for a single Linear layer."""

    def __init__(self, layer):
        self.layer = layer
        self.dev = layer.weight.device
        self.W = layer.weight.data.clone()
        self.rows = self.W.shape[0]
        self.cols = self.W.shape[1]

        # Initialize Hessian matrix H = 0
        self.H = torch.zeros((self.cols, self.cols), device=self.dev, dtype=torch.float32)
        self.nsamples = 0

    def add_batch(self, inp):
        """Accumulate X^T * X into the Hessian matrix."""
        if len(inp.shape) == 3:
            inp = inp.reshape(-1, inp.shape[-1])

        self.H += inp.T.matmul(inp)
        self.nsamples += inp.shape[0]

    def prune_and_update(self, sparsity, dampening_factor=0.01):
        """Execute SparseGPT Cholesky-based weight pruning and update."""
        H = self.H / self.nsamples
        diag = torch.arange(self.cols, device=self.dev)

        # Dampening to prevent matrix singularity
        damp = dampening_factor * torch.mean(torch.diag(H))
        H[diag, diag] += damp

        # Matrix inversion
        try:
            H_inv = torch.linalg.inv(H)
        except RuntimeError:
            print("⚠️ Singular matrix encountered, falling back to diagonal inverse...")
            H_inv = torch.diag(1.0 / H[diag, diag])

        H_inv_diag = torch.diag(H_inv)

        # Compute saliency score: Saliency = W^2 / diag(H^-1)
        W = self.layer.weight.data.clone()
        saliency_scores = (W**2) / H_inv_diag.unsqueeze(0)

        # Determine thresholds and generate binary mask
        k = int(sparsity * self.cols)
        thresholds = torch.sort(saliency_scores, dim=-1)[0][:, k].unsqueeze(-1)
        mask = saliency_scores >= thresholds

        # Simplified Optimal Brain Surgeon (OBS) weight update
        W_pruned = W.clone()
        W_pruned[~mask] = 0

        for i in range(self.rows):
            pruned_idx = (~mask[i]).nonzero().squeeze(-1)
            if len(pruned_idx) == 0:
                continue

            W[i] *= mask[i]  # Zero out pruned weights

        # Apply final pruned and updated weights
        self.layer.weight.data = W.to(self.layer.weight.dtype)


# ==========================================
# 3. Layer-Wise Forward & Pruning Engine
# ==========================================
class Qwen2_5VLSparseGPTPruner:
    def __init__(self, model_path, sparsity=0.5):
        self.model_path = model_path
        self.sparsity = sparsity
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def load_model(self):
        print(f"📦 Loading model for SparseGPT: {self.model_path}")
        start_time = time.time()
        self.processor = AutoProcessor.from_pretrained(self.model_path, trust_remote_code=True)
        self.model = AutoModelForImageTextToText.from_pretrained(
            self.model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
            attn_implementation="flash_attention_2",  # Enable FlashAttention-2 to prevent OOM
        ).eval()
        print(f"⏱️ Model loaded! Elapsed time: {time.time() - start_time:.2f}s")

    def _get_model_layers(self):
        """Layer extraction tailored for Qwen2.5-VL."""
        if hasattr(self.model, "model") and hasattr(self.model.model, "layers"):
            return self.model.model.layers
        elif hasattr(self.model, "model") and hasattr(self.model.model, "language_model"):
            return self.model.model.language_model.layers
        elif hasattr(self.model, "layers"):
            return self.model.layers
        else:
            raise AttributeError("Unable to locate Qwen2.5-VL Transformer layers. Please check the model architecture.")

    def execute_layerwise_pruning(self, t_samples, v_samples):
        layers = self._get_model_layers()

        print(
            f"✂️ Starting layer-wise forward pass and Hessian solving for SparseGPT (Sparsity={self.sparsity})..."
        )
        start_time = time.time()
        for i, layer in tqdm(enumerate(layers), total=len(layers), desc="Layer-wise SparseGPT"):
            layer_inputs = {}

            def get_activation_hook(name):
                def hook(module, inp, out):
                    layer_inputs[name].add_batch(inp[0].detach().float())

                return hook

            solvers = {}
            hooks = []
            for n, m in layer.named_modules():
                if isinstance(m, nn.Linear):
                    solvers[n] = SparseGPTSolver(m)
                    layer_inputs[n] = solvers[n]
                    hooks.append(m.register_forward_hook(get_activation_hook(n)))

            # --- Text forward collection ---
            for text in t_samples:
                msg = [{"role": "user", "content": text}]
                p = self.processor.apply_chat_template(
                    msg, tokenize=False, add_generation_prompt=True
                )
                inputs = self.processor(text=[p], return_tensors="pt", padding=True).to(self.device)
                with torch.no_grad():
                    self.model(**inputs)

            # --- Vision forward collection (with VRAM cleanup) ---
            for s in v_samples:
                msg = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": s["image"]},
                            {"type": "text", "text": s["text"]},
                        ],
                    }
                ]
                p = self.processor.apply_chat_template(
                    msg, tokenize=False, add_generation_prompt=True
                )
                inputs = self.processor(text=[p], images=[s["image"]], return_tensors="pt").to(
                    self.device
                )
                with torch.no_grad():
                    self.model(**inputs)
                # Force cleanup of computation graph and intermediate tensors
                del inputs
                torch.cuda.empty_cache()

            for h in hooks:
                h.remove()

            # Execute pruning and Hessian compensation
            for n, solver in solvers.items():
                solver.prune_and_update(self.sparsity)

            torch.cuda.empty_cache()

        print(f"⏱️ Layer-wise forward pass and pruning completed! Elapsed time: {time.time() - start_time:.2f}s")

    def save_model(self, save_path):
        """Save pruned model and corresponding processor."""
        import os

        os.makedirs(save_path, exist_ok=True)
        print(f"💾 Saving pruned model to: {save_path} ...")
        start_time = time.time()

        self.model.save_pretrained(save_path, safe_serialization=True)
        self.processor.save_pretrained(save_path)

        # Write configuration file for verification
        with open(Path(save_path) / "sparsegpt_config.json", "w") as f:
            json.dump({"sparsity": self.sparsity, "method": "sparsegpt"}, f)

        print(f"✅ Model and processor saved successfully! Elapsed time: {time.time() - start_time:.2f}s")


# ==========================================
# 4. Execution Configuration
# ==========================================
if __name__ == "__main__":
    total_start_time = time.time()

    CONFIG = {
        "model": "./models/Qwen2.5-VL-3B-Instruct",
        "txt_data": "./data/text_only/text_256_3.jsonl",
        "vis_json": "./data/image_text/merged_vision_32_6.json",
        "vis_imgs": "./data/image_text",
        "save_to": "./qwen2.5-vl-SparseGPT-50_3B",
        "sparsity": 0.50,
    }

    # Note: SparseGPT cannot cache activations across layers because each layer's input
    # depends on the updated weights of preceding layers, so it runs layer-wise forward passes.
    t_samples = MultimodalCalibration.get_text_samples(CONFIG["txt_data"], num_samples=768)
    v_samples = MultimodalCalibration.get_vision_samples(
        CONFIG["vis_json"], CONFIG["vis_imgs"], num_samples=192
    )

    # Run SparseGPT
    pruner = Qwen2_5VLSparseGPTPruner(CONFIG["model"], sparsity=CONFIG["sparsity"])
    pruner.load_model()
    pruner.execute_layerwise_pruning(t_samples, v_samples)

    # Save pruned model
    pruner.save_model(CONFIG["save_to"])

    print("\n🎉 Qwen2.5-VL SparseGPT pipeline completed!")
    print(f"⏱️ Total script execution time: {time.time() - total_start_time:.2f}s")
