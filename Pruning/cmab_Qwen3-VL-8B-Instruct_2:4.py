"""
Cross-Modal Activation Weight Importance Pruning — 2:4 Structured Sparsity (Tensor Core Acceleration Friendly)
Upgraded with Information-Theoretic Cross-Modal Gating (IT-CMG) dynamic adaptive balancing factor.
Logarithmic smoothing normalization (Log1p) with dynamic balancing factor.
Includes: execution timing statistics, activation caching, balanced JSONL/JSON data loading, and block-wise 2:4 mask generation.
"""

import json
import time  # Used for execution timing statistics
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
    """Build calibration datasets for CMA-Pruning from the local file system."""

    @staticmethod
    def get_text_samples(jsonl_path, num_samples=768):
        """Load mixed text-only calibration samples from a .jsonl file."""
        print(f"📚 Loading JSONL text dataset from local disk: {jsonl_path}")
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

        print(f"✅ Successfully loaded {len(texts)} / {num_samples} text-only samples.")
        return texts

    @staticmethod
    def get_vision_samples(json_path, image_folder, num_samples=192):
        """Load the globally merged vision-language JSON dataset and resolve relative image paths."""
        print(f"🖼️ Loading mixed vision-language instruction dataset: {json_path}")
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
                print(f"⚠️ Image not found, skipped: {img_full_path}")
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
            except Exception as e:
                print(f"⚠️ Error reading image {img_full_path}: {e}")
                continue

        print(
            f"✅ Successfully loaded {len(samples)} / {num_samples} local vision-language samples."
        )
        return samples


# ==========================================
# 2. CMA Core: Activation Profiler (IT-CMG)
# ==========================================
class CMAProfiler:
    def __init__(self, model):
        self.model = model
        self.hooks = []
        self.act_stats = {}
        self.current_mode = None

    def register_hooks(self):
        self.remove_hooks()

        def make_hook(name):
            def hook(module, input, output):
                x = input[0].detach()
                dim = x.shape[-1]
                x_flat = x.view(-1, dim)

                sq_sum = torch.sum(x_flat.pow(2), dim=0).cpu().double()
                count = x_flat.shape[0]
                if name not in self.act_stats:
                    self.act_stats[name] = {
                        "t_sq": torch.zeros(dim, dtype=torch.float64),
                        "t_cnt": 0,
                        "v_sq": torch.zeros(dim, dtype=torch.float64),
                        "v_cnt": 0,
                    }

                if self.current_mode == "txt":
                    self.act_stats[name]["t_sq"] += sq_sum
                    self.act_stats[name]["t_cnt"] += count
                else:
                    self.act_stats[name]["v_sq"] += sq_sum
                    self.act_stats[name]["v_cnt"] += count

            return hook

        # Preserve Qwen3-VL language model layer hierarchy
        for i, layer in enumerate(self.model.model.language_model.layers):
            for n, m in layer.named_modules():
                if isinstance(m, nn.Linear):
                    full_name = f"layer_{i}_{n}"
                    self.hooks.append(m.register_forward_hook(make_hook(full_name)))

    def remove_hooks(self):
        for h in self.hooks:
            h.remove()
        self.hooks = []

    # ========== Core Gating Mechanism: IT-CMG Dynamic Adaptive Gating ==========
    def get_cma_norms(self, name, sparsity=0.5, omega=1.0, tau_0=1.0, gamma=1):
        """Pure Information-Theoretic Cross-Modal Gating (IT-CMG) dynamic adaptive mechanism."""
        s = self.act_stats[name]
        eps = 1e-8

        a_t = torch.sqrt(s["t_sq"] / s["t_cnt"]) if s["t_cnt"] > 0 else torch.zeros_like(s["t_sq"])
        a_v = torch.sqrt(s["v_sq"] / s["v_cnt"]) if s["v_cnt"] > 0 else torch.zeros_like(s["v_sq"])
        a_t, a_v = a_t.float(), a_v.float()

        # Logarithmic smoothing (Log1p)
        log_t = torch.log1p(a_t)
        log_v = torch.log1p(a_v)

        # Infinity-norm normalization
        norm_t = log_t / (torch.max(log_t) + eps)
        norm_v = log_v / (torch.max(log_v) + eps)

        # Probability space distribution
        p_t = norm_t / (torch.sum(norm_t) + eps)
        p_v = norm_v / (torch.sum(norm_v) + eps)

        # Energy term E_l
        energy_t = torch.sum(norm_t.pow(2))
        energy_v = torch.sum(norm_v.pow(2))
        E_l = torch.log((energy_v + eps) / (energy_t + eps))

        # Modality-specific variance contrast
        var_t = torch.var(norm_t)
        var_v = torch.var(norm_v)
        delta_sigma_l = (var_v - var_t) / (var_v + var_t + eps)

        # Jensen-Shannon divergence (JS Div)
        M = 0.5 * (p_v + p_t)
        kl_v = torch.sum(p_v * torch.log((p_v + eps) / (M + eps)))
        kl_t = torch.sum(p_t * torch.log((p_t + eps) / (M + eps)))
        js_div = 0.5 * kl_v + 0.5 * kl_t

        # Unconstrained routing logits G_l
        G_l = E_l + omega * delta_sigma_l * js_div

        # Sparsity-aware temperature modulation (physical sparsity is fixed at 0.5 for 2:4)
        tau = tau_0 * ((1.0 - sparsity) ** gamma)
        tau = max(tau, 1e-4)

        # Final adaptive balancing factor lambda_l
        lambda_l = 1.0 / (1.0 + torch.exp(-G_l / tau))

        # Cross-modal activation fusion
        act_total = lambda_l * norm_v + (1.0 - lambda_l) * norm_t

        return act_total, lambda_l.item()

    # =========================================================================


# ==========================================
# 3. Pruning Execution Engine (IT-CMG + 2:4 Structured Sparsity)
# ==========================================
class Qwen3VLCmaPruner2to4:
    # ========== Initialize with IT-CMG hyperparameters ==========
    def __init__(self, model_path, omega=1.0, tau_0=1.0, gamma=1):
        self.model_path = model_path
        self.sparsity = 0.5  # Physical sparsity is fixed at 0.5 for 2:4 structured pruning
        self.omega = omega
        self.tau_0 = tau_0
        self.gamma = gamma
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.processor = None
        self.profiler = None
        self.sparse_masks = {}
        self.detailed_lambdas = {}  # Record layer-wise dynamic lambda values

    def load_model(self):
        print(f"📦 Loading Qwen3-VL from: {self.model_path}")
        start_time = time.time()

        self.processor = AutoProcessor.from_pretrained(self.model_path, trust_remote_code=True)
        self.model = AutoModelForImageTextToText.from_pretrained(
            self.model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        ).eval()

        print(f"⏱️ Model loaded! Elapsed time: {time.time() - start_time:.2f}s")

    def run_calibration(self, txt_p, vis_j, vis_i, num_text=768, num_vision=192):
        print("▶️ Starting multimodal forward calibration (collecting activations)...")
        start_time = time.time()

        t_samples = MultimodalCalibration.get_text_samples(txt_p, num_text)
        v_samples = MultimodalCalibration.get_vision_samples(vis_j, vis_i, num_vision)

        self.profiler = CMAProfiler(self.model)
        self.profiler.register_hooks()

        self.profiler.current_mode = "txt"
        for text in tqdm(t_samples, desc="Processing Text"):
            msg = [{"role": "user", "content": text}]
            p = self.processor.apply_chat_template(
                msg, tokenize=False, add_generation_prompt=True
            )
            inputs = self.processor(text=[p], return_tensors="pt", padding=True).to(self.device)
            with torch.no_grad():
                self.model(**inputs)

        self.profiler.current_mode = "vis"
        for s in tqdm(v_samples, desc="Processing Vision"):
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
            del inputs
            torch.cuda.empty_cache()
        self.profiler.remove_hooks()
        print(f"⏱️ Forward calibration completed in: {time.time() - start_time:.2f}s")

    def save_calibration_stats(self, save_path):
        print(f"💾 Saving activation statistics to: {save_path}")
        torch.save(self.profiler.act_stats, save_path)
        print("✅ Activation statistics cache saved successfully!")

    def load_calibration_stats(self, load_path):
        print(f"🔄 Loading activation statistics cache from: {load_path}...")
        start_time = time.time()
        if self.profiler is None:
            self.profiler = CMAProfiler(self.model)
        self.profiler.act_stats = torch.load(load_path, map_location="cpu", weights_only=False)
        print(f"✅ Activation cache loaded! Elapsed time: {time.time() - start_time:.2f}s")

    # ========== Execute IT-CMG 2:4 Structured Pruning ==========
    def execute_pruning_2to4(self):
        print(
            f"✂️ Executing IT-CMG 2:4 structured pruning "
            f"(Omega={self.omega}, Tau0={self.tau_0}, Gamma={self.gamma})..."
        )
        start_time = time.time()

        for i, layer in tqdm(
            enumerate(self.model.model.language_model.layers),
            total=len(self.model.model.language_model.layers),
        ):
            for n, m in layer.named_modules():
                if isinstance(m, nn.Linear):
                    name = f"layer_{i}_{n}"

                    # 1. Compute IT-CMG adaptive activation norms and dynamic lambda
                    a_cma, dyn_lambda = self.profiler.get_cma_norms(
                        name=name,
                        sparsity=self.sparsity,
                        omega=self.omega,
                        tau_0=self.tau_0,
                        gamma=self.gamma,
                    )
                    a_cma = a_cma.to(m.weight.device)
                    self.detailed_lambdas[name] = float(dyn_lambda)

                    # 2. Compute element-wise importance scores
                    s_score = torch.abs(m.weight.data) * a_cma.unsqueeze(0)

                    out_features, in_features = m.weight.shape

                    # Hardware requirement: input channels must be divisible by 4
                    if in_features % 4 != 0:
                        print(
                            f"⚠️ Skipping {name}: in_features={in_features} is not divisible by 4."
                        )
                        continue

                    # 3. Generate 2:4 structured binary mask
                    s_score_blocks = s_score.view(out_features, in_features // 4, 4)
                    _, top2_indices = torch.topk(s_score_blocks, k=2, dim=-1)
                    mask_blocks = torch.zeros_like(s_score_blocks, dtype=torch.bool)
                    mask_blocks.scatter_(dim=-1, index=top2_indices, value=True)
                    mask = mask_blocks.view(out_features, in_features).to(m.weight.dtype)

                    # 4. Zero out pruned weights and store mask
                    m.weight.data.mul_(mask)
                    self.sparse_masks[name] = mask.detach().cpu().bool()

        print(
            f"⏱️ 2:4 pruning mask computation and weight truncation completed in: "
            f"{time.time() - start_time:.2f}s"
        )

    def save(self, path):
        print(f"💾 Saving pruned model to: {path}")
        start_time = time.time()

        Path(path).mkdir(parents=True, exist_ok=True)

        # 1. Save model weights and processor
        self.model.save_pretrained(path, safe_serialization=True)
        self.processor.save_pretrained(path)

        # 2. Save pruning configuration (IT-CMG hyperparameters)
        with open(Path(path) / "cma_config_2to4.json", "w") as f:
            json.dump(
                {
                    "mode": "2:4_structured_sparse",
                    "sparsity": 0.5,
                    "gating_mode": "Pure Information-Theoretic Adaptive (IT-CMG)",
                    "omega": self.omega,
                    "tau_0": self.tau_0,
                    "gamma": self.gamma,
                },
                f,
                indent=4,
            )

        # 3. Save binary 2:4 sparsity mask dictionary
        mask_path = Path(path) / "cma_2to4_masks.pt"
        torch.save(self.sparse_masks, mask_path)
        print(f"💾 Binary 2:4 mask dictionary saved to: {mask_path}")

        # 4. Save layer-wise dynamic lambda trajectory (for analysis and visualization)
        lambda_path = Path(path) / "cma_lambda_trajectory.json"
        with open(lambda_path, "w") as f:
            json.dump(self.detailed_lambdas, f, indent=4)
        print(f"💾 Dynamic lambda trajectory saved to: {lambda_path}")

        print(f"⏱️ Model and metadata saved in: {time.time() - start_time:.2f}s")


# ==========================================
# 4. Execution Configuration
# ==========================================
if __name__ == "__main__":
    CONFIG = {
        "model": "./models/Qwen3-VL-8B-Instruct",
        "txt_data": "./data/text_only/text_256_3.jsonl",
        "vis_json": "./data/image_text/merged_vision_32_6.json",
        "vis_imgs": "./data/image_text",
        "save_to": "./qwen3-vl-cma-ITCMG-2to4-sparse",
        "stats_cache": "./cma_Log1p_multimodal_stats_T768_V192.pt",
    }
    total_start_time = time.time()

    # Initialize IT-CMG hyperparameters
    pruner = Qwen3VLCmaPruner2to4(
        CONFIG["model"],
        omega=1.0,
        tau_0=2.5,
        gamma=1.0,
    )
    pruner.load_model()

    # === Cache Check ===
    if not Path(CONFIG["stats_cache"]).exists():
        print("\n=== Stage 1: No cache found, running full multimodal calibration ===")
        pruner.run_calibration(
            CONFIG["txt_data"],
            CONFIG["vis_json"],
            CONFIG["vis_imgs"],
            num_text=768,
            num_vision=192,
        )
        pruner.save_calibration_stats(CONFIG["stats_cache"])
    else:
        print("\n=== Stage 1: Cache found, skipping forward calibration pass ===")
        pruner.load_calibration_stats(CONFIG["stats_cache"])
    # ===================

    pruner.execute_pruning_2to4()
    pruner.save(CONFIG["save_to"])

    print("\n🎉 Cross-modal IT-CMG 2:4 structured pruning completed successfully!")
    print(f"⏱️ Total script execution time: {time.time() - total_start_time:.2f}s")
