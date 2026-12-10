"""
Cross-Modal Activation Weight Importance Pruning (CMAB / CMA-Log1p)
Logarithmic smoothing normalization (Log1p) upgraded with an information-theoretic
dynamic adaptive balancing gating mechanism (IT-CMG).
Includes: execution timing statistics, activation caching, balanced JSONL/JSON data loading,
layer-wise dynamic balancing routing, and final numerical persistence.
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
# 1. Cross-Modal Calibration Dataset Builder (Tailored for JSONL and Merged JSON)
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
                        # Intelligently extract text content across different dataset schemas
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
                            content = str(data)  # Fallback representation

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
# 2. CMA Core: Activation Profiler
# ==========================================
class CMAProfiler:
    def __init__(self, model):
        self.model = model
        self.hooks = []
        self.act_stats = {}
        self.current_mode = None  # 'txt' or 'vis'

    def register_hooks(self):
        self.remove_hooks()

        def make_hook(name):
            def hook(module, input, output):
                # x shape: [batch, seq_len, dim]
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

        for i, layer in enumerate(self.model.model.language_model.layers):
            for n, m in layer.named_modules():
                if isinstance(m, nn.Linear):
                    full_name = f"layer_{i}_{n}"
                    self.hooks.append(m.register_forward_hook(make_hook(full_name)))

    def remove_hooks(self):
        for h in self.hooks:
            h.remove()
        self.hooks = []

    def get_cma_norms(self, name, sparsity, omega=1.0, tau_0=1.0, gamma=1):
        """Information-Theoretic Cross-Modal Gating (IT-CMG) dynamic adaptive mechanism."""
        s = self.act_stats[name]
        eps = 1e-8

        # 1. Compute raw RMS activation magnitudes
        a_t = torch.sqrt(s["t_sq"] / s["t_cnt"]) if s["t_cnt"] > 0 else torch.zeros_like(s["t_sq"])
        a_v = torch.sqrt(s["v_sq"] / s["v_cnt"]) if s["v_cnt"] > 0 else torch.zeros_like(s["v_sq"])

        a_t = a_t.float()
        a_v = a_v.float()

        # 2. Core numerical suppression: logarithmic smoothing (Log1p)
        log_t = torch.log1p(a_t)
        log_v = torch.log1p(a_v)

        # 3. Heterogeneous modality scale alignment
        norm_t = log_t / (torch.max(log_t) + eps)
        norm_v = log_v / (torch.max(log_v) + eps)

        # 4. Compute adaptive balancing factor
        p_t = norm_t / (torch.sum(norm_t) + eps)
        p_v = norm_v / (torch.sum(norm_v) + eps)

        # 4.2 Relative modal energy term E_l
        energy_t = torch.sum(norm_t.pow(2))
        energy_v = torch.sum(norm_v.pow(2))
        E_l = torch.log((energy_v + eps) / (energy_t + eps))

        # 4.3 Information contrast delta_sigma_l
        var_t = torch.var(norm_t)
        var_v = torch.var(norm_v)
        delta_sigma_l = (var_v - var_t) / (var_v + var_t + eps)

        # 4.4 Jensen-Shannon divergence (JS Divergence)
        M = 0.5 * (p_v + p_t)
        kl_v = torch.sum(p_v * torch.log((p_v + eps) / (M + eps)))
        kl_t = torch.sum(p_t * torch.log((p_t + eps) / (M + eps)))
        js_div = 0.5 * kl_v + 0.5 * kl_t

        # 4.5 Routing logit state value G_l
        G_l = E_l + omega * delta_sigma_l * js_div

        # 4.6 Temperature modulation valve
        tau = tau_0 * ((1.0 - sparsity) ** gamma)
        tau = max(tau, 1e-4)

        # 4.7 Compute adaptive balancing factor lambda_l
        lambda_l = 1.0 / (1.0 + torch.exp(-G_l / tau))

        # 5. Cross-modal adaptive fusion (convex combination)
        act_total = lambda_l * norm_v + (1.0 - lambda_l) * norm_t

        return act_total, lambda_l.item()


# ==========================================
# 3. Pruning Execution Engine (CMA Pruning Engine)
# ==========================================
class Qwen3VLCmaPruner:
    def __init__(self, model_path, sparsity=0.5, omega=1.0, tau_0=1.0, gamma=1):
        self.model_path = model_path
        self.sparsity = sparsity
        self.omega = omega
        self.tau_0 = tau_0
        self.gamma = gamma

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.processor = None
        self.profiler = None

        # Container for persisting layer-wise and module-wise routing statistics
        self.detailed_lambdas = {}
        self.layer_lambdas_avg = []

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

    def execute_pruning(self):
        print(
            f"✂️ Executing IT-CMG cross-modal dynamic adaptive pruning (Sparsity={self.sparsity})..."
        )
        start_time = time.time()

        self.detailed_lambdas = {}
        self.layer_lambdas_avg = []

        # Fine-grained module statistics
        attn_lambdas = []
        mlp_lambdas = []

        for i, layer in tqdm(
            enumerate(self.model.model.language_model.layers),
            total=len(self.model.model.language_model.layers),
        ):
            layer_lambdas = []
            for n, m in layer.named_modules():
                if isinstance(m, nn.Linear):
                    name = f"layer_{i}_{n}"

                    a_cma, dyn_lambda = self.profiler.get_cma_norms(
                        name=name,
                        sparsity=self.sparsity,
                        omega=self.omega,
                        tau_0=self.tau_0,
                        gamma=self.gamma,
                    )
                    a_cma = a_cma.to(m.weight.device)

                    # Record fine-grained lambda value for each Linear layer
                    self.detailed_lambdas[name] = float(dyn_lambda)
                    layer_lambdas.append(dyn_lambda)

                    # Partition into Attention and MLP modules for tracking
                    if any(x in n for x in ["q_proj", "k_proj", "v_proj", "o_proj"]):
                        attn_lambdas.append(dyn_lambda)
                    elif any(x in n for x in ["gate_proj", "up_proj", "down_proj"]):
                        mlp_lambdas.append(dyn_lambda)

                    s_score = torch.abs(m.weight.data) * a_cma.unsqueeze(0)
                    k = int(self.sparsity * s_score.shape[-1])
                    thresholds = torch.sort(s_score, dim=-1)[0][:, k].unsqueeze(-1)

                    mask = (s_score >= thresholds).to(m.weight.dtype)
                    m.weight.data.mul_(mask)

            self.layer_lambdas_avg.append(float(np.mean(layer_lambdas)))

        print(
            f"⏱️ Pruning mask computation and weight truncation completed in: {time.time() - start_time:.2f}s"
        )

        # Print comprehensive summary report of dynamic routing statistics
        print("\n📊 ==================== IT-CMG Dynamic Routing Summary Report ====================")
        print(
            f"📈 Global Mean Visual Tendency (Global Mean Lambda): {np.mean(self.layer_lambdas_avg):.4f}"
        )
        print(f"🧩 Attention Modules Mean Lambda (Attn Blocks): {np.mean(attn_lambdas):.4f}")
        print(f"🧬 MLP Modules Mean Lambda (MLP Blocks): {np.mean(mlp_lambdas):.4f}")
        print("-" * 80)
        print("Layer-wise Depth Analysis:")
        mid_idx = len(self.layer_lambdas_avg) // 2
        print(
            f"  - Shallow Layers (Layers 0-{mid_idx - 1}) Mean Lambda: {np.mean(self.layer_lambdas_avg[:mid_idx]):.4f} (stronger visual feature preservation)"
        )
        print(
            f"  - Deep Layers (Layers {mid_idx}-{len(self.layer_lambdas_avg) - 1}) Mean Lambda: {np.mean(self.layer_lambdas_avg[mid_idx:]):.4f} (stronger textual reasoning preservation)"
        )
        print("==================================================================================\n")

    def save(self, path):
        print(f"💾 Saving pruned model to: {path}")
        start_time = time.time()

        save_dir = Path(path)
        save_dir.mkdir(parents=True, exist_ok=True)

        self.model.save_pretrained(path, safe_serialization=True)
        self.processor.save_pretrained(path)

        # 1. Save core pruning configuration and summary statistics
        with open(save_dir / "cma_config.json", "w") as f:
            json.dump(
                {
                    "sparsity": self.sparsity,
                    "gating_mode": "Information-Theoretic Adaptive",
                    "omega": self.omega,
                    "tau_0": self.tau_0,
                    "gamma": self.gamma,
                    "summary_stats": {
                        "global_mean_lambda": float(np.mean(self.layer_lambdas_avg)),
                        "first_half_mean_lambda": float(
                            np.mean(self.layer_lambdas_avg[: len(self.layer_lambdas_avg) // 2])
                        ),
                        "second_half_mean_lambda": float(
                            np.mean(self.layer_lambdas_avg[len(self.layer_lambdas_avg) // 2 :])
                        ),
                    },
                },
                f,
                indent=4,
            )

        # 2. Automatically export routing trajectory data (for analysis and visualization)
        with open(save_dir / "cma_lambda_trajectory.json", "w") as f:
            json.dump(
                {
                    "layer_wise_averages": self.layer_lambdas_avg,
                    "detailed_linear_lambdas": self.detailed_lambdas,
                },
                f,
                indent=4,
            )

        print(
            f"⏱️ Model and balancing factor statistics saved in: {time.time() - start_time:.2f}s"
        )


# ==========================================
# 4. Execution Configuration
# ==========================================
if __name__ == "__main__":
    CONFIG = {
        "model": "./models/Qwen3-VL-8B-Instruct",
        "txt_data": "./data/text_only/text_256_3.jsonl",
        "vis_json": "./data/image_text/merged_vision_32_6.json",
        "vis_imgs": "./data/image_text",
        "save_to": "./qwen3-vl-cma-Log-50",
        "stats_cache": "./cma_Log1p_multimodal_stats_T768_V192.pt",
    }

    total_start_time = time.time()

    pruner = Qwen3VLCmaPruner(
        CONFIG["model"],
        sparsity=0.50,
        omega=1.0,
        tau_0=1.0,
        gamma=1,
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

    pruner.execute_pruning()
    pruner.save(CONFIG["save_to"])

    print("\n🎉 Cross-modal adaptive Log1p dynamic routing pruning completed successfully!")
    print(f"⏱️ Total script execution time: {time.time() - total_start_time:.2f}s")
