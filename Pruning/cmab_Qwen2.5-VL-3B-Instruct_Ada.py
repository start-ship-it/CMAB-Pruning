"""
Cross-Modal Activation Weight Importance Pruning for Qwen2.5-VL
Logarithmic smoothing normalization (Log1p) with configurable balancing factor.
Includes: execution timing statistics, activation caching, and balanced JSONL/JSON data loading.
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

    def _get_model_layers(self):
        """Retrieve Qwen2.5-VL Transformer layers across different transformers versions."""
        if hasattr(self.model, "model") and hasattr(self.model.model, "layers"):
            return self.model.model.layers  # Standard Qwen2-VL / Qwen2.5-VL path
        elif hasattr(self.model, "model") and hasattr(self.model.model, "language_model"):
            return self.model.model.language_model.layers  # Alternative language_model path
        else:
            raise AttributeError(
                "Unable to locate Qwen2.5-VL language model layers. Please check the model architecture."
            )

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

        layers = self._get_model_layers()
        for i, layer in enumerate(layers):
            for n, m in layer.named_modules():
                if isinstance(m, nn.Linear):
                    full_name = f"layer_{i}_{n}"
                    self.hooks.append(m.register_forward_hook(make_hook(full_name)))

    def remove_hooks(self):
        for h in self.hooks:
            h.remove()
        self.hooks = []

    def get_cma_norms(self, name, lambda_factor=0.5):
        s = self.act_stats[name]

        # 1. Compute raw RMS activation magnitudes
        a_t = torch.sqrt(s["t_sq"] / s["t_cnt"]) if s["t_cnt"] > 0 else torch.zeros_like(s["t_sq"])
        a_v = torch.sqrt(s["v_sq"] / s["v_cnt"]) if s["v_cnt"] > 0 else torch.zeros_like(s["v_sq"])

        a_t = a_t.float()
        a_v = a_v.float()
        eps = 1e-8

        # 2. Core numerical suppression: logarithmic smoothing (Log1p)
        log_t = torch.log1p(a_t)
        log_v = torch.log1p(a_v)

        # 3. Max-value normalization in the smoothed logarithmic space
        norm_t = log_t / (torch.max(log_t) + eps)
        norm_v = log_v / (torch.max(log_v) + eps)

        # 4. Cross-modal balanced fusion
        act_total = norm_t + lambda_factor * norm_v

        return act_total


# ==========================================
# 3. Pruning Execution Engine (CMA Pruning Engine)
# ==========================================
class Qwen25VLCmaPruner:
    def __init__(self, model_path, sparsity=0.5, lambda_f=1.0):
        self.model_path = model_path
        self.sparsity = sparsity
        self.lambda_f = lambda_f
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.processor = None
        self.profiler = None

    def load_model(self):
        print(f"📦 Loading Qwen2.5-VL from: {self.model_path}")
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
        print(f"✂️ Executing CMA-Pruning (Sparsity={self.sparsity}, Lambda={self.lambda_f})...")
        start_time = time.time()

        layers = self.profiler._get_model_layers()
        for i, layer in tqdm(enumerate(layers), total=len(layers)):
            for n, m in layer.named_modules():
                if isinstance(m, nn.Linear):
                    name = f"layer_{i}_{n}"
                    a_cma = self.profiler.get_cma_norms(name, self.lambda_f).to(m.weight.device)

                    s_score = torch.abs(m.weight.data) * a_cma.unsqueeze(0)

                    k = int(self.sparsity * s_score.shape[-1])
                    thresholds = torch.sort(s_score, dim=-1)[0][:, k].unsqueeze(-1)

                    mask = (s_score >= thresholds).to(m.weight.dtype)
                    m.weight.data.mul_(mask)

        print(
            f"⏱️ Pruning mask computation and weight truncation completed in: {time.time() - start_time:.2f}s"
        )

    def save(self, path):
        print(f"💾 Saving pruned model to: {path}")
        start_time = time.time()

        self.model.save_pretrained(path, safe_serialization=True)
        self.processor.save_pretrained(path)
        with open(Path(path) / "cma_config.json", "w") as f:
            json.dump({"sparsity": self.sparsity, "lambda": self.lambda_f}, f)

        print(f"⏱️ Model saved in: {time.time() - start_time:.2f}s")


# ==========================================
# 4. Execution Configuration
# ==========================================
if __name__ == "__main__":
    CONFIG = {
        # Path to the local or Hugging Face Qwen2.5-VL-Instruct checkpoint
        "model": "./models/Qwen2.5-VL-3B-Instruct",
        "txt_data": "./data/text_only/text_256_3.jsonl",
        "vis_json": "./data/image_text/merged_vision_32_6.json",
        "vis_imgs": "./data/image_text",
        # Output directory for the pruned Qwen2.5-VL model
        "save_to": "./qwen2.5-vl-cma-Log-50",
        # Cache file path for precomputed activation statistics
        "stats_cache": "./cma_Log1p_Qwen2.5_stats_T768_V192_3B.pt",
    }

    total_start_time = time.time()

    # Instantiate Pruner (50% sparsity, lambda=0.5)
    pruner = Qwen25VLCmaPruner(CONFIG["model"], sparsity=0.50, lambda_f=0.5)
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

    print("\n🎉 Qwen2.5-VL cross-modal Log1p pruning completed successfully!")
    print(f"⏱️ Total script execution time: {time.time() - total_start_time:.2f}s")
