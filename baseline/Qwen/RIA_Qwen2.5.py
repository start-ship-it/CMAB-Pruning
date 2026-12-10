"""
Original RIA Weight Importance Pruning (Baseline) - Tailored for Qwen2.5-VL
Treats text and vision tokens jointly to compute global RMS activations,
without logarithmic smoothing or modality balancing factors.
Includes: end-to-end timing statistics, activation caching, FlashAttention-2, full dataset loading, and dynamic layer extraction.
"""

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from tqdm import tqdm
from transformers import AutoModelForImageTextToText, AutoProcessor


# ==========================================
# 1. Cross-Modal Calibration Dataset Builder (Supports Full Loading)
# ==========================================
class MultimodalCalibration:
    @staticmethod
    def get_text_samples(jsonl_path, num_samples=None):
        """Load mixed text-only calibration samples from a .jsonl file."""
        print(f"📚 Loading JSONL text dataset from local disk: {jsonl_path}")
        texts = []

        try:
            with open(jsonl_path, "r", encoding="utf-8") as f:
                for line in f:
                    if num_samples is not None and len(texts) >= num_samples:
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

        print(f"✅ Successfully loaded {len(texts)} text samples (full mode).")
        return texts

    @staticmethod
    def get_vision_samples(json_path, image_folder, num_samples=None):
        """Load the globally merged vision-language JSON dataset."""
        print(f"🖼️ Loading mixed vision-language instruction dataset: {json_path}")
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        samples = []
        image_root = Path(image_folder)

        for item in data:
            if num_samples is not None and len(samples) >= num_samples:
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

        print(f"✅ Successfully loaded {len(samples)} vision-language calibration samples (full mode).")
        return samples


# ==========================================
# 2. RIA Core: Global Activation Profiler
# ==========================================
class RIAProfiler:
    def __init__(self, model):
        self.model = model
        self.hooks = []
        self.act_stats = {}
        self.current_mode = None

    def _get_model_layers(self):
        """Dynamic layer extraction tailored for Qwen2.5-VL."""
        if hasattr(self.model, "model") and hasattr(self.model.model, "layers"):
            return self.model.model.layers
        elif hasattr(self.model, "model") and hasattr(self.model.model, "language_model"):
            return self.model.model.language_model.layers
        elif hasattr(self.model, "layers"):
            return self.model.layers
        else:
            raise AttributeError("Unable to locate Qwen2.5-VL Transformer layers. Please check the model architecture.")

    def register_hooks(self):
        self.remove_hooks()

        def make_hook(name):
            def hook(module, input, output):
                x = input[0].detach()
                dim = x.shape[-1]
                x_flat = x.view(-1, dim)

                # Double-precision accumulation to prevent overflow on high-resolution image tokens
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

    def get_ria_norms(self, name):
        s = self.act_stats[name]

        # Original RIA core logic: sum text and vision squared activations directly to compute unified global RMS
        total_sq = s["t_sq"] + s["v_sq"]
        total_cnt = s["t_cnt"] + s["v_cnt"]

        a_total = torch.sqrt(total_sq / total_cnt) if total_cnt > 0 else torch.zeros_like(total_sq)

        return a_total.float()


# ==========================================
# 3. Pruning Execution Engine (RIA Baseline Engine)
# ==========================================
class Qwen2_5VLRiaPruner:
    def __init__(self, model_path, sparsity=0.5):
        self.model_path = model_path
        self.sparsity = sparsity
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.processor = None
        self.profiler = None

    def load_model(self):
        print(f"📦 Loading Qwen2.5-VL from: {self.model_path}")
        self.processor = AutoProcessor.from_pretrained(self.model_path, trust_remote_code=True)
        self.model = AutoModelForImageTextToText.from_pretrained(
            self.model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
            attn_implementation="flash_attention_2",  # Enable FlashAttention-2
        ).eval()

    def run_calibration(self, txt_p, vis_j, vis_i, num=None):
        t_samples = MultimodalCalibration.get_text_samples(txt_p, num)
        v_samples = MultimodalCalibration.get_vision_samples(vis_j, vis_i, num)

        self.profiler = RIAProfiler(self.model)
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

    def save_calibration_stats(self, save_path):
        print(f"💾 Saving activation statistics to: {save_path}")
        torch.save(self.profiler.act_stats, save_path)
        print("✅ Activation statistics cache saved successfully!")

    def load_calibration_stats(self, load_path):
        print(f"🔄 Loading activation statistics cache from: {load_path}...")
        if self.profiler is None:
            self.profiler = RIAProfiler(self.model)
        self.profiler.act_stats = torch.load(load_path, map_location="cpu", weights_only=False)
        print("✅ Activation cache loaded!")

    def execute_pruning(self):
        print(f"✂️ Executing original RIA pruning (Sparsity={self.sparsity})...")
        layers = self.profiler._get_model_layers()  # Dynamic layer extraction

        for i, layer in tqdm(enumerate(layers), total=len(layers)):
            for n, m in layer.named_modules():
                if isinstance(m, nn.Linear):
                    name = f"layer_{i}_{n}"

                    # Compute original RIA activation norm
                    a_ria = self.profiler.get_ria_norms(name).to(m.weight.device)

                    # RIA importance score: |W| * A
                    s_score = torch.abs(m.weight.data) * a_ria.unsqueeze(0)

                    k = int(self.sparsity * s_score.shape[-1])
                    thresholds = torch.sort(s_score, dim=-1)[0][:, k].unsqueeze(-1)

                    mask = (s_score >= thresholds).to(m.weight.dtype)
                    m.weight.data.mul_(mask)

    def save(self, path):
        print(f"💾 Saving Baseline model to: {path}")
        self.model.save_pretrained(path, safe_serialization=True)
        self.processor.save_pretrained(path)
        with open(Path(path) / "ria_config.json", "w") as f:
            json.dump({"sparsity": self.sparsity, "method": "Original_RIA"}, f)


# ==========================================
# 4. Execution Configuration and Timing Statistics
# ==========================================
if __name__ == "__main__":
    CONFIG = {
        "model": "./models/Qwen2.5-VL-3B-Instruct",
        "txt_data": "./data/text_only/text_256_3.jsonl",
        "vis_json": "./data/image_text/merged_vision_32_6.json",
        "vis_imgs": "./data/image_text",
        "save_to": "./qwen2.5-vl-RIA-50",
        # Dedicated cache filename to avoid overwriting Wanda/CMA caches
        "stats_cache": "./ria_Qwen2.5_stats_T768_V192_3B.pt",
    }

    print("==================================================")
    print("🚀 Starting Original RIA Pruning Pipeline (Qwen2.5-VL Baseline)")
    print("==================================================")

    total_start_time = time.time()

    # 1. Initialization and model loading
    t0 = time.time()
    pruner = Qwen2_5VLRiaPruner(CONFIG["model"], sparsity=0.50)
    pruner.load_model()
    t_load = time.time() - t0
    print(f"\n⏱️ [Stage 1] Model loading time: {t_load:.2f}s\n")

    # 2. Calibration and feature extraction (with caching)
    t0 = time.time()
    if not Path(CONFIG["stats_cache"]).exists():
        print("▶️ No cache found, running full multimodal calibration...")
        pruner.run_calibration(CONFIG["txt_data"], CONFIG["vis_json"], CONFIG["vis_imgs"], num=None)
        pruner.save_calibration_stats(CONFIG["stats_cache"])
    else:
        print("▶️ Cache found, skipping forward calibration pass...")
        pruner.load_calibration_stats(CONFIG["stats_cache"])
    t_calib = time.time() - t0
    print(f"\n⏱️ [Stage 2] Calibration inference and feature extraction time: {t_calib:.2f}s\n")

    # 3. Execute core pruning logic
    t0 = time.time()
    pruner.execute_pruning()
    t_prune = time.time() - t0
    print(f"\n⏱️ [Stage 3] Core RIA pruning execution time: {t_prune:.2f}s\n")

    # 4. Save pruned model
    t0 = time.time()
    pruner.save(CONFIG["save_to"])
    t_save = time.time() - t0
    print(f"\n⏱️ [Stage 4] Model and configuration saving time: {t_save:.2f}s\n")

    # 5. Summary
    total_time = time.time() - total_start_time
    print("==================================================")
    print("🎉 Qwen2.5-VL RIA Baseline pipeline completed!")
    print("📊 Timing Summary:")
    print(f"   - Model loading: {t_load:.2f}s")
    print(f"   - Data & calibration (with caching): {t_calib:.2f}s")
    print(f"   - Core pruning: {t_prune:.2f}s")
    print(f"   - Model saving: {t_save:.2f}s")
    print(f"   👉 Total elapsed time: {total_time:.2f}s ({total_time / 60:.2f} min)")
    print("==================================================")
