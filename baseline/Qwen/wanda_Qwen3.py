"""
Standard Wanda Pruning (Multimodal Activation-Aware + Fast Caching)
Purpose: Baseline comparison experiment for CMA-Pruning.
Features:
1. Uses mixed text-image calibration to reflect standard Wanda's degradation caused by cross-modal magnitude imbalance.
2. Decouples activation profiling from mask generation: runs forward calibration once and caches statistics, enabling rapid pruning across different sparsity levels.
3. Supports full dataset loading mode.
"""

import gc
import json
import time  # Used for execution timing statistics
from pathlib import Path

import datasets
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
        """Load mixed text-only calibration samples from a .jsonl file (loads all if num_samples is None)."""
        print(f"📚 Loading JSONL text dataset from local disk: {jsonl_path}")
        texts = []

        try:
            with open(jsonl_path, "r", encoding="utf-8") as f:
                for line in f:
                    # Enforce sample limit if specified; otherwise read the entire file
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
        """Load the globally merged vision-language JSON dataset (loads all if num_samples is None)."""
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
# 2. Wanda Core: Joint Text/Vision Activation Profiler
# ==========================================
class WandaProfiler:
    def __init__(self, model):
        self.model = model
        self.hooks = []
        self.act_stats = {}

    def register_hooks(self):
        self.remove_hooks()

        def make_hook(name):
            def hook(module, input, output):
                # x shape: [batch, seq_len, dim]
                x = input[0].detach()
                dim = x.shape[-1]
                x_flat = x.view(-1, dim)

                # Wanda characteristic: accumulate squared activations directly without distinguishing modalities
                sq_sum = torch.sum(x_flat.pow(2), dim=0).cpu().double()

                if name not in self.act_stats:
                    self.act_stats[name] = torch.zeros(dim, dtype=torch.float64)

                self.act_stats[name] += sq_sum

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

    def get_wanda_norms(self, name):
        # Original Wanda: A = ||X||_2 = sqrt(sum(X^2))
        return torch.sqrt(self.act_stats[name]).float()


# ==========================================
# 3. Pruning Execution Engine (Wanda Pruning Engine)
# ==========================================
class Qwen3VLWandaPruner:
    def __init__(self, model_path):
        self.model_path = model_path
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.processor = None
        self.profiler = None

    def load_model(self):
        """Load the original dense model."""
        if self.model is not None:
            del self.model
            gc.collect()
            torch.cuda.empty_cache()

        print(f"📦 Loading Qwen3-VL (Original) from: {self.model_path}")
        start_time = time.time()

        self.processor = AutoProcessor.from_pretrained(self.model_path, trust_remote_code=True)
        self.model = AutoModelForImageTextToText.from_pretrained(
            self.model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
            attn_implementation="flash_attention_2",
        ).eval()

        print(f"⏱️ Model loaded! Elapsed time: {time.time() - start_time:.2f}s")

    def run_calibration(self, txt_p, vis_json, vis_imgs, num=None):
        """Run forward pass across calibration samples to collect activation statistics."""
        print("▶️ Starting multimodal forward calibration (collecting activations)...")
        start_time = time.time()

        t_samples = MultimodalCalibration.get_text_samples(txt_p, num)
        v_samples = MultimodalCalibration.get_vision_samples(vis_json, vis_imgs, num)

        self.profiler = WandaProfiler(self.model)
        self.profiler.register_hooks()

        # --- Text calibration ---
        for text in tqdm(t_samples, desc="Wanda Calibration (Text)"):
            msg = [{"role": "user", "content": text}]
            p = self.processor.apply_chat_template(
                msg, tokenize=False, add_generation_prompt=True
            )
            inputs = self.processor(text=[p], return_tensors="pt", padding=True).to(self.device)
            with torch.no_grad():
                self.model(**inputs)

        # --- Vision calibration ---
        for s in tqdm(v_samples, desc="Wanda Calibration (Vision)"):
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
            # Release VRAM cache aligned with CMA to prevent OOM
            del inputs
            torch.cuda.empty_cache()

        self.profiler.remove_hooks()
        print(f"⏱️ Forward calibration completed in: {time.time() - start_time:.2f}s")

    def save_calibration_stats(self, save_path):
        """Save activation statistics to local disk."""
        print(f"💾 Saving activation statistics to: {save_path}")
        start_time = time.time()

        stats_to_save = {k: v.cpu().float() for k, v in self.profiler.act_stats.items()}
        torch.save(stats_to_save, save_path)

        print(f"✅ Activation statistics cache saved! Elapsed time: {time.time() - start_time:.2f}s")

    def load_calibration_stats(self, load_path):
        """Load cached activation statistics from local disk."""
        print(f"🔄 Loading activation statistics cache from: {load_path}...")
        start_time = time.time()

        if self.profiler is None:
            self.profiler = WandaProfiler(self.model)
        loaded_stats = torch.load(load_path, map_location="cpu", weights_only=True)
        self.profiler.act_stats = {k: v.double() for k, v in loaded_stats.items()}

        print(f"✅ Activation cache loaded! Elapsed time: {time.time() - start_time:.2f}s")

    def execute_pruning(self, sparsity):
        """Perform rapid pruning using cached activation statistics."""
        print(f"✂️ Executing standard Wanda pruning (Sparsity={sparsity})...")
        start_time = time.time()

        for i, layer in tqdm(
            enumerate(self.model.model.language_model.layers),
            total=len(self.model.model.language_model.layers),
        ):
            for n, m in layer.named_modules():
                if isinstance(m, nn.Linear):
                    name = f"layer_{i}_{n}"
                    a_wanda = self.profiler.get_wanda_norms(name).to(m.weight.device)

                    # S = |W| * ||X||_2
                    s_score = torch.abs(m.weight.data) * a_wanda.unsqueeze(0)

                    # Determine thresholds and generate binary mask
                    k = int(sparsity * s_score.shape[-1])
                    thresholds = torch.sort(s_score, dim=-1)[0][:, k].unsqueeze(-1)

                    mask = (s_score >= thresholds).to(m.weight.dtype)
                    m.weight.data.mul_(mask)  # Modify weights in-place

        print(
            f"⏱️ Pruning mask computation and weight truncation time: {time.time() - start_time:.2f}s"
        )

    def save(self, path, sparsity):
        print(f"💾 Saving pruned model to: {path}")
        start_time = time.time()

        self.model.save_pretrained(path, safe_serialization=True)
        self.processor.save_pretrained(path)
        with open(Path(path) / "wanda_config.json", "w") as f:
            json.dump({"sparsity": sparsity, "method": "multimodal_wanda"}, f)

        print(f"⏱️ Model saved in: {time.time() - start_time:.2f}s")


# ==========================================
# 4. Automated Batch Pruning Pipeline (Main Block)
# ==========================================
if __name__ == "__main__":
    CONFIG = {
        "model": "./models/Qwen3-VL-8B-Instruct",
        "txt_data": "./data/text_only/text_256_3.jsonl",
        "vis_json": "./data/image_text/merged_vision_32_6.json",
        "vis_imgs": "./data/image_text",
        "stats_cache": "./wanda_Text-Visual_multimodal_stats_T768_V192.pt",
        "sparsities_to_test": [0.65],  # List of target sparsities to generate
    }

    total_start_time = time.time()

    pruner = Qwen3VLWandaPruner(CONFIG["model"])

    # Step 1: Check for existing activation cache
    if not Path(CONFIG["stats_cache"]).exists():
        print("\n=== Stage 1: No cache found, running full multimodal calibration ===")
        pruner.load_model()
        pruner.run_calibration(
            CONFIG["txt_data"],
            CONFIG["vis_json"],
            CONFIG["vis_imgs"],
            num=None,  # Pass None to load full calibration datasets
        )
        pruner.save_calibration_stats(CONFIG["stats_cache"])
    else:
        print("\n=== Stage 1: Cache found, skipping forward calibration pass ===")

    # Step 2: Rapidly generate pruned models for multiple target sparsities using cached stats
    print("\n=== Stage 2: Batch-generating pruned models for target sparsities ===")
    for sp in CONFIG["sparsities_to_test"]:
        print("\n" + "=" * 50)
        print(f"🚀 Task started: Generating pruned model with Sparsity = {sp}")
        print("=" * 50)

        # Reload original dense model before each pruning run to avoid compounding sparsity
        pruner.load_model()
        pruner.load_calibration_stats(CONFIG["stats_cache"])

        # Execute fast pruning
        pruner.execute_pruning(sparsity=sp)

        # Save pruned model
        save_dir = f"./qwen3-vl-wanda-multimodal-{int(sp * 100)}"
        pruner.save(save_dir, sparsity=sp)

    print("\n🎉 All tasks completed! Baseline models generated from full calibration set.")
    print(f"⏱️ Total script execution time: {time.time() - total_start_time:.2f}s")
