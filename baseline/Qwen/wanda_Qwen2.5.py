"""
Standard Wanda Pruning (Multimodal Activation-Aware + Fast Caching) - Tailored for 3B/2B Architectures
Features:
1. Supports the nested self.model.model.language_model.layers hierarchy used by 3B/2B models.
2. Multi-path dynamic layer probing to prevent silent no-op pruning (0% sparsity) caused by path mismatches.
3. Uses explicit in-place copy_ overwrite to ensure compatibility with device_map weight views.
"""

import gc
import json
import time
from pathlib import Path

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
        print(f"📚 Loading JSONL text dataset from local disk: {jsonl_path}")
        texts = []
        try:
            with open(jsonl_path, "r", encoding="utf-8") as f:
                for line in f:
                    if num_samples is not None and len(texts) >= num_samples:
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
        return texts

    @staticmethod
    def get_vision_samples(json_path, image_folder, num_samples=None):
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
        return samples


# ==========================================
# 2. Dedicated Wanda Pruning Execution Engine
# ==========================================
class QwenVLWandaPruner:
    def __init__(self, model_path):
        self.model_path = model_path
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.processor = None
        self.hooks = []
        self.scaler_row = {}

    def load_model(self):
        print(f"📦 Loading model from: {self.model_path}")
        start_time = time.time()
        self.processor = AutoProcessor.from_pretrained(self.model_path, trust_remote_code=True)
        self.model = AutoModelForImageTextToText.from_pretrained(
            self.model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            attn_implementation="flash_attention_2",
            trust_remote_code=True,
        ).eval()
        print(f"⏱️ Model loaded! Elapsed time: {time.time() - start_time:.2f}s")

    def _get_model_layers(self):
        """Multi-path dynamic probing prioritizing 3B/2B nested architectures."""
        possible_paths = [
            # Highest priority: nested architecture used by 3B/2B models
            lambda m: m.model.language_model.layers,
            lambda m: m.model.model.language_model.layers,
            # Standard paths used by 7B/8B models
            lambda m: m.language_model.layers,
            lambda m: m.model.layers,
            lambda m: m.language_model.model.layers,
        ]

        for path_func in possible_paths:
            try:
                layers = path_func(self.model)
                if isinstance(layers, nn.ModuleList) and len(layers) > 0:
                    print(f"🎯 Located Transformer layers! Total layers: {len(layers)}.")
                    return layers
            except Exception:
                continue

        raise AttributeError("❌ Critical Error: Multi-path probing failed to locate Transformer layers!")

    def register_hooks(self):
        self.remove_hooks()

        def make_hook(name):
            def hook(module, input, output):
                x = input[0].detach()
                if len(x.shape) == 3:
                    x = x.reshape(-1, x.shape[-1])
                x = x.to(torch.float32)
                sq_sum = torch.sum(x.pow(2), dim=0).cpu().double()
                if name not in self.scaler_row:
                    self.scaler_row[name] = torch.zeros_like(sq_sum)
                self.scaler_row[name] += sq_sum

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

    def run_calibration(self, txt_p, vis_json, vis_imgs, num=None):
        print("▶️ Starting multimodal forward calibration (collecting activations)...")
        start_time = time.time()
        self.register_hooks()

        t_samples = MultimodalCalibration.get_text_samples(txt_p, num)
        for text in tqdm(t_samples, desc="Wanda Calibration (Text)"):
            messages = [{"role": "user", "content": text}]
            text_prompt = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = self.processor(text=[text_prompt], return_tensors="pt").to(self.device)
            with torch.no_grad():
                self.model(**inputs)

        from qwen_vl_utils import process_vision_info

        v_samples = MultimodalCalibration.get_vision_samples(vis_json, vis_imgs, num)
        for s in tqdm(v_samples, desc="Wanda Calibration (Vision)"):
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": s["image"]},
                        {"type": "text", "text": s["text"]},
                    ],
                }
            ]
            text_prompt = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            image_inputs, video_inputs = process_vision_info(messages)

            inputs = self.processor(
                text=[text_prompt],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            ).to(self.device)
            with torch.no_grad():
                self.model(**inputs)
            del inputs
            gc.collect()
            torch.cuda.empty_cache()

        self.remove_hooks()
        print(f"⏱️ Forward calibration completed in: {time.time() - start_time:.2f}s")

    def save_calibration_stats(self, save_path):
        torch.save(self.scaler_row, save_path)

    def load_calibration_stats(self, load_path):
        self.scaler_row = torch.load(load_path, map_location="cpu", weights_only=False)

    def execute_pruning(self, sparsity):
        print(
            f"\n✂️ Executing unified Wanda pruning from activation cache | Target sparsity: {sparsity:.2%}"
        )
        t_start = time.time()

        layers = self._get_model_layers()
        pruned_layer_count = 0

        for i, layer in tqdm(enumerate(layers), total=len(layers), desc="Masking Weights"):
            pruned_in_this_layer = False
            for n, m in layer.named_modules():
                if isinstance(m, nn.Linear):
                    name = f"layer_{i}_{n}"

                    if name not in self.scaler_row:
                        continue

                    w_norm = torch.sqrt(self.scaler_row[name]).to(m.weight.device).float()
                    wanda_score = torch.abs(m.weight.data) * w_norm.unsqueeze(0)

                    k = int(sparsity * wanda_score.shape[-1])
                    if k > 0:
                        thresholds = torch.sort(wanda_score, dim=-1)[0][:, k].unsqueeze(-1)
                        mask = (wanda_score >= thresholds).to(m.weight.dtype)

                        # Force in-place copy_ overwrite into underlying weight storage
                        with torch.no_grad():
                            m.weight.copy_(m.weight * mask)

                        pruned_in_this_layer = True

            if pruned_in_this_layer:
                pruned_layer_count += 1

        if pruned_layer_count == 0:
            print("❌ Warning: No layers were pruned! Please check activation cache key alignment.")
        else:
            print(
                f"✅ Pruning completed! Successfully processed {pruned_layer_count} / {len(layers)} layers."
            )

        print(f"⏱️ Mask computation and weight truncation time: {time.time() - t_start:.2f}s")

    def save(self, path, sparsity):
        print(f"💾 Saving pruned model to: {path}")
        self.model.save_pretrained(path, safe_serialization=True)
        self.processor.save_pretrained(path)
        with open(Path(path) / "wanda_config.json", "w") as f:
            json.dump({"sparsity": sparsity, "method": "multimodal_wanda"}, f)


# ==========================================
# 3. Execution Configuration and Batch Export
# ==========================================
if __name__ == "__main__":
    CONFIG = {
        "model": "./models/Qwen2.5-VL-3B-Instruct",
        "txt_data": "./data/text_only/text_256_3.jsonl",
        "vis_json": "./data/image_text/merged_vision_32_6.json",
        "vis_imgs": "./data/image_text",
        # Dedicated cache filename for the 3B model
        "stats_cache": "./wanda_Text-Visual_Qwen2.5_stats_T768_V192_3B.pt",
        "sparsities_to_test": [0.50],
    }

    total_start_time = time.time()

    pruner = QwenVLWandaPruner(CONFIG["model"])

    if not Path(CONFIG["stats_cache"]).exists():
        print("\n=== Stage 1: No cache found, running full multimodal calibration ===")
        pruner.load_model()
        pruner.run_calibration(CONFIG["txt_data"], CONFIG["vis_json"], CONFIG["vis_imgs"], num=None)
        pruner.save_calibration_stats(CONFIG["stats_cache"])
    else:
        print("\n=== Stage 1: Cache found, skipping forward calibration pass ===")

    for sp in CONFIG["sparsities_to_test"]:
        print("\n" + "=" * 50)
        print(f"🚀 Task started: Generating pruned model with Sparsity = {sp}")
        print("=" * 50)

        if pruner.model is None:
            pruner.load_model()

        pruner.load_calibration_stats(CONFIG["stats_cache"])
        pruner.execute_pruning(sparsity=sp)

        # Save pruned 3B model
        save_dir = f"./qwen2.5-vl-3b-wanda-{int(sp * 100)}"
        pruner.save(save_dir, sparsity=sp)

        if len(CONFIG["sparsities_to_test"]) > 1:
            pruner.model = None
            gc.collect()
            torch.cuda.empty_cache()

    print("\n🎉 All tasks completed!")
