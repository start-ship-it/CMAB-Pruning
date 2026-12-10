"""
Magnitude Pruning Baseline - Tailored for LLaVA-v1.6-Mistral-7B-HF
Features:
1. Full Dataset Loading: supports loading complete text and vision-language calibration datasets.
2. Preserves the full CMAProfiler pipeline to ensure an identical experimental setup.
3. Discards activation norms during pruning and scores weights purely by magnitude: s_score = torch.abs(m.weight.data).
4. Automatically injects a Mistral-specific Chat Template upon export for seamless lmms-eval integration.
5. Uses explicit in-place copy_ and direct layer routing to prevent silent no-op pruning (0% sparsity) under device_map.
"""

import gc
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from tqdm import tqdm
from transformers import AutoProcessor, LlavaNextForConditionalGeneration  # Use LlavaNext for LLaVA-v1.6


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
        print(f"🖼️ Loading JSON vision dataset from local disk: {json_path}")
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        samples = []
        image_root = Path(image_folder)
        for item in data:
            if num_samples is not None and len(samples) >= num_samples:
                break

            img_path = image_root / item.get("image", "")
            if not img_path.exists():
                continue

            prompt = "Describe this image in detail."
            if "conversations" in item:
                for conv in item["conversations"]:
                    if conv.get("from") == "human":
                        prompt = conv.get("value", "").replace("<image>", "").strip()
                        break
            try:
                img = Image.open(img_path).convert("RGB")
                samples.append({"image": img, "text": prompt})
            except Exception:
                continue
        return samples


# ==========================================
# 2. CMA Core: Activation Profiler (For Pipeline Alignment)
# ==========================================
class CMAProfiler:
    def __init__(self, model):
        self.model = model
        self.hooks = []
        self.text_sq = {}
        self.vision_sq = {}
        self.current_mode = None

    def _get_model_layers(self):
        """Explicitly retrieve LLaVA-NeXT layers without hasattr() to avoid silent skips."""
        try:
            return self.model.language_model.model.layers
        except AttributeError:
            raise AttributeError("❌ Critical Error: Unable to locate LLaVA-NeXT Transformer layers.")

    def register_hooks(self):
        self.remove_hooks()

        def make_hook(name):
            def hook(module, input, output):
                x = input[0].detach()
                if len(x.shape) == 3:
                    x = x.reshape(-1, x.shape[-1])
                x = x.to(torch.float32)

                sq_sum = torch.sum(x.pow(2), dim=0).cpu().double()
                count = x.shape[0]

                if self.current_mode == "txt":
                    if name not in self.text_sq:
                        self.text_sq[name] = {"sq": torch.zeros_like(sq_sum), "cnt": 0}
                    self.text_sq[name]["sq"] += sq_sum
                    self.text_sq[name]["cnt"] += count
                elif self.current_mode == "vis":
                    if name not in self.vision_sq:
                        self.vision_sq[name] = {"sq": torch.zeros_like(sq_sum), "cnt": 0}
                    self.vision_sq[name]["sq"] += sq_sum
                    self.vision_sq[name]["cnt"] += count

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


# ==========================================
# 3. Magnitude Pruning Execution Engine (Baseline)
# ==========================================
class LlavaNextMagnitudePruner:
    def __init__(self, model_path, sparsity=0.5, lambda_f=0.5):
        self.model_path = model_path
        self.sparsity = sparsity
        self.lambda_f = lambda_f
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.processor = None
        self.profiler = None

    def load_model(self):
        print(f"📦 Loading LLaVA-v1.6-Mistral-7B from: {self.model_path}")
        self.processor = AutoProcessor.from_pretrained(self.model_path)
        self.model = LlavaNextForConditionalGeneration.from_pretrained(
            self.model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            attn_implementation="flash_attention_2",
            low_cpu_mem_usage=True,
        ).eval()

    def run_calibration(self, txt_p, vis_j, vis_i, num=None):
        """Run the exact same forward pass pipeline as CMA for fair alignment."""
        t_samples = MultimodalCalibration.get_text_samples(txt_p, num)
        v_samples = MultimodalCalibration.get_vision_samples(vis_j, vis_i, num)

        self.profiler = CMAProfiler(self.model)
        self.profiler.register_hooks()

        # Text mode (adapted to Mistral [INST] prompt template)
        self.profiler.current_mode = "txt"
        for text in tqdm(t_samples, desc="Processing Text"):
            prompt = f"[INST] USER: {text}\nASSISTANT: [/INST]"
            inputs = self.processor(text=prompt, return_tensors="pt").to(self.device)
            with torch.no_grad():
                self.model(**inputs)

        # Vision mode (adapted to Mistral multimodal [INST] prompt template)
        self.profiler.current_mode = "vis"
        for s in tqdm(v_samples, desc="Processing Vision"):
            prompt = f"[INST] USER: <image>\n{s['text']}\nASSISTANT: [/INST]"
            inputs = self.processor(text=prompt, images=s["image"], return_tensors="pt").to(
                self.device
            )
            with torch.no_grad():
                self.model(**inputs)
            del inputs
            gc.collect()
            torch.cuda.empty_cache()

        self.profiler.remove_hooks()

    def execute_pruning(self):
        print(f"\n✂️ Executing pure Magnitude pruning (Sparsity={self.sparsity})...")
        t_start = time.time()

        layers = self.profiler._get_model_layers()
        pruned_layer_count = 0

        for i, layer in tqdm(enumerate(layers), total=len(layers), desc="Magnitude Pruning"):
            pruned_in_this_layer = False
            for n, m in layer.named_modules():
                if isinstance(m, nn.Linear):
                    name = f"layer_{i}_{n}"

                    # Verify dictionary alignment
                    if name not in self.profiler.text_sq and name not in self.profiler.vision_sq:
                        continue

                    # ==========================================================
                    # Core replacement: ignore activation norms and prune purely by weight magnitude
                    s_score = torch.abs(m.weight.data)
                    # ==========================================================

                    k = int(self.sparsity * s_score.shape[-1])
                    if k > 0:
                        thresholds = torch.sort(s_score, dim=-1)[0][:, k].unsqueeze(-1)
                        mask = (s_score >= thresholds).to(m.weight.dtype)

                        # Force in-place copy_ overwrite to prevent no-op pruning under device_map
                        with torch.no_grad():
                            m.weight.copy_(m.weight * mask)

                        pruned_in_this_layer = True

            if pruned_in_this_layer:
                pruned_layer_count += 1
            else:
                print(f"⚠️ Warning: No Linear modules were pruned in layer {i}!")

        print(
            f"✅ Magnitude pruning completed! Successfully processed {pruned_layer_count} / {len(layers)} layers."
        )
        print(f"⏱️ Mask computation and weight truncation time: {time.time() - t_start:.2f}s")

    def save(self, path):
        print(f"💾 Saving Baseline model to: {path}")
        self.model.save_pretrained(path, safe_serialization=True)
        self.processor.save_pretrained(path)

        # Automatically inject Mistral-aligned Chat Template for seamless lmms-eval compatibility
        tokenizer_config_path = os.path.join(path, "tokenizer_config.json")
        if os.path.exists(tokenizer_config_path):
            with open(tokenizer_config_path, "r", encoding="utf-8") as f:
                config_data = json.load(f)
            config_data["use_fast"] = False
            config_data["chat_template"] = (
                "{% for message in messages %}"
                "{% if message['role'] == 'user' %}[INST] USER: {% else %}ASSISTANT: {% endif %}"
                "{% for item in message['content'] %}"
                "{% if item['type'] == 'text' %}{{ item['text'] }}"
                "{% elif item['type'] == 'image' %}<image>\n{% endif %}"
                "{% endfor %}"
                "{% if message['role'] == 'user' %}\n{% else %} [/INST]{% endif %}"
                "{% endfor %}"
                "{% if add_generation_prompt %}ASSISTANT: {% endif %}"
            )
            with open(tokenizer_config_path, "w", encoding="utf-8") as f:
                json.dump(config_data, f, indent=4)

        tokenizer_json_path = os.path.join(path, "tokenizer.json")
        if os.path.exists(tokenizer_json_path):
            os.remove(tokenizer_json_path)

        with open(Path(path) / "magnitude_config.json", "w") as f:
            json.dump({"sparsity": self.sparsity, "method": "Magnitude_Baseline"}, f)


# ==========================================
# 4. Execution Configuration
# ==========================================
if __name__ == "__main__":
    CONFIG = {
        "model": "./models/llava-v1.6-mistral-7b-hf",
        "txt_data": "./data/text_only/text_256_3.jsonl",
        "vis_json": "./data/image_text/merged_vision_32_6.json",
        "vis_imgs": "./data/image_text",
        "save_to": "./llava-v1.6-mistral-7b-magnitude-FULL-50",
        "stats_cache": "./magnitude_llava-v1.6-mistral-7b-hf.pt",
    }

    total_start = time.time()

    pruner = LlavaNextMagnitudePruner(CONFIG["model"], sparsity=0.65, lambda_f=0.5)
    pruner.load_model()

    if not Path(CONFIG["stats_cache"]).exists():
        print(
            f"\n⚠️ Cache {CONFIG['stats_cache']} not found, running full forward calibration..."
        )
        # Pass num=None for full dataset calibration
        pruner.run_calibration(CONFIG["txt_data"], CONFIG["vis_json"], CONFIG["vis_imgs"], num=None)

        torch.save(
            {
                "text_sq": pruner.profiler.text_sq,
                "vision_sq": pruner.profiler.vision_sq,
            },
            CONFIG["stats_cache"],
        )
        print(f"💾 Activation statistics saved to {CONFIG['stats_cache']}")
    else:
        print(
            f"\n🚀 Cache {CONFIG['stats_cache']} found, skipping forward pass and pruning directly."
        )
        stats = torch.load(CONFIG["stats_cache"], map_location="cpu", weights_only=False)

        pruner.profiler = CMAProfiler(pruner.model)
        pruner.profiler.text_sq = stats["text_sq"]
        pruner.profiler.vision_sq = stats["vision_sq"]

    # Execute Magnitude pruning
    pruner.execute_pruning()

    # Save pruned model
    pruner.save(CONFIG["save_to"])

    print(
        f"\n🏁 Magnitude (Baseline) pruning finished! Total elapsed time: {time.time() - total_start:.2f}s"
    )
