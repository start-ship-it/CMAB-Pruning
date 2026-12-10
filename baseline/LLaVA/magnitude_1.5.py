"""
Magnitude Pruning Baseline - Tailored for LLaVA-v1.5-7B
Features:
1. Full Dataset Loading: supports loading complete text and vision-language calibration datasets.
2. Preserves the full CMAProfiler pipeline to align experimental variables.
3. Discards activation statistics during pruning and scores weights purely by magnitude: s_score = torch.abs(m.weight.data).
4. Automatically injects a Vicuna-aligned Chat Template upon export for seamless lmms-eval integration.
"""

import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from tqdm import tqdm
from transformers import AutoProcessor, LlavaForConditionalGeneration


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
                    # Loads all samples if num_samples is None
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
        samples, image_root = [], Path(image_folder)
        for item in data:
            if num_samples is not None and len(samples) >= num_samples:
                break
            img_full_path = image_root / item.get("image", "")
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
# 2. Activation Profiler (Preserved to Align Experimental Variables)
# ==========================================
class CMAProfiler:
    def __init__(self, model, lambda_f=0.5):
        self.model = model
        self.lambda_f = lambda_f
        self.hooks = []
        self.act_stats = {}
        self.current_mode = None

    def _get_model_layers(self):
        """Layer extraction tailored for LLaVA-v1.5-7B."""
        if hasattr(self.model, "language_model"):
            llm = self.model.language_model
            if hasattr(llm, "model") and hasattr(llm.model, "layers"):
                return llm.model.layers
            elif hasattr(llm, "layers"):
                return llm.layers

        if hasattr(self.model, "model") and hasattr(self.model.model, "layers"):
            return self.model.model.layers
        elif hasattr(self.model, "layers"):
            return self.model.layers

        raise AttributeError("Unable to locate Transformer layers. Please check the model architecture.")

    def register_hooks(self):
        self.remove_hooks()

        def make_hook(name):
            def hook(module, input, output):
                x = input[0].detach()
                x_flat = x.view(-1, x.shape[-1])
                sq_sum = torch.sum(x_flat.pow(2), dim=0).cpu().double()
                count = x_flat.shape[0]

                if name not in self.act_stats:
                    self.act_stats[name] = {
                        "t_sq": torch.zeros_like(sq_sum),
                        "t_cnt": 0,
                        "v_sq": torch.zeros_like(sq_sum),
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
                    self.hooks.append(m.register_forward_hook(make_hook(f"layer_{i}_{n}")))

    def remove_hooks(self):
        for h in self.hooks:
            h.remove()
        self.hooks = []


# ==========================================
# 3. Magnitude Pruning Execution Engine
# ==========================================
class LlavaMagnitudePruner:
    def __init__(self, model_path, sparsity=0.5, lambda_f=0.5):
        self.model_path = model_path
        self.sparsity = sparsity
        self.lambda_f = lambda_f
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.processor = None
        self.profiler = None

    def load_model(self):
        print(f"📦 Loading LLaVA-v1.5-7B from: {self.model_path} (FlashAttention-2 enabled ⚡)")
        self.processor = AutoProcessor.from_pretrained(self.model_path)
        self.model = LlavaForConditionalGeneration.from_pretrained(
            self.model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            attn_implementation="flash_attention_2",
            low_cpu_mem_usage=True,
        ).eval()

    def run_calibration(self, txt_p, vis_j, vis_i, num=None):
        self.profiler = CMAProfiler(self.model, self.lambda_f)
        self.profiler.register_hooks()

        t_samples = MultimodalCalibration.get_text_samples(txt_p, num)
        self.profiler.current_mode = "txt"
        for text in tqdm(t_samples, desc="Calibrating Text"):
            prompt = f"USER: {text}\nASSISTANT:"
            inputs = self.processor(text=prompt, return_tensors="pt").to(self.device)
            with torch.no_grad():
                self.model(**inputs)

        v_samples = MultimodalCalibration.get_vision_samples(vis_j, vis_i, num)
        self.profiler.current_mode = "vis"
        for s in tqdm(v_samples, desc="Calibrating Vision"):
            prompt = f"USER: <image>\n{s['text']}\nASSISTANT:"
            inputs = self.processor(text=prompt, images=s["image"], return_tensors="pt").to(
                self.device
            )
            with torch.no_grad():
                self.model(**inputs)

        self.profiler.remove_hooks()

    def execute_pruning(self):
        print(f"✂️ Executing pure Magnitude pruning (Sparsity={self.sparsity})...")
        layers = self.profiler._get_model_layers()
        for i, layer in tqdm(enumerate(layers), total=len(layers), desc="Magnitude Pruning"):
            for n, m in layer.named_modules():
                if isinstance(m, nn.Linear) and f"layer_{i}_{n}" in self.profiler.act_stats:
                    # Core replacement: ignore activation statistics and score weights purely by absolute magnitude
                    s_score = torch.abs(m.weight.data)

                    # Row-wise threshold truncation
                    k = int(self.sparsity * s_score.shape[-1])
                    if k > 0:
                        thresholds = torch.sort(s_score, dim=-1)[0][:, k].unsqueeze(-1)
                        mask = (s_score >= thresholds).to(m.weight.dtype)
                        m.weight.data.mul_(mask)

    def save(self, path):
        print(f"💾 Saving pruned model to: {path}")
        self.model.save_pretrained(path)
        self.processor.save_pretrained(path)

        # Patch: Automatically inject LLaVA Chat Template and disable fast tokenizer
        tokenizer_config_path = os.path.join(path, "tokenizer_config.json")
        if os.path.exists(tokenizer_config_path):
            with open(tokenizer_config_path, "r", encoding="utf-8") as f:
                config_data = json.load(f)
            config_data["use_fast"] = False
            config_data["chat_template"] = (
                "{% for message in messages %}"
                "{% if message['role'] == 'user' %}USER: {% else %}ASSISTANT: {% endif %}"
                "{% for item in message['content'] %}"
                "{% if item['type'] == 'text' %}{{ item['text'] }}"
                "{% elif item['type'] == 'image' %}<image>\n{% endif %}"
                "{% endfor %}"
                "{% if message['role'] == 'user' %}\n{% else %}</s>{% endif %}"
                "{% endfor %}"
                "{% if add_generation_prompt %}ASSISTANT: {% endif %}"
            )
            with open(tokenizer_config_path, "w", encoding="utf-8") as f:
                json.dump(config_data, f, indent=4)

        tokenizer_json_path = os.path.join(path, "tokenizer.json")
        if os.path.exists(tokenizer_json_path):
            os.remove(tokenizer_json_path)

        with open(Path(path) / "magnitude_config.json", "w") as f:
            json.dump({"sparsity": self.sparsity, "method": "brute_force_magnitude_llava"}, f)


# ==========================================
# 4. Execution Configuration
# ==========================================
if __name__ == "__main__":
    CONFIG = {
        "model": "./models/llava-1.5-7b-hf",
        "txt_data": "./data/text_only/text_256_3.jsonl",
        "vis_json": "./data/image_text/merged_vision_32_6.json",
        "vis_imgs": "./data/image_text",
        "save_to": "./llava-1.5-7b-magnitude-FULL-50",
        "stats_cache": "./cma_Log1p_LLaVA_1.5_stats_FULL_7B.pt",
    }

    total_start = time.time()

    pruner = LlavaMagnitudePruner(CONFIG["model"], sparsity=0.70, lambda_f=0.5)
    pruner.load_model()

    if not Path(CONFIG["stats_cache"]).exists():
        print(
            f"\n⚠️ Cache {CONFIG['stats_cache']} not found, running full forward calibration..."
        )
        # Pass num=None for full dataset calibration
        pruner.run_calibration(CONFIG["txt_data"], CONFIG["vis_json"], CONFIG["vis_imgs"], num=None)
        torch.save(pruner.profiler.act_stats, CONFIG["stats_cache"])
    else:
        print(f"\n✅ Existing full cache {CONFIG['stats_cache']} found, loading directly!")
        pruner.profiler = CMAProfiler(pruner.model)
        pruner.profiler.act_stats = torch.load(
            CONFIG["stats_cache"], map_location="cpu", weights_only=False
        )

    pruner.execute_pruning()
    pruner.save(CONFIG["save_to"])

    print(f"\n🎉 Magnitude pruning completed! Total elapsed time: {time.time() - total_start:.2f}s")
