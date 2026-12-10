"""
CMA_Log1P Pruning Algorithm - 2:4 Structured Sparsity Edition (Tailored for LLaVA-v1.6-Mistral-7B-HF)
Features:
1. Adapts to the layer hierarchy of LLaVA-v1.6-Mistral and the LlavaNext architecture.
2. Automatically switches to Mistral's [INST] prompt template for multimodal calibration.
3. Implements standard N:M (2:4) structured pruning for hardware acceleration on NVIDIA Sparse Tensor Cores.
4. Automatically injects a Mistral-aligned Chat Template upon saving to eliminate compatibility issues.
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
from transformers import AutoProcessor, LlavaNextForConditionalGeneration  # Use LlavaNext for LLaVA-v1.6


# ==========================================
# 1. Cross-Modal Calibration Dataset Builder
# ==========================================
class MultimodalCalibration:
    @staticmethod
    def get_text_samples(jsonl_path, num_samples=None):
        print(f"📚 Loading text dataset: {jsonl_path}")
        texts = []
        try:
            with open(jsonl_path, "r", encoding="utf-8") as f:
                for line in f:
                    if num_samples is not None and len(texts) >= num_samples:
                        break
                    data = json.loads(line.strip())
                    content = data.get("text", "")
                    if not content and "conversations" in data:
                        content = "\n".join(
                            [c["value"] for c in data["conversations"] if c["from"] == "human"]
                        )
                    if len(content.strip()) > 10:
                        texts.append(content.strip())
        except Exception as e:
            print(f"❌ Failed to read file: {e}")
        print(f"✅ Successfully loaded {len(texts)} text samples.")
        return texts

    @staticmethod
    def get_vision_samples(json_path, image_folder, num_samples=None):
        print(f"🖼️ Loading vision-language instruction dataset: {json_path}")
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
        print(f"✅ Successfully loaded {len(samples)} vision-language samples.")
        return samples


# ==========================================
# 2. CMA Activation Profiler
# ==========================================
class CMAProfiler:
    def __init__(self, model):
        self.model = model
        self.hooks = []
        self.act_stats = {}
        self.current_mode = None

    def _get_model_layers(self):
        """Robust layer extraction logic compatible with Mistral backbone paths."""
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
                    self.hooks.append(m.register_forward_hook(make_hook(f"layer_{i}_{n}")))

    def remove_hooks(self):
        for h in self.hooks:
            h.remove()
        self.hooks = []

    def get_cma_norms(self, name, lambda_f=0.5):
        s = self.act_stats[name]
        a_txt = (
            torch.sqrt(s["t_sq"] / s["t_cnt"]) if s["t_cnt"] > 0 else torch.zeros_like(s["t_sq"])
        )
        a_vis = (
            torch.sqrt(s["v_sq"] / s["v_cnt"]) if s["v_cnt"] > 0 else torch.zeros_like(s["v_sq"])
        )

        # Core CMA-Log1P mathematical formulation
        a_cma = lambda_f * torch.log1p(a_txt) + (1 - lambda_f) * torch.log1p(a_vis)
        return a_cma.float()


# ==========================================
# 3. Pruning Execution Engine (2:4 Structured Sparsity)
# ==========================================
class LlavaCmaPruner:
    # 2:4 structured sparsity inherently enforces a fixed 50% sparsity ratio;
    # the sparsity parameter is retained for API compatibility.
    def __init__(self, model_path, sparsity=0.5, lambda_f=0.5):
        self.model_path = model_path
        self.sparsity = 0.5  # Enforced at 50% to match the 2:4 sparsity pattern
        self.lambda_f = lambda_f
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.processor = None
        self.profiler = None

    def load_model(self):
        print(f"📦 Loading LLaVA-v1.6-Mistral-7B from: {self.model_path}")
        self.processor = AutoProcessor.from_pretrained(self.model_path)
        # Load model using LlavaNextForConditionalGeneration
        self.model = LlavaNextForConditionalGeneration.from_pretrained(
            self.model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            low_cpu_mem_usage=True,
            attn_implementation="flash_attention_2",
        ).eval()

    def run_calibration(self, txt_p, vis_j, vis_i, num=None):
        t_samples = MultimodalCalibration.get_text_samples(txt_p, num)
        v_samples = MultimodalCalibration.get_vision_samples(vis_j, vis_i, num)

        self.profiler = CMAProfiler(self.model)
        self.profiler.register_hooks()

        self.profiler.current_mode = "txt"
        for text in tqdm(t_samples, desc="Processing Text"):
            # Adapt to Mistral prompt format [INST] ... [/INST]
            prompt = f"[INST] USER: {text}\nASSISTANT: [/INST]"
            inputs = self.processor(text=prompt, return_tensors="pt").to(self.device)
            with torch.no_grad():
                self.model(**inputs)

        self.profiler.current_mode = "vis"
        for s in tqdm(v_samples, desc="Processing Vision"):
            # Adapt to Mistral multimodal prompt format [INST] ... [/INST]
            prompt = f"[INST] USER: <image>\n{s['text']}\nASSISTANT: [/INST]"
            inputs = self.processor(text=prompt, images=s["image"], return_tensors="pt").to(
                self.device
            )
            with torch.no_grad():
                self.model(**inputs)
            del inputs
            torch.cuda.empty_cache()

        self.profiler.remove_hooks()

    def save_calibration_stats(self, save_path):
        print(f"💾 Saving calibration statistics to: {save_path}")
        torch.save(self.profiler.act_stats, save_path)

    def load_calibration_stats(self, load_path):
        print(f"🔄 Loading calibration statistics from cache: {load_path}")
        if self.profiler is None:
            self.profiler = CMAProfiler(self.model)
        self.profiler.act_stats = torch.load(load_path, map_location="cpu", weights_only=False)

    def execute_pruning(self):
        print("✂️ Executing CMA 2:4 structured pruning...")
        layers = self.profiler._get_model_layers()
        for i, layer in tqdm(enumerate(layers), total=len(layers), desc="Pruning Layers"):
            for n, m in layer.named_modules():
                if isinstance(m, nn.Linear):
                    name = f"layer_{i}_{n}"
                    if name in self.profiler.act_stats:
                        # 1. Compute weight importance scores
                        a_cma = self.profiler.get_cma_norms(name, self.lambda_f).to(m.weight.device)
                        s_score = torch.abs(m.weight.data) * a_cma.unsqueeze(0)

                        # 2. Verify input dimension divisibility by 4 for 2:4 sparsity
                        out_features, in_features = s_score.shape
                        if in_features % 4 != 0:
                            print(
                                f"⚠️ Skipping {name}: input features ({in_features}) not divisible by 4."
                            )
                            continue

                        # 3. Reshape scores into blocks of 4 elements
                        # [out_features, in_features] -> [out_features, in_features // 4, 4]
                        s_score_blocks = s_score.view(out_features, -1, 4)

                        # 4. Find indices of the top-2 scores within each 4-element block
                        _, top2_indices = torch.topk(s_score_blocks, 2, dim=-1)

                        # 5. Construct block mask and set retained top-2 positions to 1
                        mask_blocks = torch.zeros_like(s_score_blocks)
                        mask_blocks.scatter_(-1, top2_indices, 1)

                        # 6. Reshape mask back to original weight dimensions and cast to model dtype
                        mask = mask_blocks.view_as(s_score).to(m.weight.dtype)

                        # 7. Apply pruning mask
                        m.weight.data.mul_(mask)

    def save(self, path):
        print(f"💾 Saving pruned model to: {path}")
        self.model.save_pretrained(path, safe_serialization=True)
        self.processor.save_pretrained(path)

        # Inject Mistral-aligned Chat Template for seamless lmms-eval compatibility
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
            print("✅ Injected Mistral-specific Chat Template and disabled Fast Tokenizer.")

        tokenizer_json_path = os.path.join(path, "tokenizer.json")
        if os.path.exists(tokenizer_json_path):
            os.remove(tokenizer_json_path)
            print("✅ Removed tokenizer.json to prevent tokenizer compatibility issues.")

        print(
            "🎉 Model saved and configured successfully! Ready for lmms-eval evaluation and TensorRT-LLM deployment."
        )


# ==========================================
# 4. Execution Configuration
# ==========================================
if __name__ == "__main__":
    CONFIG = {
        # Replace with your local or Hugging Face path for llava-v1.6-mistral-7b-hf
        "model": "./models/llava-v1.6-mistral-7b-hf",
        "txt_data": "./data/text_only/text_256_3.jsonl",
        "vis_json": "./data/image_text/merged_vision_32_6.json",
        "vis_imgs": "./data/image_text",
        # Output directory for the 2:4 sparse model
        "save_to": "./llava-v1.6-mistral-7b-cma-2-4-sparse",
        "stats_cache": "./cma_Log1p_LLaVA_v1.6_mistral_stats_7b.pt",
    }

    total_start = time.time()

    pruner = LlavaCmaPruner(CONFIG["model"], sparsity=0.50, lambda_f=0.5)
    pruner.load_model()

    t_load = time.time() - total_start
    print(f"⏱️ Model loading time: {t_load:.2f}s\n")

    t_calib_start = time.time()
    if not Path(CONFIG["stats_cache"]).exists():
        pruner.run_calibration(CONFIG["txt_data"], CONFIG["vis_json"], CONFIG["vis_imgs"], num=None)
        pruner.save_calibration_stats(CONFIG["stats_cache"])
    else:
        pruner.load_calibration_stats(CONFIG["stats_cache"])
    t_calib = time.time() - t_calib_start
    print(f"⏱️ Feature extraction time: {t_calib:.2f}s\n")

    t_prune_start = time.time()
    pruner.execute_pruning()
    t_prune = time.time() - t_prune_start
    print(f"⏱️ Core pruning time: {t_prune:.2f}s\n")

    t_save_start = time.time()
    pruner.save(CONFIG["save_to"])
    t_save = time.time() - t_save_start
    print(f"⏱️ Model saving time: {t_save:.2f}s\n")

    print(f"🏁 Pipeline finished! Total elapsed time: {time.time() - total_start:.2f}s")
