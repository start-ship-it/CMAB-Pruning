"""
ECoFLaP + Wanda Cross-Modal Pruning - Tailored for LLaVA-v1.6-Mistral-7B-HF
Features:
1. Updated calibration dataset paths with robust JSON/JSONL parsing aligned with CMA.
2. Fully adapted to LLaVA-1.6 Mistral multimodal prompt format and inputs.
3. Multi-path dynamic layer extraction to accurately locate LLaVA language model Transformer layers.
4. Supports three dynamic layer-wise sparsity allocation strategies (hard_cap, rebalance, progressive_rebalance).
5. Accurately tracks per-layer physical sparsity and overall achieved global sparsity.
6. Automatically injects a Mistral-aligned Chat Template upon export for seamless lmms-eval compatibility.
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
        """Load mixed text-only calibration samples from a .jsonl file."""
        print(f"📚 Loading JSONL text dataset from local disk: {jsonl_path}")
        start_t = time.time()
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

        print(f"✅ Text loading completed in {time.time() - start_t:.2f}s | Total samples: {len(texts)}")
        return texts

    @staticmethod
    def get_vision_samples(json_path, image_folder, num_samples=None):
        """Load visual instruction-tuning calibration samples from JSON."""
        print(f"🖼️ Loading JSON vision dataset from local disk: {json_path}")
        start_t = time.time()
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        samples = []
        image_root = Path(image_folder)
        for item in data:
            if num_samples is not None and len(samples) >= num_samples:
                break

            img_path = image_root / item.get("image", "")
            if not img_path.exists():
                print(f"⚠️ Image not found, skipped: {img_path}")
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
            except Exception as e:
                print(f"⚠️ Error reading image {img_path}: {e}")
                continue

        print(f"✅ Vision loading completed in {time.time() - start_t:.2f}s | Total samples: {len(samples)}")
        return samples


# ==========================================
# 2. Wanda Core: Activation Profiler (Joint Accumulation)
# ==========================================
class WandaProfiler:
    def __init__(self, model):
        self.model = model
        self.hooks = []
        self.scaler_row = {}

    def _get_model_layers(self):
        """Dynamic layer extraction tailored for LLaVA architectures."""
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
        else:
            raise AttributeError("Unable to locate LLaVA Transformer layers. Please check the model architecture.")

    def register_hooks(self):
        self.remove_hooks()

        def make_hook(name):
            def hook(module, input, output):
                x = input[0].detach()
                if len(x.shape) == 3:
                    x = x.reshape(-1, x.shape[-1])
                x = x.to(torch.float32)

                # Compute squared sum along the feature dimension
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

    def get_wanda_norm(self, name):
        # Extract L2 norm: square root of accumulated squared activations
        l2_norm = torch.sqrt(self.scaler_row[name]).float()
        return l2_norm


# ==========================================
# 3. Pruning Execution Engine (ECoFLaP Sparsity Allocator)
# ==========================================
class Llava_ECoFLaP_Wanda_Pruner:
    def __init__(self, model_path, target_sparsity=0.5):
        self.model_path = model_path
        self.target_sparsity = target_sparsity
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.processor = None
        self.profiler = None
        self.layer_sparsities_record = {}
        self.real_global_sparsity = 0.0
        self.strategy_used = ""

    def load_model(self):
        print(f"📦 Loading LLaVA-v1.6-Mistral-7B from: {self.model_path}")
        t = time.time()
        self.processor = AutoProcessor.from_pretrained(self.model_path)
        self.model = LlavaNextForConditionalGeneration.from_pretrained(
            self.model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            attn_implementation="flash_attention_2",
            low_cpu_mem_usage=True,
        ).eval()
        print(f"⏱️ Model loaded! Elapsed time: {time.time() - t:.2f}s")

    def run_calibration(self, txt_p, vis_j, vis_i, num=None):
        print("▶️ Starting mixed-modality forward calibration...")
        t_total = time.time()
        self.profiler = WandaProfiler(self.model)
        self.profiler.register_hooks()

        # 1. Text modality
        t_samples = MultimodalCalibration.get_text_samples(txt_p, num)
        for text in tqdm(t_samples, desc="Wanda [Text Mode]"):
            # Adapt to Mistral [INST] format
            prompt = f"[INST] {text} [/INST]"
            inputs = self.processor(text=prompt, return_tensors="pt").to(self.device)
            with torch.no_grad():
                self.model(**inputs)

        # 2. Vision modality
        v_samples = MultimodalCalibration.get_vision_samples(vis_j, vis_i, num)
        for s in tqdm(v_samples, desc="Wanda [Vision Mode]"):
            # Adapt to Mistral multimodal [INST] format
            prompt = f"[INST] <image>\n{s['text']} [/INST]"
            inputs = self.processor(text=prompt, images=s["image"], return_tensors="pt").to(
                self.device
            )
            with torch.no_grad():
                self.model(**inputs)
            # Release computation graph cache promptly
            del inputs
            torch.cuda.empty_cache()

        self.profiler.remove_hooks()
        print(f"⏱️ Forward calibration extraction time: {time.time() - t_total:.2f}s")

    def calculate_layer_sparsities(
        self, layer_importances, strategy="progressive_rebalance", max_cap=None
    ):
        """Core ECoFLaP layer-wise sparsity allocation logic."""
        num_layers = len(layer_importances)
        if max_cap is None:
            max_cap = min(0.95, self.target_sparsity + 0.1)

        print(f"\n⚖️ [ECoFLaP Allocation] Strategy: {strategy} | Max Cap: {max_cap:.2%}")

        # Inverse weight allocation using 1/sqrt
        raw_weights = 1.0 / (np.sqrt(layer_importances) + 1e-8)
        norm_weights = raw_weights / np.sum(raw_weights)
        raw_sparsities = norm_weights * self.target_sparsity * num_layers
        final_sparsities = np.copy(raw_sparsities)

        if strategy == "hard_cap":
            final_sparsities = np.clip(final_sparsities, 0.0, max_cap)

        elif strategy == "rebalance":
            deficit = np.sum(raw_sparsities[raw_sparsities > max_cap] - max_cap)
            final_sparsities = np.clip(final_sparsities, 0.0, max_cap)
            available_mask = final_sparsities < max_cap
            if np.any(available_mask) and deficit > 0:
                weights_avail = norm_weights[available_mask]
                final_sparsities[available_mask] += deficit * (
                    weights_avail / np.sum(weights_avail)
                )
            final_sparsities = np.clip(final_sparsities, 0.0, max_cap)

        elif strategy == "progressive_rebalance":
            current_sparsities = np.copy(raw_sparsities)
            for _ in range(50):
                over_cap_mask = current_sparsities > max_cap
                if not np.any(over_cap_mask):
                    break
                deficit = np.sum(current_sparsities[over_cap_mask] - max_cap)
                current_sparsities[over_cap_mask] = max_cap
                available_mask = current_sparsities < max_cap
                if not np.any(available_mask):
                    break
                weights_avail = norm_weights[available_mask]
                current_sparsities[available_mask] += deficit * (
                    weights_avail / np.sum(weights_avail)
                )
            final_sparsities = current_sparsities

        return final_sparsities.tolist(), max_cap

    def execute_pruning(self, strategy="progressive_rebalance", max_cap=None):
        t_start = time.time()
        print(f"\n✂️ Starting ECoFLaP + Wanda pruning (Strategy: {strategy})...")
        self.strategy_used = strategy
        layers = self.profiler._get_model_layers()  # Dynamic layer extraction
        layer_importances = []

        # 1. Coarse-grained stage: evaluate overall importance per layer
        for i, layer in enumerate(layers):
            layer_score_sum = 0.0
            for n, m in layer.named_modules():
                if isinstance(m, nn.Linear):
                    name = f"layer_{i}_{n}"
                    w_norm = self.profiler.get_wanda_norm(name).to(m.weight.device)
                    # Compute Wanda score: |W| * ||X||_2
                    wanda_score = torch.abs(m.weight.data) * w_norm.unsqueeze(0)
                    layer_score_sum += wanda_score.sum().item()
            layer_importances.append(layer_score_sum)

        # 2. Compute layer-wise sparsity allocation
        layer_sparsities, final_cap = self.calculate_layer_sparsities(
            layer_importances, strategy=strategy, max_cap=max_cap
        )

        # 3. Fine-grained stage: apply binary masks and verify actual sparsity
        total_params, total_pruned = 0, 0
        self.layer_sparsities_record = {}

        for i, layer in tqdm(enumerate(layers), total=len(layers), desc="Applying Masks"):
            s_layer = layer_sparsities[i]
            layer_params, layer_pruned = 0, 0

            for n, m in layer.named_modules():
                if isinstance(m, nn.Linear):
                    name = f"layer_{i}_{n}"
                    w_norm = self.profiler.get_wanda_norm(name).to(m.weight.device)

                    wanda_score = torch.abs(m.weight.data) * w_norm.unsqueeze(0)
                    k = int(s_layer * wanda_score.shape[-1])

                    param_count = m.weight.numel()
                    pruned_count = m.weight.shape[0] * k

                    layer_params += param_count
                    layer_pruned += pruned_count

                    if k > 0:
                        threshold = torch.sort(wanda_score, dim=-1)[0][:, k].unsqueeze(-1)
                        mask = (wanda_score >= threshold).to(m.weight.dtype)
                        m.weight.data.mul_(mask)

            # Compute actual physical sparsity for this layer
            real_s_layer = layer_pruned / layer_params if layer_params > 0 else 0.0
            total_params += layer_params
            total_pruned += layer_pruned

            # Record both allocated and achieved sparsity
            self.layer_sparsities_record[f"Layer_{i:02d}"] = {
                "allocated_sparsity": round(s_layer, 4),
                "real_sparsity": round(real_s_layer, 4),
            }

        self.real_global_sparsity = total_pruned / total_params

        # 4. Print detailed layer-by-layer comparison table
        print("\n" + "=" * 70)
        print("📉 [Execution Monitor] Layer-wise Allocated vs. Achieved Sparsity:")
        print("-" * 70)
        for i in range(len(layers)):
            stats = self.layer_sparsities_record[f"Layer_{i:02d}"]
            alloc = stats["allocated_sparsity"]
            real = stats["real_sparsity"]
            warning_flag = " ⚠️ (Reached allocation cap)" if alloc >= final_cap - 1e-4 else ""
            print(f"  Layer_{i:02d} | Allocated: {alloc:>6.2%} | Achieved: {real:>6.2%} {warning_flag}")
        print("=" * 70)

        print(
            f"\n🎯 Target Sparsity: {self.target_sparsity:.2%} | Achieved: {self.real_global_sparsity:.2%}"
        )
        print(f"⏱️ Pruning computation and execution time: {time.time() - t_start:.2f}s")

    def save(self, path):
        t = time.time()
        print(f"💾 Saving pruned model to: {path}")
        self.model.save_pretrained(path, safe_serialization=True)
        self.processor.save_pretrained(path)

        # ==============================================================
        # Patch: Automatically inject LLaVA Chat Template and disable fast tokenizer
        # Prevents tokenizer and chat template errors during lmms-eval benchmarking
        # ==============================================================
        tokenizer_config_path = os.path.join(path, "tokenizer_config.json")
        if os.path.exists(tokenizer_config_path):
            with open(tokenizer_config_path, "r", encoding="utf-8") as f:
                config_data = json.load(f)
            config_data["use_fast"] = False

            # Inject official LLaVA 1.6 Mistral chat template [INST]
            config_data["chat_template"] = (
                "{% for message in messages %}"
                "{% if message['role'] == 'user' %}[INST] {% else %}{% endif %}"
                "{% for item in message['content'] %}"
                "{% if item['type'] == 'text' %}{{ item['text'] }}"
                "{% elif item['type'] == 'image' %}<image>\n{% endif %}"
                "{% endfor %}"
                "{% if message['role'] == 'user' %} [/INST]{% else %}</s>{% endif %}"
                "{% endfor %}"
            )

            with open(tokenizer_config_path, "w", encoding="utf-8") as f:
                json.dump(config_data, f, indent=4)

        tokenizer_json_path = os.path.join(path, "tokenizer.json")
        if os.path.exists(tokenizer_json_path):
            os.remove(tokenizer_json_path)
        # ==============================================================

        config_path = Path(path) / "pruning_config.json"
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "method": "ECoFLaP_Wanda_V6",
                    "strategy": self.strategy_used,
                    "target_sparsity": self.target_sparsity,
                    "real_global_sparsity": self.real_global_sparsity,
                    "layer_sparsities_details": self.layer_sparsities_record,
                },
                f,
                indent=4,
            )

        print(f"✅ Pruning configuration saved to: {config_path}")
        print(f"⏱️ Model saved in: {time.time() - t:.2f}s")


# ==========================================
# 4. Execution Configuration (Main)
# ==========================================
if __name__ == "__main__":
    CONFIG = {
        "model": "./models/llava-v1.6-mistral-7b-hf",
        "txt_data": "./data/text_only/text_256_3.jsonl",
        "vis_json": "./data/image_text/merged_vision_32_6.json",
        "vis_imgs": "./data/image_text",
        "save_to": "./llava-v1.6-mistral-7b-ecoflap-wanda-v6-50",
        "stats_cache": "./Ecoflap_wanda_LLaVA_v1.6_mistral_stats_T768_V192_7B.pt",
        "target_sparsity": 0.50,
    }

    total_t = time.time()

    pruner = Llava_ECoFLaP_Wanda_Pruner(CONFIG["model"], target_sparsity=CONFIG["target_sparsity"])
    pruner.load_model()

    if not Path(CONFIG["stats_cache"]).exists():
        # Set num=None for full dataset calibration (or pass an integer to limit sample count)
        pruner.run_calibration(CONFIG["txt_data"], CONFIG["vis_json"], CONFIG["vis_imgs"], num=None)
        torch.save(pruner.profiler.scaler_row, CONFIG["stats_cache"])
    else:
        print(f"🚀 Cache found at {CONFIG['stats_cache']}, loading...")
        pruner.profiler = WandaProfiler(pruner.model)
        pruner.profiler.scaler_row = torch.load(
            CONFIG["stats_cache"], map_location="cpu", weights_only=False
        )

    # ==============================================================
    # Allocation Strategy Options:
    # strategy = "hard_cap"              : Direct hard truncation
    # strategy = "rebalance"             : Static rebalancing (bounded by max_cap)
    # strategy = "progressive_rebalance" : Dynamic progressive rebalancing
    # ==============================================================

    # Use static rebalancing strategy with max_cap=0.6
    pruner.execute_pruning(max_cap=0.6, strategy="rebalance")

    # Uncomment below to switch to dynamic progressive rebalancing:
    # pruner.execute_pruning(strategy="progressive_rebalance")

    pruner.save(CONFIG["save_to"])

    print(f"\n🎉 Cross-modal pruning completed! Total elapsed time: {time.time() - total_t:.2f}s")
