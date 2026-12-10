"""
Cross-Modal Activation Weight Importance Pruning - Baseline Comparison: OWL (Tailored for LLaVA-v1.6-Mistral-7B-HF)
Upgrades: Supports three sparsity allocation strategies (hard_cap, rebalance, progressive_rebalance) and accurately tracks real global sparsity.
Features: Dynamic layer extraction, FlashAttention-2 acceleration, decoupled multimodal profiling, and automatic compatibility patches.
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
        print(f"📚 Loading JSONL text dataset from local disk: {jsonl_path}")
        texts = []
        try:
            with open(jsonl_path, "r", encoding="utf-8") as f:
                for line in f:
                    if num_samples is not None and len(texts) >= num_samples:
                        break
                    try:
                        data = json.loads(line.strip())
                        content = data.get("text", "") or "\n".join(
                            [
                                f"{c.get('from', 'user')}: {c.get('value', '')}"
                                for c in data.get("conversations", [])
                            ]
                        )
                        content = content.strip()
                        if len(content) > 10:
                            texts.append(content)
                    except Exception:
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
                samples.append({"image": Image.open(img_full_path).convert("RGB"), "text": prompt})
            except Exception:
                continue
        return samples


# ==========================================
# 2. Base Activation Profiler
# ==========================================
class OWLProfiler:
    def __init__(self, model):
        self.model = model
        self.hooks = []
        self.act_stats = {}
        self.current_mode = None

    def _get_model_layers(self):
        """Layer extraction tailored for LLaVA / LLaVA-NeXt architectures."""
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
# 3. OWL Pruning Execution Engine
# ==========================================
class LlavaOwlPruner:
    def __init__(self, model_path, sparsity=0.5):
        self.model_path = model_path
        self.target_sparsity = sparsity
        self.real_global_sparsity = 0.0
        self.strategy_used = ""
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.processor = None
        self.profiler = None

    def load_model(self):
        print(
            f"📦 Loading LLaVA-v1.6-Mistral-7B from: {self.model_path} (FlashAttention-2 enabled ⚡)"
        )
        self.processor = AutoProcessor.from_pretrained(self.model_path)
        self.model = LlavaNextForConditionalGeneration.from_pretrained(
            self.model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            attn_implementation="flash_attention_2",
            low_cpu_mem_usage=True,
        ).eval()

    def _get_model_layers(self):
        """Reuse layer extraction logic."""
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

    def run_calibration(self, txt_p, vis_j, vis_i, num=None):
        t_samples = MultimodalCalibration.get_text_samples(txt_p, num)
        v_samples = MultimodalCalibration.get_vision_samples(vis_j, vis_i, num)

        self.profiler = OWLProfiler(self.model)
        self.profiler.register_hooks()

        # Text calibration (adapted to Mistral [INST] format)
        self.profiler.current_mode = "txt"
        for text in tqdm(t_samples, desc="Processing Text"):
            prompt = f"[INST] {text} [/INST]"
            inputs = self.processor(text=prompt, return_tensors="pt").to(self.device)
            with torch.no_grad():
                self.model(**inputs)

        # Vision calibration (adapted to Mistral multimodal [INST] format)
        self.profiler.current_mode = "vis"
        for s in tqdm(v_samples, desc="Processing Vision"):
            prompt = f"[INST] <image>\n{s['text']} [/INST]"
            inputs = self.processor(text=prompt, images=s["image"], return_tensors="pt").to(
                self.device
            )
            with torch.no_grad():
                self.model(**inputs)
            del inputs
            torch.cuda.empty_cache()

        self.profiler.remove_hooks()

    def save_calibration_stats(self, save_path):
        torch.save(self.profiler.act_stats, save_path)

    def load_calibration_stats(self, load_path):
        if self.profiler is None:
            self.profiler = OWLProfiler(self.model)
        self.profiler.act_stats = torch.load(load_path, map_location="cpu", weights_only=False)

    # Core Multi-Strategy Sparsity Allocation Logic
    def execute_pruning(self, max_layer_sparsity=None, strategy="progressive_rebalance"):
        """
        strategy:
          - "hard_cap": Direct hard clamping (may result in slightly lower achieved global sparsity).
          - "rebalance": Static rebalancing using a fixed max_layer_sparsity cap.
          - "progressive_rebalance": Dynamic progressive rebalancing, starting at target+0.1 and relaxing incrementally to prevent excessive single-layer pruning.
        """
        self.strategy_used = strategy
        if max_layer_sparsity is None:
            max_layer_sparsity = min(self.target_sparsity + 0.1, 0.99)

        print("\n🦉 Starting cross-modal OWL-Pruning")
        print(f"  - Target Global Sparsity : {self.target_sparsity * 100:.1f}%")
        print(f"  - Allocation Strategy    : {strategy}")

        layers = self._get_model_layers()
        num_layers = len(layers)

        # --- Step A: Compute Outlier Ratio (OR) ---
        layer_outlier_ratios = {}
        for i, layer in enumerate(layers):
            layer_or_sum = 0.0
            linear_count = 0
            for n, m in layer.named_modules():
                if isinstance(m, nn.Linear):
                    s = self.profiler.act_stats[f"layer_{i}_{n}"]
                    a_t = (
                        torch.sqrt(s["t_sq"] / s["t_cnt"])
                        if s["t_cnt"] > 0
                        else torch.zeros_like(s["t_sq"])
                    )
                    a_v = (
                        torch.sqrt(s["v_sq"] / s["v_cnt"])
                        if s["v_cnt"] > 0
                        else torch.zeros_like(s["v_sq"])
                    )
                    a_total = a_t.float() + a_v.float()

                    mean_val = torch.mean(a_total) + 1e-8
                    max_val = torch.max(a_total)
                    layer_or_sum += (max_val / mean_val).item()
                    linear_count += 1
            layer_outlier_ratios[i] = layer_or_sum / linear_count if linear_count > 0 else 1.0

        inv_ors = torch.tensor([1.0 / layer_outlier_ratios[i] for i in range(num_layers)])

        # --- Step B: Sparsity Allocation Algorithm ---
        layer_sparsities = []

        if strategy == "hard_cap":
            inv_ors_normalized = inv_ors / torch.sum(inv_ors)
            layer_sparsities = self.target_sparsity * (inv_ors_normalized * num_layers)
            layer_sparsities = torch.clamp(
                layer_sparsities, min=0.01, max=max_layer_sparsity
            ).tolist()

        elif strategy == "rebalance":
            unallocated_layers = set(range(num_layers))
            allocated_sparsities = {}
            remaining_sparsity_sum = self.target_sparsity * num_layers

            while True:
                unallocated_weights_sum = sum(inv_ors[i].item() for i in unallocated_layers)
                if unallocated_weights_sum == 0:
                    break
                temp_sparsities = {}
                for i in unallocated_layers:
                    temp_sparsities[i] = (
                        inv_ors[i].item() / unallocated_weights_sum
                    ) * remaining_sparsity_sum
                exceeding_layers = [i for i, s in temp_sparsities.items() if s > max_layer_sparsity]
                if not exceeding_layers:
                    for i, s in temp_sparsities.items():
                        allocated_sparsities[i] = s
                    break
                for i in exceeding_layers:
                    allocated_sparsities[i] = max_layer_sparsity
                    remaining_sparsity_sum -= max_layer_sparsity
                    unallocated_layers.remove(i)
            layer_sparsities = [max(0.01, allocated_sparsities[i]) for i in range(num_layers)]

        elif strategy == "progressive_rebalance":
            margins = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
            allocated_sparsities = {}
            final_cap_used = 0.0

            for margin in margins:
                current_cap = min(self.target_sparsity + margin, 0.99)
                print(
                    f"  🔍 [Progressive] Trying dynamic balanced allocation with cap {current_cap * 100:.1f}% (+{margin})..."
                )

                unallocated_layers = set(range(num_layers))
                temp_allocated = {}
                remaining_sparsity_sum = self.target_sparsity * num_layers
                success = True

                while True:
                    unallocated_weights_sum = sum(inv_ors[i].item() for i in unallocated_layers)
                    if unallocated_weights_sum == 0:
                        if remaining_sparsity_sum > 1e-4:
                            success = False
                        break

                    temp_sparsities = {}
                    for i in unallocated_layers:
                        temp_sparsities[i] = (
                            inv_ors[i].item() / unallocated_weights_sum
                        ) * remaining_sparsity_sum

                    exceeding_layers = [i for i, s in temp_sparsities.items() if s > current_cap]

                    if not exceeding_layers:
                        for i, s in temp_sparsities.items():
                            temp_allocated[i] = s
                        break

                    if len(exceeding_layers) == len(unallocated_layers):
                        success = False
                        break

                    for i in exceeding_layers:
                        temp_allocated[i] = current_cap
                        remaining_sparsity_sum -= current_cap
                        unallocated_layers.remove(i)

                if success:
                    print(
                        f"  ✅ [Progressive] Allocation succeeded! Target global sparsity achieved under cap {current_cap * 100:.1f}%."
                    )
                    final_cap_used = current_cap
                    for i in range(num_layers):
                        allocated_sparsities[i] = temp_allocated[i]
                    break
                else:
                    print("  ⚠️ [Progressive] Insufficient capacity, relaxing to next threshold...")

            layer_sparsities = [max(0.01, allocated_sparsities[i]) for i in range(num_layers)]
            max_layer_sparsity = final_cap_used

        # --- Step C: Print Allocation Monitor ---
        print("\n" + "=" * 50)
        print("📊 Final Layer-wise Allocation Results:")
        print("-" * 50)
        for i, (sparsity, or_val) in enumerate(
            zip(layer_sparsities, layer_outlier_ratios.values())
        ):
            warning = " ⚠️ (Reached current cap)" if sparsity >= max_layer_sparsity - 1e-4 else ""
            print(
                f"  Layer {i:02d} | Outlier Ratio: {or_val:7.2f} | Allocated Sparsity: {sparsity * 100:5.2f}% {warning}"
            )
        print("=" * 50 + "\n")

        # --- Step D: Apply Weight Masks and Verify Sparsity ---
        print("✂️ Applying weight masks and truncating weights...")
        total_params = 0
        total_pruned_params = 0

        for i, layer in enumerate(layers):
            current_layer_sparsity = layer_sparsities[i]

            for n, m in layer.named_modules():
                if isinstance(m, nn.Linear):
                    name = f"layer_{i}_{n}"
                    s = self.profiler.act_stats[name]

                    a_t = torch.sqrt(s["t_sq"] / s["t_cnt"]).float()
                    a_v = torch.sqrt(s["v_sq"] / s["v_cnt"]).float()
                    a_total = (a_t + a_v).to(m.weight.device)

                    s_score = torch.abs(m.weight.data) * a_total.unsqueeze(0)

                    rows, cols = m.weight.shape
                    total_params += rows * cols
                    k = int((1.0 - current_layer_sparsity) * cols)
                    total_pruned_params += rows * (cols - k)

                    if k == 0:
                        m.weight.data.zero_()
                        continue
                    if k == cols:
                        continue

                    thresholds = torch.sort(s_score, dim=-1)[0][:, -k].unsqueeze(-1)
                    mask = (s_score >= thresholds).to(m.weight.dtype)
                    m.weight.data.mul_(mask)

        # Compute actual achieved global sparsity
        self.real_global_sparsity = total_pruned_params / total_params if total_params > 0 else 0.0

        print("\n" + "🚀" * 20)
        print("🎯 [Final Pruning Accounting Report]")
        print(f"  Target Global Sparsity   : {self.target_sparsity * 100:.2f}%")
        print(f"  Achieved Global Sparsity : {self.real_global_sparsity * 100:.2f}%")
        if strategy == "hard_cap":
            print(
                "  (Note: Hard capping typically results in slightly lower achieved sparsity than target)"
            )
        elif strategy == "progressive_rebalance":
            print(
                "  (Note: Progressive rebalancing matches the target global sparsity while enforcing a safe per-layer cap)"
            )
        print(f"  (Total parameters: {total_params:,} | Pruned parameters: {total_pruned_params:,})")
        print("🚀" * 20 + "\n")

    def save(self, path):
        print(f"💾 Saving pruned model to: {path}")
        # 1. Save model weights and processor
        self.model.save_pretrained(path, safe_serialization=True)
        self.processor.save_pretrained(path)

        # 2. Inject LLaVA-1.6 compatibility patches (prevents lmms-eval errors)
        tokenizer_config_path = os.path.join(path, "tokenizer_config.json")
        if os.path.exists(tokenizer_config_path):
            with open(tokenizer_config_path, "r", encoding="utf-8") as f:
                config_data = json.load(f)

            # Patch A: Permanently disable Fast Tokenizer (avoids ModelWrapper enum errors)
            config_data["use_fast"] = False

            # Patch B: Inject official LLaVA 1.6 Mistral chat template ([INST] format)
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
            print("✅ Injected Mistral Chat Template and disabled Fast Tokenizer!")

        # 3. Cleanup: Remove tokenizer.json to prevent underlying tokenizer crashes
        tokenizer_json_path = os.path.join(path, "tokenizer.json")
        if os.path.exists(tokenizer_json_path):
            os.remove(tokenizer_json_path)
            print("✅ Removed tokenizer.json to prevent compatibility issues.")

        with open(Path(path) / "owl_config.json", "w") as f:
            json.dump(
                {
                    "method": "OWL",
                    "strategy": self.strategy_used,
                    "target_global_sparsity": self.target_sparsity,
                    "real_global_sparsity": self.real_global_sparsity,
                },
                f,
            )
        print("🎉 Model saved and patched successfully! Ready for lmms-eval evaluation.")


# ==========================================
# 4. Execution Configuration (Main)
# ==========================================
if __name__ == "__main__":
    CONFIG = {
        "model": "./models/llava-v1.6-mistral-7b-hf",
        "txt_data": "./data/text_only/text_256_3.jsonl",
        "vis_json": "./data/image_text/merged_vision_32_6.json",
        "vis_imgs": "./data/image_text",
        "save_to": "./llava-v1.6-mistral-7b-OWL-Progressive-50",
        "stats_cache": "./owl_LLaVA_stats_v1.6_mistral_7b.pt",
    }

    # Instantiate Pruner with 50% global target sparsity
    pruner = LlavaOwlPruner(CONFIG["model"], sparsity=0.50)
    pruner.load_model()

    if not Path(CONFIG["stats_cache"]).exists():
        pruner.run_calibration(CONFIG["txt_data"], CONFIG["vis_json"], CONFIG["vis_imgs"], num=None)
        pruner.save_calibration_stats(CONFIG["stats_cache"])
    else:
        pruner.load_calibration_stats(CONFIG["stats_cache"])

    # ==============================================================
    # Allocation Strategy Options:
    # strategy = "hard_cap"              : Direct hard truncation
    # strategy = "rebalance"             : Static rebalancing (bounded by max_layer_sparsity)
    # strategy = "progressive_rebalance" : Dynamic progressive rebalancing
    # ==============================================================

    # Use static rebalancing strategy with max_layer_sparsity=0.6
    pruner.execute_pruning(max_layer_sparsity=0.6, strategy="rebalance")

    # Uncomment below to switch to dynamic progressive rebalancing:
    # pruner.execute_pruning(strategy="progressive_rebalance")

    pruner.save(CONFIG["save_to"])
