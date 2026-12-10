"""
CMA_Log1P Pruning Algorithm - Ablation Variant 2 (+ Decoupling & Norm / CFD Only)
Features:
1. Adapts to the layer hierarchy of LLaVA-1.5 and the Llava architecture.
2. Retains cross-modal feature decoupling between vision and text activations.
3. Retains logarithmic smoothing (Log1p) and infinity-norm normalization.
4. Removes all dynamic gating mechanisms and applies static equal-weight fusion (lambda = 0.5).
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

    def get_cma_norms(self, name, sparsity, omega=1.0, tau_0=1.0, gamma=1):
        """Ablation Variant 2: Cross-Modal Feature Decoupling & Normalization + Static Equal-Weight Fusion (lambda=0.5)."""
        s = self.act_stats[name]
        eps = 1e-8

        a_t = torch.sqrt(s["t_sq"] / s["t_cnt"]) if s["t_cnt"] > 0 else torch.zeros_like(s["t_sq"])
        a_v = torch.sqrt(s["v_sq"] / s["v_cnt"]) if s["v_cnt"] > 0 else torch.zeros_like(s["v_sq"])
        a_t, a_v = a_t.float(), a_v.float()

        # Logarithmic smoothing (Log1p)
        log_t = torch.log1p(a_t)
        log_v = torch.log1p(a_v)

        # Infinity-norm normalization
        norm_t = log_t / (torch.max(log_t) + eps)
        norm_v = log_v / (torch.max(log_v) + eps)

        # ---------------------------------------------------------
        # [Ablation Modification] Remove energy E, variance contrast delta_sigma,
        # JS divergence, and temperature modulation; fix static fusion weight to 0.5.
        # ---------------------------------------------------------
        lambda_l = 0.5

        # Static equal-weight cross-modal fusion
        act_total = lambda_l * norm_v + (1.0 - lambda_l) * norm_t

        return act_total, lambda_l


# ==========================================
# 3. Pruning Execution Engine
# ==========================================
class LlavaCmaPruner:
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

        self.detailed_lambdas = {}
        self.layer_lambdas_avg = []

    def load_model(self):
        print(f"📦 Loading LLaVA-1.5-7B from: {self.model_path}")
        self.processor = AutoProcessor.from_pretrained(self.model_path)
        self.model = LlavaForConditionalGeneration.from_pretrained(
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
            prompt = f"USER: {text}\nASSISTANT:"
            inputs = self.processor(text=prompt, return_tensors="pt").to(self.device)
            with torch.no_grad():
                self.model(**inputs)

        self.profiler.current_mode = "vis"
        for s in tqdm(v_samples, desc="Processing Vision"):
            prompt = f"USER: <image>\n{s['text']}\nASSISTANT:"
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
        print(
            f"✂️ Executing IT-CMG (Ablation Var 2: Decoupling & Norm, Static lambda=0.5) pruning (Sparsity={self.sparsity})..."
        )
        layers = self.profiler._get_model_layers()

        self.detailed_lambdas = {}
        self.layer_lambdas_avg = []
        attn_lambdas = []
        mlp_lambdas = []

        for i, layer in tqdm(enumerate(layers), total=len(layers), desc="Pruning Layers"):
            layer_lambdas = []
            for n, m in layer.named_modules():
                if isinstance(m, nn.Linear):
                    name = f"layer_{i}_{n}"
                    if name in self.profiler.act_stats:
                        a_cma, dyn_lambda = self.profiler.get_cma_norms(
                            name=name,
                            sparsity=self.sparsity,
                            omega=self.omega,
                            tau_0=self.tau_0,
                            gamma=self.gamma,
                        )
                        a_cma = a_cma.to(m.weight.device)

                        self.detailed_lambdas[name] = float(dyn_lambda)
                        layer_lambdas.append(dyn_lambda)

                        if any(x in n for x in ["q_proj", "k_proj", "v_proj", "o_proj"]):
                            attn_lambdas.append(dyn_lambda)
                        elif any(x in n for x in ["gate_proj", "up_proj", "down_proj"]):
                            mlp_lambdas.append(dyn_lambda)

                        s_score = torch.abs(m.weight.data) * a_cma.unsqueeze(0)

                        k = int(self.sparsity * s_score.shape[-1])
                        if k > 0:
                            thresholds = torch.sort(s_score, dim=-1)[0][:, k].unsqueeze(-1)
                            mask = (s_score >= thresholds).to(m.weight.dtype)
                            m.weight.data.mul_(mask)

            if layer_lambdas:
                self.layer_lambdas_avg.append(float(np.mean(layer_lambdas)))

        print("\n📊 ==================== IT-CMG Static Fusion Report ====================")
        if self.layer_lambdas_avg:
            print(
                f"📈 Global Mean Visual Tendency (Global Mean Lambda): {np.mean(self.layer_lambdas_avg):.4f}"
            )
            print("💡 Note: Variant 2 fixes Lambda at 0.5 across all layers.")
        print("=========================================================================\n")

    def save(self, path):
        print(f"💾 Saving pruned model to: {path}")
        save_dir = Path(path)
        save_dir.mkdir(parents=True, exist_ok=True)

        self.model.save_pretrained(path, safe_serialization=True)
        self.processor.save_pretrained(path)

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
                "{% if message['role'] == 'user' %}\n{% else %} {% endif %}"
                "{% endfor %}"
                "{% if add_generation_prompt %}ASSISTANT: {% endif %}"
            )
            with open(tokenizer_config_path, "w", encoding="utf-8") as f:
                json.dump(config_data, f, indent=4)

        tokenizer_json_path = os.path.join(path, "tokenizer.json")
        if os.path.exists(tokenizer_json_path):
            os.remove(tokenizer_json_path)

        with open(save_dir / "cma_config.json", "w") as f:
            json.dump(
                {
                    "sparsity": self.sparsity,
                    "gating_mode": "Ablation Var 2 (Decoupling & Norm, Static lambda=0.5)",
                },
                f,
                indent=4,
            )

        with open(save_dir / "cma_lambda_trajectory.json", "w") as f:
            json.dump(
                {
                    "layer_wise_averages": self.layer_lambdas_avg,
                    "detailed_linear_lambdas": self.detailed_lambdas,
                },
                f,
                indent=4,
            )

        print("🎉 Pruned model and routing statistics saved successfully!")


# ==========================================
# 4. Execution Configuration
# ==========================================
if __name__ == "__main__":
    CONFIG = {
        "model": "./models/llava-1.5-7b-hf",
        "txt_data": "./data/text_only/text_256_3.jsonl",
        "vis_json": "./data/image_text/merged_vision_32_6.json",
        "vis_imgs": "./data/image_text",
        "save_to": "./llava-1.5-7b-cma-ablation-2",
        "stats_cache": "./cma_Log1p_LLaVA_1.5_stats_7b.pt",
    }

    total_start = time.time()

    pruner = LlavaCmaPruner(
        CONFIG["model"],
        sparsity=0.65,
    )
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
```[cite: 59]

---

#### 2. `cma_Log1p_llava_1.5_7b_hf_3.py` (Ablation: CFD + LRF, without TMM)

```python
"""
CMA_Log1P Pruning Algorithm - Ablation Variant 3 (+ Adaptive Gating / CFD + LRF)
Features:
1. Adapts to the layer hierarchy of LLaVA-1.5 and the Llava architecture.
2. Retains cross-modal feature decoupling, normalization, relative energy E, and variance contrast delta_sigma.
3. Removed: Cross-modal distribution divergence (JS Divergence) term.
4. Removed: Sparsity-aware temperature modulation valve (Temperature Valve T(s)).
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

    def get_cma_norms(self, name, sparsity, omega=1.0, tau_0=1.0, gamma=1):
        """Ablation Variant 3: Dynamic routing retaining E and delta_sigma without JS Div or temperature modulation."""
        s = self.act_stats[name]
        eps = 1e-8

        a_t = torch.sqrt(s["t_sq"] / s["t_cnt"]) if s["t_cnt"] > 0 else torch.zeros_like(s["t_sq"])
        a_v = torch.sqrt(s["v_sq"] / s["v_cnt"]) if s["v_cnt"] > 0 else torch.zeros_like(s["v_sq"])
        a_t, a_v = a_t.float(), a_v.float()

        # Logarithmic smoothing (Log1p)
        log_t = torch.log1p(a_t)
        log_v = torch.log1p(a_v)

        # Infinity-norm normalization
        norm_t = log_t / (torch.max(log_t) + eps)
        norm_v = log_v / (torch.max(log_v) + eps)

        # Energy term E_l
        energy_t = torch.sum(norm_t.pow(2))
        energy_v = torch.sum(norm_v.pow(2))
        E_l = torch.log((energy_v + eps) / (energy_t + eps))

        # Modality-specific variance contrast
        var_t = torch.var(norm_t)
        var_v = torch.var(norm_v)
        delta_sigma_l = (var_v - var_t) / (var_v + var_t + eps)

        # ---------------------------------------------------------
        # [Modification 1] Removed Jensen-Shannon divergence (JS Div)
        # ---------------------------------------------------------

        # [Modification 2] Routing logits G_l without JS divergence scaling
        G_l = E_l + omega * delta_sigma_l

        # ---------------------------------------------------------
        # [Modification 3] Removed sparsity-aware temperature valve T(s)
        # ---------------------------------------------------------

        # [Modification 4] Final adaptive balancing factor lambda_l (standard sigmoid mapping)
        lambda_l = 1.0 / (1.0 + torch.exp(-G_l))

        # Cross-modal activation fusion
        act_total = lambda_l * norm_v + (1.0 - lambda_l) * norm_t

        return act_total, lambda_l.item()


# ==========================================
# 3. Pruning Execution Engine
# ==========================================
class LlavaCmaPruner:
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

        self.detailed_lambdas = {}
        self.layer_lambdas_avg = []

    def load_model(self):
        print(f"📦 Loading LLaVA-1.5-7B from: {self.model_path}")
        self.processor = AutoProcessor.from_pretrained(self.model_path)
        self.model = LlavaForConditionalGeneration.from_pretrained(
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
            prompt = f"USER: {text}\nASSISTANT:"
            inputs = self.processor(text=prompt, return_tensors="pt").to(self.device)
            with torch.no_grad():
                self.model(**inputs)

        self.profiler.current_mode = "vis"
        for s in tqdm(v_samples, desc="Processing Vision"):
            prompt = f"USER: <image>\n{s['text']}\nASSISTANT:"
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
        print(
            f"✂️ Executing IT-CMG (Ablation Var 3: Gating Only) pruning (Sparsity={self.sparsity})..."
        )
        layers = self.profiler._get_model_layers()

        self.detailed_lambdas = {}
        self.layer_lambdas_avg = []
        attn_lambdas = []
        mlp_lambdas = []

        for i, layer in tqdm(enumerate(layers), total=len(layers), desc="Pruning Layers"):
            layer_lambdas = []
            for n, m in layer.named_modules():
                if isinstance(m, nn.Linear):
                    name = f"layer_{i}_{n}"
                    if name in self.profiler.act_stats:
                        a_cma, dyn_lambda = self.profiler.get_cma_norms(
                            name=name,
                            sparsity=self.sparsity,
                            omega=self.omega,
                            tau_0=self.tau_0,
                            gamma=self.gamma,
                        )
                        a_cma = a_cma.to(m.weight.device)

                        self.detailed_lambdas[name] = float(dyn_lambda)
                        layer_lambdas.append(dyn_lambda)

                        if any(x in n for x in ["q_proj", "k_proj", "v_proj", "o_proj"]):
                            attn_lambdas.append(dyn_lambda)
                        elif any(x in n for x in ["gate_proj", "up_proj", "down_proj"]):
                            mlp_lambdas.append(dyn_lambda)

                        s_score = torch.abs(m.weight.data) * a_cma.unsqueeze(0)

                        k = int(self.sparsity * s_score.shape[-1])
                        if k > 0:
                            thresholds = torch.sort(s_score, dim=-1)[0][:, k].unsqueeze(-1)
                            mask = (s_score >= thresholds).to(m.weight.dtype)
                            m.weight.data.mul_(mask)

            if layer_lambdas:
                self.layer_lambdas_avg.append(float(np.mean(layer_lambdas)))

        print("\n📊 ==================== IT-CMG Dynamic Routing Summary Report ====================")
        if self.layer_lambdas_avg:
            print(
                f"📈 Global Mean Visual Tendency (Global Mean Lambda): {np.mean(self.layer_lambdas_avg):.4f}"
            )
            if attn_lambdas:
                print(f"🧩 Attention Modules Mean Lambda (Attn Blocks): {np.mean(attn_lambdas):.4f}")
            if mlp_lambdas:
                print(f"🧬 MLP Modules Mean Lambda (MLP Blocks): {np.mean(mlp_lambdas):.4f}")
            print("-" * 80)
            mid_idx = len(self.layer_lambdas_avg) // 2
            print(
                f"  - Shallow Layers (Layers 0-{mid_idx - 1}) Mean Lambda: {np.mean(self.layer_lambdas_avg[:mid_idx]):.4f}"
            )
            print(
                f"  - Deep Layers (Layers {mid_idx}-{len(self.layer_lambdas_avg) - 1}) Mean Lambda: {np.mean(self.layer_lambdas_avg[mid_idx:]):.4f}"
            )
        print("==================================================================================\n")

    def save(self, path):
        print(f"💾 Saving pruned model to: {path}")
        save_dir = Path(path)
        save_dir.mkdir(parents=True, exist_ok=True)

        self.model.save_pretrained(path, safe_serialization=True)
        self.processor.save_pretrained(path)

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
                "{% if message['role'] == 'user' %}\n{% else %} {% endif %}"
                "{% endfor %}"
                "{% if add_generation_prompt %}ASSISTANT: {% endif %}"
            )
            with open(tokenizer_config_path, "w", encoding="utf-8") as f:
                json.dump(config_data, f, indent=4)

        tokenizer_json_path = os.path.join(path, "tokenizer.json")
        if os.path.exists(tokenizer_json_path):
            os.remove(tokenizer_json_path)

        with open(save_dir / "cma_config.json", "w") as f:
            json.dump(
                {
                    "sparsity": self.sparsity,
                    "gating_mode": "Ablation Var 3 (Adaptive Gating Only, No JS Div, No Temp)",
                    "omega": self.omega,
                },
                f,
                indent=4,
            )

        with open(save_dir / "cma_lambda_trajectory.json", "w") as f:
            json.dump(
                {
                    "layer_wise_averages": self.layer_lambdas_avg,
                    "detailed_linear_lambdas": self.detailed_lambdas,
                },
                f,
                indent=4,
            )

        print("🎉 Pruned model and adaptive routing statistics saved successfully!")


# ==========================================
# 4. Execution Configuration
# ==========================================
if __name__ == "__main__":
    CONFIG = {
        "model": "./models/llava-1.5-7b-hf",
        "txt_data": "./data/text_only/text_256_3.jsonl",
        "vis_json": "./data/image_text/merged_vision_32_6.json",
        "vis_imgs": "./data/image_text",
        "save_to": "./llava-1.5-7b-cma-ablation-3",
        "stats_cache": "./cma_Log1p_LLaVA_1.5_stats_7b.pt",
    }

    total_start = time.time()

    pruner = LlavaCmaPruner(
        CONFIG["model"],
        sparsity=0.50,
        omega=1.0,
        tau_0=1.0,
        gamma=1.0,
    )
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
```[cite: 60]

---

#### 3. `cma_Log1p_llava_1.5_7b_hf_Ada_2.py` (Full Method: CFD + LRF + TMM)

```python
"""
CMA_Log1P Pruning Algorithm - Tailored for LLaVA-1.5-7B-HF (Full CFD + LRF + TMM)
Features:
1. Adapts to the layer hierarchy of LLaVA-1.5 and the Llava architecture.
2. Automatically switches to Vicuna's USER/ASSISTANT prompt template for multimodal calibration.
3. Supports full dataset loading (num=None) and complete activation statistics caching.
4. Automatically injects a Vicuna-aligned Chat Template upon saving to eliminate compatibility issues.
5. Pure Information-Theoretic Cross-Modal Gating (IT-CMG) dynamic adaptive balancing factor without boundary constraints.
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

    def get_cma_norms(self, name, sparsity, omega=1.0, tau_0=1.0, gamma=1):
        """Pure Information-Theoretic Cross-Modal Gating (IT-CMG) dynamic adaptive mechanism."""
        s = self.act_stats[name]
        eps = 1e-8

        a_t = torch.sqrt(s["t_sq"] / s["t_cnt"]) if s["t_cnt"] > 0 else torch.zeros_like(s["t_sq"])
        a_v = torch.sqrt(s["v_sq"] / s["v_cnt"]) if s["v_cnt"] > 0 else torch.zeros_like(s["v_sq"])
        a_t, a_v = a_t.float(), a_v.float()

        # Logarithmic smoothing (Log1p)
        log_t = torch.log1p(a_t)
        log_v = torch.log1p(a_v)

        # Infinity-norm normalization
        norm_t = log_t / (torch.max(log_t) + eps)
        norm_v = log_v / (torch.max(log_v) + eps)

        # Probability space distribution
        p_t = norm_t / (torch.sum(norm_t) + eps)
        p_v = norm_v / (torch.sum(norm_v) + eps)

        # Energy term E_l
        energy_t = torch.sum(norm_t.pow(2))
        energy_v = torch.sum(norm_v.pow(2))
        E_l = torch.log((energy_v + eps) / (energy_t + eps))

        # Modality-specific variance contrast
        var_t = torch.var(norm_t)
        var_v = torch.var(norm_v)
        delta_sigma_l = (var_v - var_t) / (var_v + var_t + eps)

        # Jensen-Shannon divergence (JS Div)
        M = 0.5 * (p_v + p_t)
        kl_v = torch.sum(p_v * torch.log((p_v + eps) / (M + eps)))
        kl_t = torch.sum(p_t * torch.log((p_t + eps) / (M + eps)))
        js_div = 0.5 * kl_v + 0.5 * kl_t

        # Unconstrained routing logits G_l
        G_l = E_l + omega * delta_sigma_l * js_div

        # Sparsity-aware temperature modulation
        tau = tau_0 * ((1.0 - sparsity) ** gamma)
        tau = max(tau, 1e-4)

        # Final adaptive balancing factor lambda_l
        lambda_l = 1.0 / (1.0 + torch.exp(-G_l / tau))

        # Cross-modal activation fusion
        act_total = lambda_l * norm_v + (1.0 - lambda_l) * norm_t

        return act_total, lambda_l.item()


# ==========================================
# 3. Pruning Execution Engine
# ==========================================
class LlavaCmaPruner:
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

        self.detailed_lambdas = {}
        self.layer_lambdas_avg = []

    def load_model(self):
        print(f"📦 Loading LLaVA-1.5-7B from: {self.model_path}")
        self.processor = AutoProcessor.from_pretrained(self.model_path)
        # Use LlavaForConditionalGeneration for LLaVA-1.5
        self.model = LlavaForConditionalGeneration.from_pretrained(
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
            # Adapt to Vicuna-v1 prompt template (without [INST])
            prompt = f"USER: {text}\nASSISTANT:"
            inputs = self.processor(text=prompt, return_tensors="pt").to(self.device)
            with torch.no_grad():
                self.model(**inputs)

        self.profiler.current_mode = "vis"
        for s in tqdm(v_samples, desc="Processing Vision"):
            # Adapt to Vicuna-v1 multimodal prompt template
            prompt = f"USER: <image>\n{s['text']}\nASSISTANT:"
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
        print(f"✂️ Executing pure IT-CMG adaptive pruning (Sparsity={self.sparsity})...")
        layers = self.profiler._get_model_layers()

        self.detailed_lambdas = {}
        self.layer_lambdas_avg = []
        attn_lambdas = []
        mlp_lambdas = []

        for i, layer in tqdm(enumerate(layers), total=len(layers), desc="Pruning Layers"):
            layer_lambdas = []
            for n, m in layer.named_modules():
                if isinstance(m, nn.Linear):
                    name = f"layer_{i}_{n}"
                    if name in self.profiler.act_stats:
                        a_cma, dyn_lambda = self.profiler.get_cma_norms(
                            name=name,
                            sparsity=self.sparsity,
                            omega=self.omega,
                            tau_0=self.tau_0,
                            gamma=self.gamma,
                        )
                        a_cma = a_cma.to(m.weight.device)

                        self.detailed_lambdas[name] = float(dyn_lambda)
                        layer_lambdas.append(dyn_lambda)

                        if any(x in n for x in ["q_proj", "k_proj", "v_proj", "o_proj"]):
                            attn_lambdas.append(dyn_lambda)
                        elif any(x in n for x in ["gate_proj", "up_proj", "down_proj"]):
                            mlp_lambdas.append(dyn_lambda)

                        s_score = torch.abs(m.weight.data) * a_cma.unsqueeze(0)

                        k = int(self.sparsity * s_score.shape[-1])
                        if k > 0:
                            thresholds = torch.sort(s_score, dim=-1)[0][:, k].unsqueeze(-1)
                            mask = (s_score >= thresholds).to(m.weight.dtype)
                            m.weight.data.mul_(mask)

            if layer_lambdas:
                self.layer_lambdas_avg.append(float(np.mean(layer_lambdas)))

        print("\n📊 ==================== IT-CMG Dynamic Routing Summary Report ====================")
        if self.layer_lambdas_avg:
            print(
                f"📈 Global Mean Visual Tendency (Global Mean Lambda): {np.mean(self.layer_lambdas_avg):.4f}"
            )
            if attn_lambdas:
                print(f"🧩 Attention Modules Mean Lambda (Attn Blocks): {np.mean(attn_lambdas):.4f}")
            if mlp_lambdas:
                print(f"🧬 MLP Modules Mean Lambda (MLP Blocks): {np.mean(mlp_lambdas):.4f}")
            print("-" * 80)
            mid_idx = len(self.layer_lambdas_avg) // 2
            print(
                f"  - Shallow Layers (Layers 0-{mid_idx - 1}) Mean Lambda: {np.mean(self.layer_lambdas_avg[:mid_idx]):.4f}"
            )
            print(
                f"  - Deep Layers (Layers {mid_idx}-{len(self.layer_lambdas_avg) - 1}) Mean Lambda: {np.mean(self.layer_lambdas_avg[mid_idx:]):.4f}"
            )
        print("==================================================================================\n")

    def save(self, path):
        print(f"💾 Saving pruned model to: {path}")
        save_dir = Path(path)
        save_dir.mkdir(parents=True, exist_ok=True)

        self.model.save_pretrained(path, safe_serialization=True)
        self.processor.save_pretrained(path)

        tokenizer_config_path = os.path.join(path, "tokenizer_config.json")
        if os.path.exists(tokenizer_config_path):
            with open(tokenizer_config_path, "r", encoding="utf-8") as f:
                config_data = json.load(f)
            config_data["use_fast"] = False
            # Inject Chat Template aligned with LLaVA-1.5 (Vicuna)
            config_data["chat_template"] = (
                "{% for message in messages %}"
                "{% if message['role'] == 'user' %}USER: {% else %}ASSISTANT: {% endif %}"
                "{% for item in message['content'] %}"
                "{% if item['type'] == 'text' %}{{ item['text'] }}"
                "{% elif item['type'] == 'image' %}<image>\n{% endif %}"
                "{% endfor %}"
                "{% if message['role'] == 'user' %}\n{% else %} {% endif %}"
                "{% endfor %}"
                "{% if add_generation_prompt %}ASSISTANT: {% endif %}"
            )
            with open(tokenizer_config_path, "w", encoding="utf-8") as f:
                json.dump(config_data, f, indent=4)

        tokenizer_json_path = os.path.join(path, "tokenizer.json")
        if os.path.exists(tokenizer_json_path):
            os.remove(tokenizer_json_path)

        with open(save_dir / "cma_config.json", "w") as f:
            json.dump(
                {
                    "sparsity": self.sparsity,
                    "gating_mode": "Pure Information-Theoretic Adaptive",
                    "omega": self.omega,
                    "tau_0": self.tau_0,
                    "gamma": self.gamma,
                },
                f,
                indent=4,
            )

        with open(save_dir / "cma_lambda_trajectory.json", "w") as f:
            json.dump(
                {
                    "layer_wise_averages": self.layer_lambdas_avg,
                    "detailed_linear_lambdas": self.detailed_lambdas,
                },
                f,
                indent=4,
            )

        print("🎉 Pruned model and adaptive routing statistics saved successfully!")


# ==========================================
# 4. Execution Configuration
# ==========================================
if __name__ == "__main__":
    CONFIG = {
        "model": "./models/llava-1.5-7b-hf",
        "txt_data": "./data/text_only/text_256_3.jsonl",
        "vis_json": "./data/image_text/merged_vision_32_6.json",
        "vis_imgs": "./data/image_text",
        "save_to": "./llava-1.5-7b-cma-65",
        "stats_cache": "./cma_Log1p_LLaVA_1.5_stats_7b.pt",
    }

    total_start = time.time()

    # Initialize with pure IT-CMG hyperparameters: omega=1.0, tau_0=1.0
    pruner = LlavaCmaPruner(
        CONFIG["model"],
        sparsity=0.65,
        omega=1.0,
        tau_0=1.0,
        gamma=1.0,
    )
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
```[cite: 61]
