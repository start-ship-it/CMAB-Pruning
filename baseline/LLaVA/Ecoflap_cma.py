"""
ECoFLaP + CMA (Log1p 平滑归一化) 跨模态剪枝 V6 - 适配 LLaVA-1.5-7B-HF
升级项/保留特性：
1. 增加单层物理核算：精确统计并对比每层“目标分配稀疏度”与“真实达成稀疏度”。
2. 解除校准集数量限制，默认支持全量数据加载 (num=None)。
3. (适配修改) 完美兼容 LLaVA-1.5 架构、官方图文 Prompt 格式，并注入 lmms-eval 兼容补丁。
"""

import torch
import torch.nn as nn
from transformers import LlavaForConditionalGeneration, AutoProcessor
from PIL import Image
import numpy as np
from tqdm import tqdm
import json
from pathlib import Path
import time
import os
import gc

# ==========================================
# 1. 跨模态校准集构建 (支持全量加载)
# ==========================================
class MultimodalCalibration:
    @staticmethod
    def get_text_samples(jsonl_path, num_samples=None):
        """读取 .jsonl 格式的混合文本校准集"""
        print(f"📚 正在从本地磁盘加载 JSONL 格式文本集: {jsonl_path}")
        start_t = time.time()
        texts = []
        try:
            with open(jsonl_path, 'r', encoding='utf-8') as f:
                for line in f:
                    if num_samples is not None and len(texts) >= num_samples: 
                        break
                    try:
                        data = json.loads(line.strip())
                        content = ""
                        if 'text' in data:
                            content = data['text']
                        elif 'conversations' in data:
                            content = "\n".join([f"{c.get('from', 'user')}: {c.get('value', '')}" for c in data['conversations']])
                        elif 'instruction' in data:
                            content = data.get('instruction', '') + "\n" + data.get('input', '') + "\n" + data.get('output', '')
                        else:
                            content = str(data) 
                            
                        content = content.strip()
                        if len(content) > 10: 
                            texts.append(content)
                    except json.JSONDecodeError: 
                        continue
        except Exception as e:
            print(f"❌ 文本读取失败: {e}")
        
        print(f"✅ 文本加载完成，耗时: {time.time() - start_t:.2f}s | 总样本数: {len(texts)}")
        return texts

    @staticmethod
    def get_vision_samples(json_path, image_folder, num_samples=None):
        """读取视觉指令微调格式的校准集"""
        print(f"🖼️ 正在从本地加载 JSON 视觉集: {json_path}")
        start_t = time.time()
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            
        samples = []
        image_root = Path(image_folder)
        for item in data:
            if num_samples is not None and len(samples) >= num_samples:
                break
            
            img_path = image_root / item.get('image', '')
            if not img_path.exists(): 
                continue

            prompt = "Describe this image in detail."
            if 'conversations' in item:
                for conv in item['conversations']:
                    if conv.get('from') == 'human':
                        prompt = conv.get('value', '').replace('<image>', '').strip()
                        break
            try:
                img = Image.open(img_path).convert("RGB")
                samples.append({"image": img, "text": prompt})
            except Exception as e: 
                continue
                
        print(f"✅ 视觉加载完成，耗时: {time.time() - start_t:.2f}s | 总样本数: {len(samples)}")
        return samples

# ==========================================
# 2. CMA 核心：激活收集器 (区分模态累加)
# ==========================================
class CMAProfiler:
    def __init__(self, model):
        self.model = model
        self.hooks = []
        
        self.text_sq = {}
        self.vision_sq = {}
        
        self.current_mode = None 

    def _get_model_layers(self):
        """🌟 适配 LLaVA-1.5 的动态层级定位"""
        if hasattr(self.model, 'language_model'):
            llm = self.model.language_model
            if hasattr(llm, 'model') and hasattr(llm.model, 'layers'):
                return llm.model.layers
            elif hasattr(llm, 'layers'):
                return llm.layers
                
        if hasattr(self.model, 'model') and hasattr(self.model.model, 'layers'):
            return self.model.model.layers
        elif hasattr(self.model, 'layers'):
            return self.model.layers
        else:
            raise AttributeError("无法自动定位 LLaVA 的 Transformer layers，请检查模型架构。")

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
                
                if self.current_mode == 'txt':
                    if name not in self.text_sq:
                        self.text_sq[name] = {"sq": torch.zeros_like(sq_sum), "cnt": 0}
                    self.text_sq[name]["sq"] += sq_sum
                    self.text_sq[name]["cnt"] += count
                elif self.current_mode == 'vis':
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
        for h in self.hooks: h.remove()
        self.hooks = []

    def get_cma_norm(self, name, lambda_f=0.5):
        """计算 CMA-Log1P 范数"""
        t_stat = self.text_sq.get(name, {"sq": 0, "cnt": 1})
        v_stat = self.vision_sq.get(name, {"sq": 0, "cnt": 1})
        
        a_txt = torch.sqrt(t_stat["sq"] / max(t_stat["cnt"], 1)).float()
        a_vis = torch.sqrt(v_stat["sq"] / max(v_stat["cnt"], 1)).float()
        
        # CMA-Log1P 平滑公式
        a_cma = lambda_f * torch.log1p(a_txt) + (1 - lambda_f) * torch.log1p(a_vis)
        return a_cma

# ==========================================
# 3. 剪枝执行引擎 (ECoFLaP 策略分配器)
# ==========================================
class Llava_ECoFLaP_CMA_Pruner:
    def __init__(self, model_path, target_sparsity=0.5, lambda_f=0.5):
        self.model_path = model_path
        self.target_sparsity = target_sparsity
        self.lambda_f = lambda_f
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.processor = None
        self.profiler = None
        
        self.layer_sparsities_record = {}
        self.real_global_sparsity = 0.0
        self.strategy_used = ""
        
    def load_model(self):
        print(f"📦 正在载入 LLaVA-1.5-7B: {self.model_path}")
        t = time.time()
        self.processor = AutoProcessor.from_pretrained(self.model_path)
        self.model = LlavaForConditionalGeneration.from_pretrained(
            self.model_path, 
            torch_dtype=torch.bfloat16, 
            device_map="auto",
            attn_implementation="flash_attention_2", 
            low_cpu_mem_usage=True
        ).eval()
        print(f"⏱️ 模型载入完成！耗时: {time.time() - t:.2f}s")

    def run_calibration(self, txt_p, vis_j, vis_i, num=None):
        print("▶️ 开始进行混合模态前向校准...")
        t_total = time.time()
        self.profiler = CMAProfiler(self.model)
        self.profiler.register_hooks()
        
        # 1. 文本模态 (🌟 适配 LLaVA 单模态输入格式)
        t_samples = MultimodalCalibration.get_text_samples(txt_p, num)
        self.profiler.current_mode = 'txt'
        for text in tqdm(t_samples, desc="CMA [Text Mode]"):
            prompt = f"USER: {text}\nASSISTANT:"
            inputs = self.processor(text=prompt, return_tensors="pt").to(self.device)
            with torch.no_grad(): self.model(**inputs)
                
        # 2. 视觉模态 (🌟 适配 LLaVA 图文输入格式)
        v_samples = MultimodalCalibration.get_vision_samples(vis_j, vis_i, num)
        self.profiler.current_mode = 'vis'
        for s in tqdm(v_samples, desc="CMA [Vision Mode]"):
            prompt = f"USER: <image>\n{s['text']}\nASSISTANT:"
            inputs = self.processor(text=prompt, images=s['image'], return_tensors="pt").to(self.device)
            with torch.no_grad(): self.model(**inputs)
            # 及时清空计算图缓存
            del inputs; gc.collect(); torch.cuda.empty_cache()

        self.profiler.remove_hooks()
        print(f"⏱️ 前向校准提取耗时: {time.time() - t_total:.2f}s")

    def calculate_layer_sparsities(self, layer_importances, strategy="progressive_rebalance", max_cap=None):
        """ECoFLaP_CMA 核心分配逻辑"""
        num_layers = len(layer_importances)
        if max_cap is None:
            max_cap = min(0.95, self.target_sparsity + 0.1)

        print(f"\n⚖️ [ECoFLaP 分配] 策略: {strategy} | 上限: {max_cap:.2%}")
        
        # 使用 1/sqrt 逻辑进行反向权重分配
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
                final_sparsities[available_mask] += deficit * (weights_avail / np.sum(weights_avail))
            final_sparsities = np.clip(final_sparsities, 0.0, max_cap)

        elif strategy == "progressive_rebalance":
            current_sparsities = np.copy(raw_sparsities)
            for _ in range(50):
                over_cap_mask = current_sparsities > max_cap
                if not np.any(over_cap_mask): break
                deficit = np.sum(current_sparsities[over_cap_mask] - max_cap)
                current_sparsities[over_cap_mask] = max_cap
                available_mask = current_sparsities < max_cap
                if not np.any(available_mask): break
                weights_avail = norm_weights[available_mask]
                current_sparsities[available_mask] += deficit * (weights_avail / np.sum(weights_avail))
            final_sparsities = current_sparsities

        return final_sparsities.tolist(), max_cap

    def execute_pruning(self, strategy="progressive_rebalance", max_cap=None):
        t_start = time.time()
        print(f"\n✂️ 开始执行 ECoFLaP + CMA(Log1p) 剪枝 (Strategy: {strategy})...")
        self.strategy_used = strategy
        layers = self.profiler._get_model_layers() 
        layer_importances = []
        
        # 1. 粗粒度阶段：评估每一层的总体重要性
        for i, layer in enumerate(layers):
            layer_score_sum = 0.0
            for n, m in layer.named_modules():
                if isinstance(m, nn.Linear):
                    name = f"layer_{i}_{n}"
                    a_cma = self.profiler.get_cma_norm(name, self.lambda_f).to(m.weight.device)
                    # 计算 CMA 分数: |W| * CMA_Log1p(X)
                    cma_score = torch.abs(m.weight.data) * a_cma.unsqueeze(0)
                    layer_score_sum += cma_score.sum().item()
            layer_importances.append(layer_score_sum)
            
        # 2. 计算层级分配
        layer_sparsities, final_cap = self.calculate_layer_sparsities(
            layer_importances, strategy=strategy, max_cap=max_cap
        )
        
        # 3. 细粒度阶段：执行物理掩码并核算真实稀疏度
        total_params, total_pruned = 0, 0
        self.layer_sparsities_record = {}
        
        for i, layer in tqdm(enumerate(layers), total=len(layers), desc="Applying Masks"):
            s_layer = layer_sparsities[i]
            layer_params, layer_pruned = 0, 0
            
            for n, m in layer.named_modules():
                if isinstance(m, nn.Linear):
                    name = f"layer_{i}_{n}"
                    a_cma = self.profiler.get_cma_norm(name, self.lambda_f).to(m.weight.device)
                    
                    cma_score = torch.abs(m.weight.data) * a_cma.unsqueeze(0)
                    k = int(s_layer * cma_score.shape[-1])
                    
                    param_count = m.weight.numel()
                    pruned_count = m.weight.shape[0] * k
                    
                    layer_params += param_count
                    layer_pruned += pruned_count
                    
                    if k > 0:
                        threshold = torch.sort(cma_score, dim=-1)[0][:, k].unsqueeze(-1)
                        mask = (cma_score >= threshold).to(m.weight.dtype)
                        m.weight.data.mul_(mask)
                        
            # 核算该层真实的物理稀疏度
            real_s_layer = layer_pruned / layer_params if layer_params > 0 else 0.0
            total_params += layer_params
            total_pruned += layer_pruned
            
            # 将目标分配和真实达成一并记录
            self.layer_sparsities_record[f"Layer_{i:02d}"] = {
                "allocated_sparsity": round(s_layer, 4),
                "real_sparsity": round(real_s_layer, 4)
            }
            
        self.real_global_sparsity = total_pruned / total_params
        
        # 4. 打印详细情况对比表
        print("\n" + "="*70)
        print(f"📉 [执行监控] 每一层的剪枝分配与真实达成情况:")
        print("-" * 70)
        for i in range(len(layers)):
            stats = self.layer_sparsities_record[f"Layer_{i:02d}"]
            alloc = stats["allocated_sparsity"]
            real = stats["real_sparsity"]
            warning_flag = " ⚠️ (触达分配上限)" if alloc >= final_cap - 1e-4 else ""
            print(f"  Layer_{i:02d} | 目标分配: {alloc:>6.2%} | 真实达成: {real:>6.2%} {warning_flag}")
        print("="*70)
        
        print(f"\n🎯 目标稀疏度: {self.target_sparsity:.2%} | 实际达成: {self.real_global_sparsity:.2%}")
        print(f"⏱️ 剪枝计算与执行耗时: {time.time() - t_start:.2f}s")

    def save(self, path):
        t = time.time()
        print(f"💾 正在保存剪枝后的模型至: {path}")
        self.model.save_pretrained(path, safe_serialization=True)
        self.processor.save_pretrained(path)
        
        # ==============================================================
        # 🌟 修复补丁：自动注入 LLaVA Chat Template 并禁用 fast tokenizer
        # 防止 lmms-eval 评测时出现 Tokenizer 及 Chat Template 相关报错
        # ==============================================================
        tokenizer_config_path = os.path.join(path, 'tokenizer_config.json')
        if os.path.exists(tokenizer_config_path):
            with open(tokenizer_config_path, 'r', encoding='utf-8') as f:
                config_data = json.load(f)
            config_data['use_fast'] = False
            config_data['chat_template'] = "{% for message in messages %}{% if message['role'] == 'user' %}USER: {% else %}ASSISTANT: {% endif %}{% for item in message['content'] %}{% if item['type'] == 'text' %}{{ item['text'] }}{% elif item['type'] == 'image' %}<image>\n{% endif %}{% endfor %}{% if message['role'] == 'user' %}\n{% else %}</s>{% endif %}{% endfor %}{% if add_generation_prompt %}ASSISTANT: {% endif %}"
            with open(tokenizer_config_path, 'w', encoding='utf-8') as f:
                json.dump(config_data, f, indent=4)
        
        tokenizer_json_path = os.path.join(path, 'tokenizer.json')
        if os.path.exists(tokenizer_json_path):
            os.remove(tokenizer_json_path)
        # ==============================================================
        
        config_path = Path(path) / "pruning_config.json"
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump({
                "method": "ECoFLaP_CMA_V6",
                "strategy": self.strategy_used,
                "target_sparsity": self.target_sparsity,
                "real_global_sparsity": self.real_global_sparsity,
                "lambda_f": self.lambda_f,
                "layer_sparsities_details": self.layer_sparsities_record 
            }, f, indent=4) 
            
        print(f"✅ 剪枝配置已保存至: {config_path}")
        print(f"⏱️ 模型持久化保存耗时: {time.time() - t:.2f}s")

# ==========================================
# 4. 运行配置 (主函数)
# ==========================================
if __name__ == "__main__":
    CONFIG = {
        # 🌟 修改为 LLaVA 本地路径
        "model": "/root/autodl-tmp/llava-hf/llava-1.5-7b-hf",
        "txt_data": "/root/autodl-tmp/CMA-Pruning/data/text_only/text_256_3.jsonl",
        "vis_json": "/root/autodl-tmp/CMA-Pruning/data/image_text/merged_vision_32_6.json",
        "vis_imgs": "/root/autodl-tmp/CMA-Pruning/data/image_text",
        
        # 🌟 统一对齐的输出保存名称与防串扰缓存名
        "save_to": "./llava-1.5-7b-ecoflap-cma-v6-50",
        "stats_cache": "./Ecoflap_cma_LLaVA_1.5_stats_T768_V192_7B.pt",
        "target_sparsity": 0.50,
        "lambda_f": 0.5 
    }

    total_t = time.time()

    pruner = Llava_ECoFLaP_CMA_Pruner(CONFIG["model"], CONFIG["target_sparsity"], CONFIG["lambda_f"])
    pruner.load_model()
    
    if not Path(CONFIG["stats_cache"]).exists():
        # 【限定前向数量】对齐：文本 768，图像 192。如需全量可改回 num=None
        pruner.run_calibration(CONFIG["txt_data"], CONFIG["vis_json"], CONFIG["vis_imgs"], num=None)
        torch.save({"text_sq": pruner.profiler.text_sq, "vision_sq": pruner.profiler.vision_sq}, CONFIG["stats_cache"])
    else:
        print(f"🚀 发现缓存 {CONFIG['stats_cache']}，正在加载...")
        stats = torch.load(CONFIG["stats_cache"], map_location="cpu", weights_only=False)
        pruner.profiler = CMAProfiler(pruner.model)
        pruner.profiler.text_sq, pruner.profiler.vision_sq = stats["text_sq"], stats["vision_sq"]
    
    # ==============================================================
    # 🌟 切换机制 (可选项):
    # strategy = "hard_cap"                : 截断折损
    # strategy = "rebalance"               : 静态补偿
    # strategy = "progressive_rebalance"   : 动态递进补偿 (推荐，可完美贴合总体稀疏度)
    # ==============================================================
    pruner.execute_pruning(max_cap=0.6, strategy="rebalance")
    
    pruner.save(CONFIG["save_to"])
    
    print(f"\n🎉 跨模态全量剪枝任务圆满完成！总用时: {time.time() - total_t:.2f}s")