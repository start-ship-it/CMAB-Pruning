"""
ECoFLaP + Wanda 跨模态剪枝 V6
升级项 (对齐 CMA V6)：
1. 更新校准集路径，支持 JSONL 文本与 JSON 视觉全量数据加载 (num=None)。
2. 修复 Qwen3-VL 视觉前向时的 Token 不匹配问题 (引入 apply_chat_template)。
3. 引入三种动态层级稀疏度分配策略 (hard_cap, rebalance, progressive_rebalance)。
4. 增加单层物理核算：精确统计并对比每层“目标分配稀疏度”与“真实达成稀疏度”。
"""

import torch
import torch.nn as nn
from transformers import AutoModelForImageTextToText, AutoProcessor
from PIL import Image
import numpy as np
from tqdm import tqdm
import json
from pathlib import Path
import time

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
                        
                        content = content.strip()
                        if len(content) > 10: 
                            texts.append(content)
                    except: continue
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
            if not img_path.exists(): continue

            prompt = "Describe this image."
            if 'conversations' in item:
                for conv in item['conversations']:
                    if conv.get('from') == 'human':
                        prompt = conv.get('value', '').replace('<image>', '').strip()
                        break
            try:
                img = Image.open(img_path).convert("RGB")
                samples.append({"image": img, "text": prompt})
            except: continue
                
        print(f"✅ 视觉加载完成，耗时: {time.time() - start_t:.2f}s | 总样本数: {len(samples)}")
        return samples

# ==========================================
# 2. Wanda 核心：激活收集器 (混合累加)
# ==========================================
class WandaProfiler:
    def __init__(self, model):
        self.model = model
        self.hooks = []
        # 记录激活平方和 (不区分模态，全部混叠累加)
        self.scaler_row = {} 

    def register_hooks(self):
        self.remove_hooks()
        def make_hook(name):
            def hook(module, input, output):
                x = input[0].detach()
                if len(x.shape) == 3:
                    x = x.reshape(-1, x.shape[-1])
                x = x.to(torch.float32)
                
                # 计算特征维度平方和
                sq_sum = torch.sum(x.pow(2), dim=0).cpu().double()
                
                if name not in self.scaler_row:
                    self.scaler_row[name] = torch.zeros_like(sq_sum)
                
                self.scaler_row[name] += sq_sum
            return hook

        for i, layer in enumerate(self.model.model.language_model.layers):
            for n, m in layer.named_modules():
                if isinstance(m, nn.Linear):
                    full_name = f"layer_{i}_{n}"
                    self.hooks.append(m.register_forward_hook(make_hook(full_name)))

    def remove_hooks(self):
        for h in self.hooks: h.remove()
        self.hooks = []

    def get_wanda_norm(self, name):
        # 提取 L2 范数：对平方和开根号
        l2_norm = torch.sqrt(self.scaler_row[name]).float()
        return l2_norm

# ==========================================
# 3. 剪枝执行引擎 (继承 V6 策略分配器)
# ==========================================
class Qwen3VL_ECoFLaP_Wanda_Pruner:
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
        print(f"📦 正在载入 Qwen3-VL: {self.model_path}")
        t = time.time()
        self.processor = AutoProcessor.from_pretrained(self.model_path, trust_remote_code=True)
        self.model = AutoModelForImageTextToText.from_pretrained(
            self.model_path, torch_dtype=torch.bfloat16, device_map="auto",
            trust_remote_code=True, attn_implementation="flash_attention_2"
        ).eval()
        print(f"⏱️ 模型载入完成！耗时: {time.time() - t:.2f}s")

    def run_calibration(self, txt_p, vis_j, vis_i, num=None):
        print("▶️ 开始进行混合模态前向校准 (全量模式)...")
        t_total = time.time()
        self.profiler = WandaProfiler(self.model)
        self.profiler.register_hooks()
        
        # 1. 文本模态
        t_samples = MultimodalCalibration.get_text_samples(txt_p, num)
        for text in tqdm(t_samples, desc="Wanda [Text Mode]"):
            msg = [{"role": "user", "content": text}]
            p = self.processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
            inputs = self.processor(text=[p], return_tensors="pt").to(self.device)
            with torch.no_grad(): self.model(**inputs)
                
        # 2. 视觉模态
        v_samples = MultimodalCalibration.get_vision_samples(vis_j, vis_i, num)
        for s in tqdm(v_samples, desc="Wanda [Vision Mode]"):
            msg = [{"role": "user", "content": [{"type":"image","image":s["image"]},{"type":"text","text":s["text"]}]}]
            p = self.processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
            inputs = self.processor(text=[p], images=[s["image"]], return_tensors="pt").to(self.device)
            with torch.no_grad(): self.model(**inputs)

        self.profiler.remove_hooks()
        print(f"⏱️ 全量校准前向耗时: {time.time() - t_total:.2f}s")

    def calculate_layer_sparsities(self, layer_importances, strategy="progressive_rebalance", max_cap=None):
        """完全对齐 ECoFLaP_CMA 的分配逻辑"""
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
        print(f"\n✂️ 开始执行 ECoFLaP + Wanda 剪枝 (Strategy: {strategy})...")
        self.strategy_used = strategy
        layers = self.model.model.language_model.layers
        layer_importances = []
        
        # 1. 粗粒度阶段：评估每一层的总体重要性
        for i, layer in enumerate(layers):
            layer_score_sum = 0.0
            for n, m in layer.named_modules():
                if isinstance(m, nn.Linear):
                    name = f"layer_{i}_{n}"
                    w_norm = self.profiler.get_wanda_norm(name).to(m.weight.device)
                    # 计算 Wanda 分数: |W| * ||X||_2
                    wanda_score = torch.abs(m.weight.data) * w_norm.unsqueeze(0)
                    layer_score_sum += wanda_score.sum().item()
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
        
        config_path = Path(path) / "pruning_config.json"
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump({
                "method": "ECoFLaP_Wanda_V6",
                "strategy": self.strategy_used,
                "target_sparsity": self.target_sparsity,
                "real_global_sparsity": self.real_global_sparsity,
                "layer_sparsities_details": self.layer_sparsities_record 
            }, f, indent=4) 
            
        print(f"✅ 剪枝配置已保存至: {config_path}")
        print(f"⏱️ 模型持久化保存耗时: {time.time() - t:.2f}s")

# ==========================================
# 4. 运行配置 (主函数)
# ==========================================
if __name__ == "__main__":
    CONFIG = {
        "model": "/root/autodl-tmp/Qwen/Qwen3-VL-8B-Instruct",
        "txt_data": "/root/autodl-tmp/CMA-Pruning/data/text_only/text_256_3.jsonl",
        "vis_json": "/root/autodl-tmp/CMA-Pruning/data/image_text/merged_vision_32_6.json",
        "vis_imgs": "/root/autodl-tmp/CMA-Pruning/data/image_text",
        "save_to": "./qwen3-vl-ecoflap-wanda-v6-50",
        "stats_cache": "./Ecoflap_wanda_multimodal_stats_T768_V192.pt",
        "target_sparsity": 0.50 
    }

    total_t = time.time()

    pruner = Qwen3VL_ECoFLaP_Wanda_Pruner(CONFIG["model"], target_sparsity=CONFIG["target_sparsity"])
    pruner.load_model()
    
    if not Path(CONFIG["stats_cache"]).exists():
        # 【全量前向】将 num 参数设置为 None
        pruner.run_calibration(CONFIG["txt_data"], CONFIG["vis_json"], CONFIG["vis_imgs"], num=None)
        torch.save(pruner.profiler.scaler_row, CONFIG["stats_cache"])
    else:
        print(f"🚀 发现缓存 {CONFIG['stats_cache']}，正在加载...")
        pruner.profiler = WandaProfiler(pruner.model)
        pruner.profiler.scaler_row = torch.load(CONFIG["stats_cache"], map_location="cpu", weights_only=False)
    
    # ==============================================================
    # 🌟 切换机制对齐 (可选项):
    # strategy = "hard_cap"                : 截断折损
    # strategy = "rebalance"               : 静态补偿
    # strategy = "progressive_rebalance"   : 动态递进补偿
    # ==============================================================
    pruner.execute_pruning(max_cap=0.7, strategy="rebalance")
    
    pruner.save(CONFIG["save_to"])
    
    print(f"\n🎉 跨模态全量剪枝任务圆满完成！总用时: {time.time() - total_t:.2f}s")