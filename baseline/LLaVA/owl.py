"""
跨模态激活权重重要性剪枝 - 基线对比：OWL (适配 LLaVA-v1.6-Mistral-7B-hf)
升级：支持三种稀疏度分配策略 (硬截断 vs 静态注水平衡 vs 动态递进补偿)，精确核算真实全局稀疏度
特性：包含动态层级提取、Flash-Attention 2 加速、多模态分离评估、自动兼容性修复补丁
"""

import torch
import torch.nn as nn
# 🌟 修改 1：替换为适配 LLaVA-1.6 的 LlavaNextForConditionalGeneration
from transformers import LlavaNextForConditionalGeneration, AutoProcessor
from PIL import Image
import numpy as np
from tqdm import tqdm
import json
from pathlib import Path
import time
import os

# ==========================================
# 1. 跨模态校准集构建
# ==========================================
class MultimodalCalibration:
    @staticmethod
    def get_text_samples(jsonl_path, num_samples=None):
        print(f"📚 正在从本地磁盘加载 JSONL 格式文本集: {jsonl_path}")
        texts = []
        try:
            with open(jsonl_path, 'r', encoding='utf-8') as f:
                for line in f:
                    if num_samples is not None and len(texts) >= num_samples: break
                    try:
                        data = json.loads(line.strip())
                        content = data.get('text', '') or "\n".join([f"{c.get('from', 'user')}: {c.get('value', '')}" for c in data.get('conversations', [])])
                        content = content.strip()
                        if len(content) > 10: texts.append(content)
                    except: continue
        except Exception as e: print(f"❌ 文本读取失败: {e}")
        return texts

    @staticmethod
    def get_vision_samples(json_path, image_folder, num_samples=None):
        print(f"🖼️ 正在从本地加载混合图文指令集: {json_path}")
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        samples = []
        image_root = Path(image_folder)
        for item in data:
            if num_samples is not None and len(samples) >= num_samples: break
            img_full_path = image_root / item.get('image', '')
            if not img_full_path.exists(): continue
            prompt = "Describe this image in detail."
            if 'conversations' in item:
                for conv in item['conversations']:
                    if conv.get('from') == 'human':
                        prompt = conv.get('value', '').replace('<image>', '').strip()
                        break
            try:
                samples.append({"image": Image.open(img_full_path).convert("RGB"), "text": prompt})
            except: continue
        return samples

# ==========================================
# 2. 基础激活收集器 
# ==========================================
class OWLProfiler:
    def __init__(self, model):
        self.model = model
        self.hooks = []
        self.act_stats = {} 
        self.current_mode = None

    def _get_model_layers(self):
        """🌟 完美适配 LLaVA / LLaVA-NeXt 架构的层级定位"""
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
                x_flat = x.view(-1, x.shape[-1]) 
                sq_sum = torch.sum(x_flat.pow(2), dim=0).cpu().double()
                count = x_flat.shape[0]

                if name not in self.act_stats:
                    self.act_stats[name] = {'t_sq': torch.zeros_like(sq_sum), 't_cnt': 0, 'v_sq': torch.zeros_like(sq_sum), 'v_cnt': 0}
                
                if self.current_mode == 'txt':
                    self.act_stats[name]['t_sq'] += sq_sum
                    self.act_stats[name]['t_cnt'] += count
                else:
                    self.act_stats[name]['v_sq'] += sq_sum
                    self.act_stats[name]['v_cnt'] += count
            return hook

        layers = self._get_model_layers()
        for i, layer in enumerate(layers):
            for n, m in layer.named_modules():
                if isinstance(m, nn.Linear): 
                    self.hooks.append(m.register_forward_hook(make_hook(f"layer_{i}_{n}")))

    def remove_hooks(self):
        for h in self.hooks: h.remove()
        self.hooks = []

# ==========================================
# 3. OWL 剪枝执行引擎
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
        print(f"📦 正在载入 LLaVA-v1.6-Mistral-7B: {self.model_path} (启用 FlashAttention-2 ⚡)")
        self.processor = AutoProcessor.from_pretrained(self.model_path)
        # 🌟 修改 2：使用 LlavaNextForConditionalGeneration
        self.model = LlavaNextForConditionalGeneration.from_pretrained(
            self.model_path, 
            torch_dtype=torch.bfloat16, 
            device_map="auto", 
            attn_implementation="flash_attention_2",  # ⚡ Flash-Attention 2 加速
            low_cpu_mem_usage=True
        ).eval()

    def _get_model_layers(self):
        """复用同款层级定位逻辑"""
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

    def run_calibration(self, txt_p, vis_j, vis_i, num=None):
        t_samples = MultimodalCalibration.get_text_samples(txt_p, num)
        v_samples = MultimodalCalibration.get_vision_samples(vis_j, vis_i, num)
        
        self.profiler = OWLProfiler(self.model)
        self.profiler.register_hooks()
        
        # 文本校准 (🌟 修改 3：适配 Mistral 的 [INST] 格式)
        self.profiler.current_mode = 'txt'
        for text in tqdm(t_samples, desc="Processing Text"):
            prompt = f"[INST] {text} [/INST]"
            inputs = self.processor(text=prompt, return_tensors="pt").to(self.device)
            with torch.no_grad(): self.model(**inputs)
                
        # 视觉校准 (🌟 修改 4：适配 Mistral 的图文 [INST] 格式)
        self.profiler.current_mode = 'vis'
        for s in tqdm(v_samples, desc="Processing Vision"):
            prompt = f"[INST] <image>\n{s['text']} [/INST]"
            inputs = self.processor(text=prompt, images=s["image"], return_tensors="pt").to(self.device)
            with torch.no_grad(): self.model(**inputs)
            del inputs; torch.cuda.empty_cache()

        self.profiler.remove_hooks()

    def save_calibration_stats(self, save_path):
        torch.save(self.profiler.act_stats, save_path)

    def load_calibration_stats(self, load_path):
        if self.profiler is None: self.profiler = OWLProfiler(self.model)
        self.profiler.act_stats = torch.load(load_path, map_location="cpu", weights_only=False)

    # 🌟 核心多策略分配逻辑
    def execute_pruning(self, max_layer_sparsity=None, strategy="progressive_rebalance"):
        """
        strategy: 
          - "hard_cap": 方法一，直接硬截断 (会有稀疏度折损)。
          - "rebalance": 方法二，静态注水平衡，用固定的 max_layer_sparsity 作为上限。
          - "progressive_rebalance": 方法三，动态递进补偿，优先尝试 target+0.1 作为上限，不行再 +0.2，避免单层过量剪枝。
        """
        self.strategy_used = strategy
        if max_layer_sparsity is None:
            max_layer_sparsity = min(self.target_sparsity + 0.1, 0.99)
            
        print(f"\n🦉 开始执行跨模态 OWL-Pruning")
        print(f"  - 目标全局稀疏度 : {self.target_sparsity*100:.1f}%")
        print(f"  - 分配策略       : {strategy}")
        
        layers = self._get_model_layers()
        num_layers = len(layers)
        
        # --- 步骤 A: 计算 Outlier Ratio (OR) ---
        layer_outlier_ratios = {}
        for i, layer in enumerate(layers):
            layer_or_sum = 0.0
            linear_count = 0
            for n, m in layer.named_modules():
                if isinstance(m, nn.Linear):
                    s = self.profiler.act_stats[f"layer_{i}_{n}"]
                    a_t = torch.sqrt(s['t_sq'] / s['t_cnt']) if s['t_cnt'] > 0 else torch.zeros_like(s['t_sq'])
                    a_v = torch.sqrt(s['v_sq'] / s['v_cnt']) if s['v_cnt'] > 0 else torch.zeros_like(s['v_sq'])
                    a_total = a_t.float() + a_v.float()
                    
                    mean_val = torch.mean(a_total) + 1e-8
                    max_val = torch.max(a_total)
                    layer_or_sum += (max_val / mean_val).item()
                    linear_count += 1
            layer_outlier_ratios[i] = layer_or_sum / linear_count if linear_count > 0 else 1.0

        inv_ors = torch.tensor([1.0 / layer_outlier_ratios[i] for i in range(num_layers)])

        # --- 步骤 B: 稀疏度分配算法 ---
        layer_sparsities = []
        
        if strategy == "hard_cap":
            inv_ors_normalized = inv_ors / torch.sum(inv_ors)
            layer_sparsities = self.target_sparsity * (inv_ors_normalized * num_layers)
            layer_sparsities = torch.clamp(layer_sparsities, min=0.01, max=max_layer_sparsity).tolist()
            
        elif strategy == "rebalance":
            unallocated_layers = set(range(num_layers))
            allocated_sparsities = {}
            remaining_sparsity_sum = self.target_sparsity * num_layers
            
            while True:
                unallocated_weights_sum = sum(inv_ors[i].item() for i in unallocated_layers)
                if unallocated_weights_sum == 0: break
                temp_sparsities = {}
                for i in unallocated_layers:
                    temp_sparsities[i] = (inv_ors[i].item() / unallocated_weights_sum) * remaining_sparsity_sum
                exceeding_layers = [i for i, s in temp_sparsities.items() if s > max_layer_sparsity]
                if not exceeding_layers:
                    for i, s in temp_sparsities.items(): allocated_sparsities[i] = s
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
                print(f"  🔍 [Progressive] 尝试以上限 {current_cap*100:.1f}% (+{margin}) 进行动态平衡分配...")
                
                unallocated_layers = set(range(num_layers))
                temp_allocated = {}
                remaining_sparsity_sum = self.target_sparsity * num_layers
                success = True
                
                while True:
                    unallocated_weights_sum = sum(inv_ors[i].item() for i in unallocated_layers)
                    if unallocated_weights_sum == 0:
                        if remaining_sparsity_sum > 1e-4: success = False
                        break
                        
                    temp_sparsities = {}
                    for i in unallocated_layers:
                        temp_sparsities[i] = (inv_ors[i].item() / unallocated_weights_sum) * remaining_sparsity_sum
                        
                    exceeding_layers = [i for i, s in temp_sparsities.items() if s > current_cap]
                    
                    if not exceeding_layers:
                        for i, s in temp_sparsities.items(): temp_allocated[i] = s
                        break
                        
                    if len(exceeding_layers) == len(unallocated_layers):
                        success = False
                        break
                        
                    for i in exceeding_layers:
                        temp_allocated[i] = current_cap
                        remaining_sparsity_sum -= current_cap
                        unallocated_layers.remove(i)
                
                if success:
                    print(f"  ✅ [Progressive] 分配成功！在严格上限 {current_cap*100:.1f}% 下完美达成全局稀疏度。")
                    final_cap_used = current_cap
                    for i in range(num_layers): allocated_sparsities[i] = temp_allocated[i]
                    break
                else:
                    print(f"  ⚠️ [Progressive] 空间不足，放宽至下一级阈值...")
                    
            layer_sparsities = [max(0.01, allocated_sparsities[i]) for i in range(num_layers)]
            max_layer_sparsity = final_cap_used

        # --- 步骤 C: 打印分配监控 ---
        print("\n" + "="*50)
        print(f"📊 最终分配结果:")
        print("-" * 50)
        for i, (sparsity, or_val) in enumerate(zip(layer_sparsities, layer_outlier_ratios.values())):
            warning = " ⚠️ (触达当前上限)" if sparsity >= max_layer_sparsity - 1e-4 else "" 
            print(f"  Layer {i:02d} | 异常值比例: {or_val:7.2f} | 最终分配: {sparsity*100:5.2f}% {warning}")
        print("="*50 + "\n")

        # --- 步骤 D: 执行掩码截断与核算 ---
        print(f"✂️ 开始执行权重掩码截断...")
        total_params = 0
        total_pruned_params = 0
        
        for i, layer in enumerate(layers):
            current_layer_sparsity = layer_sparsities[i]
            
            for n, m in layer.named_modules():
                if isinstance(m, nn.Linear):
                    name = f"layer_{i}_{n}"
                    s = self.profiler.act_stats[name]
                    
                    a_t = torch.sqrt(s['t_sq'] / s['t_cnt']).float()
                    a_v = torch.sqrt(s['v_sq'] / s['v_cnt']).float()
                    a_total = (a_t + a_v).to(m.weight.device)
                    
                    s_score = torch.abs(m.weight.data) * a_total.unsqueeze(0)
                    
                    rows, cols = m.weight.shape
                    total_params += (rows * cols)
                    k = int((1.0 - current_layer_sparsity) * cols) 
                    total_pruned_params += (rows * (cols - k))
                    
                    if k == 0:
                        m.weight.data.zero_(); continue
                    if k == cols: 
                        continue
                    
                    thresholds = torch.sort(s_score, dim=-1)[0][:, -k].unsqueeze(-1)
                    mask = (s_score >= thresholds).to(m.weight.dtype)
                    m.weight.data.mul_(mask)

        # 🌟 计算真实全局稀疏度
        self.real_global_sparsity = total_pruned_params / total_params if total_params > 0 else 0.0
        
        print("\n" + "🚀"*20)
        print(f"🎯 [剪枝核算最终报告]")
        print(f"  设定目标全局稀疏度 : {self.target_sparsity * 100:.2f}%")
        print(f"  实际达成全局稀疏度 : {self.real_global_sparsity * 100:.2f}%")
        if strategy == "hard_cap":
            print("  (说明：由于使用了硬截断，实际稀疏度通常低于目标稀疏度)")
        elif strategy == "progressive_rebalance":
            print("  (说明：使用了动态递进补偿，既完美贴合目标值，又成功锁定了单层安全上限！)")
        print(f"  (共涉及参数: {total_params:,} | 实际被剪除: {total_pruned_params:,})")
        print("🚀"*20 + "\n")

    def save(self, path):
        print(f"💾 开始保存剪枝模型至: {path}")
        # 1. 基础权重和处理器保存
        self.model.save_pretrained(path, safe_serialization=True)
        self.processor.save_pretrained(path)

        # 2. 注入针对 LLaVA-1.6 的修复补丁（防止 LMMS-Eval 报错）
        tokenizer_config_path = os.path.join(path, 'tokenizer_config.json')
        if os.path.exists(tokenizer_config_path):
            with open(tokenizer_config_path, 'r', encoding='utf-8') as f:
                config_data = json.load(f)
            
            # 补丁 A: 永久禁用 Fast Tokenizer (解决 enum ModelWrapper 报错)
            config_data['use_fast'] = False
            
            # 补丁 B: 强制注入 LLaVA 1.6 Mistral 官方对话模板 (🌟 修改 5: 适配 [INST] 格式)
            config_data['chat_template'] = "{% for message in messages %}{% if message['role'] == 'user' %}[INST] {% else %}{% endif %}{% for item in message['content'] %}{% if item['type'] == 'text' %}{{ item['text'] }}{% elif item['type'] == 'image' %}<image>\n{% endif %}{% endfor %}{% if message['role'] == 'user' %} [/INST]{% else %}</s>{% endif %}{% endfor %}"
            
            with open(tokenizer_config_path, 'w', encoding='utf-8') as f:
                json.dump(config_data, f, indent=4)
            print("✅ 已自动注入 Mistral Chat Template 并禁用 Fast Tokenizer！")
            
        # 3. 清理隐患：彻底删除可能导致底层崩溃的 tokenizer.json
        tokenizer_json_path = os.path.join(path, 'tokenizer.json')
        if os.path.exists(tokenizer_json_path):
            os.remove(tokenizer_json_path)
            print("✅ 已清除容易引发兼容性问题的 tokenizer.json。")

        with open(Path(path)/"owl_config.json", "w") as f:
            json.dump({
                "method": "OWL", 
                "strategy": self.strategy_used,
                "target_global_sparsity": self.target_sparsity,
                "real_global_sparsity": self.real_global_sparsity
            }, f)
        print("🎉 模型保存及修复全部完成！可以直接用于 LMMS-Eval 评估。")

# ==========================================
# 4. 运行配置 (主函数)
# ==========================================
if __name__ == "__main__":
    CONFIG = {
        # 🌟 修改 6：切换为 LLaVA-1.6-Mistral 模型基座路径
        "model": "/root/autodl-tmp/llava-hf/llava-v1.6-mistral-7b-hf",
        "txt_data": "/root/autodl-tmp/CMA-Pruning/data/text_only/text_256_3.jsonl",
        "vis_json": "/root/autodl-tmp/CMA-Pruning/data/image_text/merged_vision_32_6.json",
        "vis_imgs": "/root/autodl-tmp/CMA-Pruning/data/image_text",
        
        # 🌟 修改 7：更新输出路径与独立缓存文件命名
        "save_to": "./llava-v1.6-mistral-7b-OWL-Progressive-50",  
        "stats_cache": "./owl_LLaVA_stats_v1.6_mistral_7b.pt" 
    }

    # 实例化 Pruner，设置总体 50% 稀疏度
    pruner = LlavaOwlPruner(CONFIG["model"], sparsity=0.50)
    pruner.load_model()
    
    if not Path(CONFIG["stats_cache"]).exists():
        pruner.run_calibration(CONFIG["txt_data"], CONFIG["vis_json"], CONFIG["vis_imgs"], num=None)
        pruner.save_calibration_stats(CONFIG["stats_cache"])
    else:
        pruner.load_calibration_stats(CONFIG["stats_cache"])
    
    # ==============================================================
    # 🌟 切换机制：
    # strategy = "hard_cap"                : 截断折损
    # strategy = "rebalance"               : 静态补偿 (根据指定 max_layer_sparsity)
    # strategy = "progressive_rebalance"   : 动态递进补偿 (强烈推荐！)
    # ==============================================================
    
    # 保持与您原本设定的静态补偿策略一致
    pruner.execute_pruning(max_layer_sparsity=0.6, strategy="rebalance")
    
    # 如果想切换成最先进的动态弹性分配，可以解开下面这行的注释：
    # pruner.execute_pruning(strategy="progressive_rebalance")
    
    pruner.save(CONFIG["save_to"])