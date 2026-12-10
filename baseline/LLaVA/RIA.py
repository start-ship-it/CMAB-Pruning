"""
原版 RIA 权重重要性剪枝 (Baseline) - 适配 LLaVA-1.5-7B-HF
将图文数据视为整体计算全局 RMS 激活，无对数平滑，无模态平衡因子
包含：全流程精确时间统计、激活缓存机制、Flash-Attention 2、全量数据加载、动态层级适配、lmms-eval评测补丁
"""

import time
import os
import torch
import torch.nn as nn
from transformers import LlavaForConditionalGeneration, AutoProcessor
from PIL import Image
import numpy as np
from tqdm import tqdm
import json
from pathlib import Path
import gc

# ==========================================
# 1. 跨模态校准集构建 (支持加载全量数据)
# ==========================================
class MultimodalCalibration:
    @staticmethod
    def get_text_samples(jsonl_path, num_samples=None):
        """读取 .jsonl 格式的混合文本校准集"""
        print(f"📚 正在从本地磁盘加载 JSONL 格式文本集: {jsonl_path}")
        texts = []
        
        try:
            with open(jsonl_path, 'r', encoding='utf-8') as f:
                for line in f:
                    if num_samples is not None and len(texts) >= num_samples: 
                        break
                    try:
                        data = json.loads(line.strip())
                        # 智能提取不同格式的文本内容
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
        return texts

    @staticmethod
    def get_vision_samples(json_path, image_folder, num_samples=None):
        """读取视觉指令微调格式的校准集"""
        print(f"🖼️ 正在从本地磁盘加载 JSON 格式视觉集: {json_path}")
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
            except:
                continue
        return samples

# ==========================================
# 2. RIA 核心：全局激活收集器 (适配 LLaVA 层级)
# ==========================================
class RIAProfiler:
    def __init__(self, model):
        self.model = model
        self.hooks = []
        self.act_stats = {} 
        self.current_mode = None

    def _get_model_layers(self):
        """🌟 动态定位 LLaVA 的 Transformer 语言模型层"""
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
            
        raise AttributeError("无法定位 Transformer 层，请检查模型架构。")

    def register_hooks(self):
        self.remove_hooks()
        def make_hook(name):
            def hook(module, input, output):
                x = input[0].detach()
                dim = x.shape[-1]
                x_flat = x.view(-1, dim) 
                
                # 双精度累加，防止计算大分辨率图片 Token 时舍入溢出
                sq_sum = torch.sum(x_flat.pow(2), dim=0).cpu().double()
                count = x_flat.shape[0]

                if name not in self.act_stats:
                    self.act_stats[name] = {
                        't_sq': torch.zeros(dim, dtype=torch.float64), 't_cnt': 0,
                        'v_sq': torch.zeros(dim, dtype=torch.float64), 'v_cnt': 0
                    }
                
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
                    full_name = f"layer_{i}_{n}"
                    self.hooks.append(m.register_forward_hook(make_hook(full_name)))

    def remove_hooks(self):
        for h in self.hooks: h.remove()
        self.hooks = []

    def get_ria_norms(self, name): 
        s = self.act_stats[name]
        
        # 原版 RIA 核心逻辑：直接将图文样本混作一团，计算全局大一统的 RMS (均方根)
        total_sq = s['t_sq'] + s['v_sq']
        total_cnt = s['t_cnt'] + s['v_cnt']
        
        a_total = torch.sqrt(total_sq / total_cnt) if total_cnt > 0 else torch.zeros_like(total_sq)
        
        return a_total.float()

# ==========================================
# 3. 剪枝执行引擎 (RIA Baseline Engine)
# ==========================================
class LlavaRiaPruner:
    def __init__(self, model_path, sparsity=0.5):
        self.model_path = model_path
        self.sparsity = sparsity
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.processor = None
        self.profiler = None
        
    def load_model(self):
        print(f"📦 正在载入 LLaVA-1.5-7B: {self.model_path}")
        self.processor = AutoProcessor.from_pretrained(self.model_path)
        self.model = LlavaForConditionalGeneration.from_pretrained(
            self.model_path, 
            torch_dtype=torch.bfloat16, 
            device_map="auto", 
            attn_implementation="flash_attention_2",  # 强力开启 FlashAttention-2 内存优化
            low_cpu_mem_usage=True
        ).eval()

    def run_calibration(self, txt_p, vis_j, vis_i, num=None):
        t_samples = MultimodalCalibration.get_text_samples(txt_p, num)
        v_samples = MultimodalCalibration.get_vision_samples(vis_j, vis_i, num)
        
        self.profiler = RIAProfiler(self.model)
        self.profiler.register_hooks()
        
        # 1. 文本模态前向反馈统计 (🌟 适配 LLaVA 格式)
        self.profiler.current_mode = 'txt'
        for text in tqdm(t_samples, desc="Processing Text"):
            prompt = f"USER: {text}\nASSISTANT:"
            inputs = self.processor(text=prompt, return_tensors="pt").to(self.device)
            with torch.no_grad(): 
                self.model(**inputs)
                
        # 2. 视觉模态前向反馈统计 (🌟 适配 LLaVA 格式)
        self.profiler.current_mode = 'vis'
        for s in tqdm(v_samples, desc="Processing Vision"):
            prompt = f"USER: <image>\n{s['text']}\nASSISTANT:"
            inputs = self.processor(text=prompt, images=s['image'], return_tensors="pt").to(self.device)
            with torch.no_grad(): 
                self.model(**inputs)
            del inputs; gc.collect(); torch.cuda.empty_cache()

        self.profiler.remove_hooks()

    # --- 缓存机制 ---
    def save_calibration_stats(self, save_path):
        print(f"💾 正在保存激活统计量到: {save_path}")
        torch.save(self.profiler.act_stats, save_path)
        print("✅ 激活统计量缓存保存成功！")

    def load_calibration_stats(self, load_path):
        print(f"🔄 正在从 {load_path} 加载激活统计量缓存...")
        if self.profiler is None:
            self.profiler = RIAProfiler(self.model)
        self.profiler.act_stats = torch.load(load_path, map_location="cpu", weights_only=False)
        print("✅ 激活缓存加载完成！")
    # -----------------------

    def execute_pruning(self):
        print(f"✂️ 执行原版 RIA 剪枝 (Sparsity={self.sparsity})...")
        layers = self.profiler._get_model_layers()
        for i, layer in tqdm(enumerate(layers), total=len(layers), desc="RIA Pruning"):
            for n, m in layer.named_modules():
                if isinstance(m, nn.Linear):
                    name = f"layer_{i}_{n}"
                    if name in self.profiler.act_stats:
                        # 获取原版 RIA 范数
                        a_ria = self.profiler.get_ria_norms(name).to(m.weight.device)
                        
                        # RIA 重要性评估：|W| * A
                        s_score = torch.abs(m.weight.data) * a_ria.unsqueeze(0)
                        
                        k = int(self.sparsity * s_score.shape[-1])
                        if k > 0:
                            thresholds = torch.sort(s_score, dim=-1)[0][:, k].unsqueeze(-1)
                            mask = (s_score >= thresholds).to(m.weight.dtype)
                            m.weight.data.mul_(mask)

    def save(self, path):
        print(f"💾 保存 Baseline 至: {path}")
        self.model.save_pretrained(path, safe_serialization=True)
        self.processor.save_pretrained(path)
        
        # 🌟 自动注入对齐 LLaVA 的 Chat Template，无缝对接 lmms-eval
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

        with open(Path(path)/"ria_config.json", "w") as f:
            json.dump({"sparsity": self.sparsity, "method": "Original_RIA"}, f)

# ==========================================
# 4. 运行配置与时间统计
# ==========================================
if __name__ == "__main__":
    CONFIG = {
        # 🌟 统一为 LLaVA 本地路径
        "model": "/root/autodl-tmp/llava-hf/llava-1.5-7b-hf",
        "txt_data": "/root/autodl-tmp/CMA-Pruning/data/text_only/text_256_3.jsonl",
        "vis_json": "/root/autodl-tmp/CMA-Pruning/data/image_text/merged_vision_32_6.json",
        "vis_imgs": "/root/autodl-tmp/CMA-Pruning/data/image_text",
        
        "save_to": "./llava-1.5-7b-RIA-FULL-50",
        
        # 🌟 独立缓存文件名，反映全量数据
        "stats_cache": "./ria_LLaVA_1.5_stats_FULL_7B.pt" 
    }

    print("==================================================")
    print("🚀 开始执行原版 RIA 剪枝流程 (Baseline) - 适配 LLaVA-1.5-7B")
    print("==================================================")
    
    total_start_time = time.time()

    # 1. 初始化与模型加载
    t0 = time.time()
    pruner = LlavaRiaPruner(CONFIG["model"], sparsity=0.70)
    pruner.load_model()
    t_load = time.time() - t0
    print(f"\n⏱️ [阶段 1] 模型加载耗时: {t_load:.2f} 秒\n")

    # 2. 运行校准与特征提取 (结合缓存逻辑)
    t0 = time.time()
    if not Path(CONFIG["stats_cache"]).exists():
        print("▶️ 未找到缓存，执行全量多模态校准...")
        pruner.run_calibration(CONFIG["txt_data"], CONFIG["vis_json"], CONFIG["vis_imgs"], num=None)
        pruner.save_calibration_stats(CONFIG["stats_cache"])
    else:
        print("▶️ 发现缓存，跳过耗时的前向传播...")
        pruner.load_calibration_stats(CONFIG["stats_cache"])
    t_calib = time.time() - t0
    print(f"\n⏱️ [阶段 2] 校准集推理与特征提取耗时: {t_calib:.2f} 秒\n")

    # 3. 执行核心剪枝逻辑
    t0 = time.time()
    pruner.execute_pruning()
    t_prune = time.time() - t0
    print(f"\n⏱️ [阶段 3] 原版 RIA 剪枝执行耗时: {t_prune:.2f} 秒\n")

    # 4. 保存模型
    t0 = time.time()
    pruner.save(CONFIG["save_to"])
    t_save = time.time() - t0
    print(f"\n⏱️ [阶段 4] 模型与配置保存耗时: {t_save:.2f} 秒\n")

    # 5. 总结
    total_time = time.time() - total_start_time
    print("==================================================")
    print("🎉 RIA Baseline 流程全部完成！")
    print(f"📊 时间统计汇总:")
    print(f"   - 模型加载: {t_load:.2f} s")
    print(f"   - 数据获取(含前向缓存): {t_calib:.2f} s")
    print(f"   - 核心剪枝: {t_prune:.2f} s")
    print(f"   - 模型保存: {t_save:.2f} s")
    print(f"   👉 整体总耗时: {total_time:.2f} s ({total_time/60:.2f} min)")
    print("==================================================")