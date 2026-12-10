"""
纯幅值剪枝 (Magnitude Pruning) - Qwen2.5-VL-7B-Instruct (暴力替换 CMA 公式版)
特性：
1. 【加载全量数据】：前向校准时读取全部的文本和图文数据集。
2. 保留完整的 CMAProfiler 流程对齐实验环境。
3. 最终剪枝时，粗暴丢弃算出的激活值，将评分公式修改为：s_score = torch.abs(m.weight.data)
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
# 1. 跨模态校准集构建 (支持加载全量数据)
# ==========================================
class MultimodalCalibration:
    @staticmethod
    def get_text_samples(jsonl_path, num_samples=None):
        print(f"📚 正在从本地磁盘加载 JSONL 格式文本集: {jsonl_path}")
        texts = []
        try:
            with open(jsonl_path, 'r', encoding='utf-8') as f:
                for line in f:
                    # 如果传入 None，则不会触发 break，一律读取全量
                    if num_samples is not None and len(texts) >= num_samples: break
                    try:
                        data = json.loads(line.strip())
                        content = ""
                        if 'text' in data: content = data['text']
                        elif 'conversations' in data: content = "\n".join([f"{c.get('from', 'user')}: {c.get('value', '')}" for c in data['conversations']])
                        elif 'instruction' in data: content = data.get('instruction', '') + "\n" + data.get('input', '') + "\n" + data.get('output', '')
                        else: content = str(data)
                        content = content.strip()
                        if len(content) > 10: texts.append(content)
                    except json.JSONDecodeError: continue
        except Exception as e: print(f"❌ 文本读取失败: {e}")
        print(f"✅ 成功加载 {len(texts)} 条纯文本样本 (全量)。")
        return texts

    @staticmethod
    def get_vision_samples(json_path, image_folder, num_samples=None):
        print(f"🖼️ 正在从本地加载混合图文指令集: {json_path}")
        with open(json_path, 'r', encoding='utf-8') as f: data = json.load(f)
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
            except Exception: continue
        print(f"✅ 成功加载 {len(samples)} 条图文样本 (全量)。")
        return samples

# ==========================================
# 2. CMA 激活收集器 (保留用于环境对齐)
# ==========================================
class CMAProfiler:
    def __init__(self, model, lambda_f=0.5):
        self.model = model
        self.lambda_f = lambda_f
        self.hooks = []
        self.act_stats = {} 
        self.current_mode = None

    def _get_model_layers(self):
        """🌟 适配 Qwen2.5-VL 的层级定位"""
        if hasattr(self.model, 'model') and hasattr(self.model.model, 'layers'): return self.model.model.layers
        elif hasattr(self.model, 'model') and hasattr(self.model.model, 'language_model'): return self.model.model.language_model.layers
        elif hasattr(self.model, 'layers'): return self.model.layers
        raise AttributeError("无法自动定位 Qwen2.5-VL 的 Transformer layers")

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

    def get_cma_norms(self, name): 
        """保留计算逻辑，但最终剪枝时不会用到它"""
        s = self.act_stats[name]
        a_t = torch.sqrt(s['t_sq'] / s['t_cnt']) if s['t_cnt'] > 0 else torch.zeros_like(s['t_sq'])
        a_v = torch.sqrt(s['v_sq'] / s['v_cnt']) if s['v_cnt'] > 0 else torch.zeros_like(s['v_sq'])
        a_t_smooth = torch.log1p(a_t)
        a_v_smooth = torch.log1p(a_v)
        a_cma = self.lambda_f * a_t_smooth + (1 - self.lambda_f) * a_v_smooth
        return a_cma.float()

# ==========================================
# 3. 剪枝执行引擎 (暴力修改版)
# ==========================================
class Qwen25VLCmaPruner:  
    def __init__(self, model_path, sparsity=0.5, lambda_f=0.5):
        self.model_path = model_path
        self.sparsity = sparsity
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.processor = None
        self.profiler = None
        self.lambda_f = lambda_f
        
    def load_model(self):
        print(f"📦 正在载入 Qwen2.5-VL-7B: {self.model_path}")
        self.processor = AutoProcessor.from_pretrained(self.model_path, trust_remote_code=True)
        self.model = AutoModelForImageTextToText.from_pretrained(
            self.model_path, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True, attn_implementation="flash_attention_2"
        ).eval()

    def run_calibration(self, txt_p, vis_j, vis_i, num=None):
        # 🌟 核心修改：将原本硬编码的 768 和 192 改为动态的 num，默认传入 None 即为全量
        t_samples = MultimodalCalibration.get_text_samples(txt_p, num)
        v_samples = MultimodalCalibration.get_vision_samples(vis_j, vis_i, num)
        
        self.profiler = CMAProfiler(self.model, self.lambda_f)
        self.profiler.register_hooks()
        
        self.profiler.current_mode = 'txt'
        for text in tqdm(t_samples, desc="Processing Text"):
            p = self.processor.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)
            inputs = self.processor(text=[p], return_tensors="pt", padding=True).to(self.device)
            with torch.no_grad(): self.model(**inputs)
                
        self.profiler.current_mode = 'vis'
        for s in tqdm(v_samples, desc="Processing Vision"):
            msg = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": s["text"]}]}]
            p = self.processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
            inputs = self.processor(text=[p], images=[s["image"]], return_tensors="pt").to(self.device)
            with torch.no_grad(): self.model(**inputs)
            del inputs; torch.cuda.empty_cache()

        self.profiler.remove_hooks()

    def save_calibration_stats(self, save_path):
        torch.save(self.profiler.act_stats, save_path)

    def load_calibration_stats(self, load_path):
        if self.profiler is None: self.profiler = CMAProfiler(self.model, self.lambda_f)
        self.profiler.act_stats = torch.load(load_path, map_location="cpu", weights_only=False)

    def execute_pruning(self):
        print(f"✂️ 执行粗暴替换版 Magnitude 剪枝 (Sparsity={self.sparsity})...")
        layers = self.profiler._get_model_layers()
        
        for i, layer in tqdm(enumerate(layers), total=len(layers), desc="Brute-Force Magnitude Pruning"):
            for n, m in layer.named_modules():
                if isinstance(m, nn.Linear):
                    name = f"layer_{i}_{n}"
                    
                    # 假装计算了激活特征
                    a_cma = self.profiler.get_cma_norms(name).to(m.weight.device)
                    
                    # ========================================================
                    # 🌟 核心粗暴修改：直接丢弃 a_cma，只使用权重绝对值进行评分
                    # ========================================================
                    s_score = torch.abs(m.weight.data)
                    
                    k = int(self.sparsity * s_score.shape[-1])
                    if k <= 0: continue
                    thresholds = torch.sort(s_score, dim=-1)[0][:, k].unsqueeze(-1)
                    mask = (s_score >= thresholds).to(m.weight.dtype)
                    m.weight.data.mul_(mask)

    def save(self, path):
        print(f"💾 保存至: {path}")
        self.model.save_pretrained(path, safe_serialization=True)
        self.processor.save_pretrained(path)
        with open(Path(path)/"magnitude_config.json", "w") as f:
            json.dump({"sparsity": self.sparsity, "method": "brute_force_magnitude_full"}, f)

# ==========================================
# 4. 运行配置
# ==========================================
if __name__ == "__main__":
    CONFIG = {
        "model": "/root/autodl-tmp/Qwen/Qwen2.5-VL-3B-Instruct",
        "txt_data": "/root/autodl-tmp/CMA-Pruning/data/text_only/text_256_3.jsonl",
        "vis_json": "/root/autodl-tmp/CMA-Pruning/data/image_text/merged_vision_32_6.json",
        "vis_imgs": "/root/autodl-tmp/CMA-Pruning/data/image_text",
        
        # 统一输出命名
        "save_to": "./qwen2.5-vl-magnitude-FULL-50",
        
        # 🌟 缓存后缀改为了 FULL，这样即使有旧缓存，它也会老老实实去跑一遍全量数据
        "stats_cache": "./cma_Log1p_Qwen2.5_stats_FULL_3B.pt" 
    }

    total_start = time.time()

    pruner = Qwen25VLCmaPruner(CONFIG["model"], sparsity=0.50, lambda_f=0.5)
    pruner.load_model()
    
    if not Path(CONFIG["stats_cache"]).exists():
        # 🌟 num=None 触发全量数据加载
        pruner.run_calibration(CONFIG["txt_data"], CONFIG["vis_json"], CONFIG["vis_imgs"], num=None)
        pruner.save_calibration_stats(CONFIG["stats_cache"])
    else:
        print(f"▶️ 发现全量缓存 {CONFIG['stats_cache']}，直接加载...")
        pruner.load_calibration_stats(CONFIG["stats_cache"])
    
    pruner.execute_pruning()
    pruner.save(CONFIG["save_to"])
    
    print(f"\n🎉 暴力替换版 Magnitude 全量剪枝完成！总耗时: {time.time() - total_start:.2f} 秒")