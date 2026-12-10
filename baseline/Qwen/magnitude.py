"""
第200行代码修改s_score = torch.abs(m.weight.data) * a_cma.unsqueeze(0)为s_score = torch.abs(m.weight.data)
"""
import torch
import torch.nn as nn
from transformers import AutoModelForImageTextToText, AutoProcessor
from PIL import Image
import numpy as np
from tqdm import tqdm
import json
from pathlib import Path
import datasets
import time  # 新增：用于耗时统计

# ==========================================
# 1. 跨模态校准集构建 (支持加载全量数据)
# ==========================================
class MultimodalCalibration:
    """从本地文件系统构建用于 CMA-Pruning 的校准集"""
    
    @staticmethod
    def get_text_samples(jsonl_path, num_samples=None):
        """读取 .jsonl 格式的混合文本校准集，如果不指定 num_samples 则加载全部"""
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
                            content = str(data) # 兜底逻辑
                            
                        content = content.strip()
                        if len(content) > 10:  
                            texts.append(content)
                    except json.JSONDecodeError:
                        continue
                        
        except Exception as e:
            print(f"❌ 文本读取失败: {e}")
            
        print(f"✅ 成功加载 {len(texts)} 条文本样本 (全量模式)。")
        return texts

    @staticmethod
    def get_vision_samples(json_path, image_folder, num_samples=None):
        """读取全局合并的图文 JSON 数据，如果不指定 num_samples 则加载全部"""
        print(f"🖼️ 正在从本地加载混合图文指令集: {json_path}")
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        samples = []
        image_root = Path(image_folder)
        
        for item in data:
            if num_samples is not None and len(samples) >= num_samples: 
                break
            
            image_rel_path = item.get('image', '')
            img_full_path = image_root / image_rel_path
            
            if not img_full_path.exists(): continue

            prompt = "Describe this image in detail."
            if 'conversations' in item:
                for conv in item['conversations']:
                    if conv.get('from') == 'human':
                        prompt = conv.get('value', '').replace('<image>', '').strip()
                        break
            
            try:
                img = Image.open(img_full_path).convert("RGB")
                samples.append({"image": img, "text": prompt})
            except Exception:
                continue
                
        print(f"✅ 成功加载 {len(samples)} 条图文校准数据 (全量模式)。")
        return samples

# ==========================================
# 2. CMA 核心：激活收集器 (Activation Profiler)
# ==========================================
class CMAProfiler:
    def __init__(self, model):
        self.model = model
        self.hooks = []
        self.act_stats = {} 
        self.current_mode = None # 'txt' or 'vis'

    def register_hooks(self):
        self.remove_hooks()
        def make_hook(name):
            def hook(module, input, output):
                # x shape: [batch, seq_len, dim]
                x = input[0].detach()
                dim = x.shape[-1]
                x_flat = x.view(-1, dim) 
                
                # 使用双精度累加平方和，防止动态分辨率下 Token 数量过多导致舍入误差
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

        # 遍历 Qwen3-VL 语言模型层
        for i, layer in enumerate(self.model.model.language_model.layers):
            for n, m in layer.named_modules():
                if isinstance(m, nn.Linear): # 针对所有线性层（Q,K,V,O,Gate,Up,Down）
                    full_name = f"layer_{i}_{n}"
                    self.hooks.append(m.register_forward_hook(make_hook(full_name)))

    def remove_hooks(self):
        for h in self.hooks: h.remove()
        self.hooks = []

    def get_cma_norms(self, name, lambda_factor=1.0):
        s = self.act_stats[name]

        a_t = torch.sqrt(s['t_sq'] / s['t_cnt']) if s['t_cnt'] > 0 else torch.zeros_like(s['t_sq'])
        a_v = torch.sqrt(s['v_sq'] / s['v_cnt']) if s['v_cnt'] > 0 else torch.zeros_like(s['v_sq'])

        return (a_t.float() + lambda_factor * a_v.float())

# ==========================================
# 3. 剪枝执行引擎 (CMA Pruning Engine)
# ==========================================
class Qwen3VLCmaPruner:
    def __init__(self, model_path, sparsity=0.5, lambda_f=1.0):
        self.model_path = model_path
        self.sparsity = sparsity
        self.lambda_f = lambda_f
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.processor = None
        self.profiler = None
        
    def load_model(self):
        print(f"📦 正在载入 Qwen3-VL: {self.model_path}")
        start_time = time.time() # 新增：记录加载时间
        
        self.processor = AutoProcessor.from_pretrained(self.model_path, trust_remote_code=True)
        self.model = AutoModelForImageTextToText.from_pretrained(
            self.model_path, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
        ).eval()
        
        print(f"⏱️ 模型载入完成！耗时: {time.time() - start_time:.2f} 秒")

    def run_calibration(self, txt_p, vis_j, vis_i, num=None):
        print("▶️ 开始进行多模态前向校准 (收集激活值)...")
        start_time = time.time()
        
        t_samples = MultimodalCalibration.get_text_samples(txt_p, num)
        v_samples = MultimodalCalibration.get_vision_samples(vis_j, vis_i, num)
        
        self.profiler = CMAProfiler(self.model)
        self.profiler.register_hooks()
        
        # 阶段 1: 文本
        self.profiler.current_mode = 'txt'
        for text in tqdm(t_samples, desc="Processing Text"):
            msg = [{"role": "user", "content": text}]
            p = self.processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
            inputs = self.processor(text=[p], return_tensors="pt", padding=True).to(self.device)
            with torch.no_grad(): self.model(**inputs)
                
        # 阶段 2: 视觉 (带显存优化)
        self.profiler.current_mode = 'vis'
        for s in tqdm(v_samples, desc="Processing Vision"):
            msg = [{"role": "user", "content": [{"type":"image","image":s["image"]},{"type":"text","text":s["text"]}]}]
            p = self.processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
            inputs = self.processor(text=[p], images=[s["image"]], return_tensors="pt").to(self.device)
            with torch.no_grad(): self.model(**inputs)
            del inputs; torch.cuda.empty_cache()

        self.profiler.remove_hooks()
        print(f"⏱️ 前向校准全流程耗时: {time.time() - start_time:.2f} 秒")

    # --- 新增：缓存激活统计量的保存与加载机制 ---
    def save_calibration_stats(self, save_path):
        print(f"💾 正在保存激活统计量到: {save_path}")
        torch.save(self.profiler.act_stats, save_path)
        print("✅ 激活统计量缓存保存成功！")

    def load_calibration_stats(self, load_path):
        print(f"🔄 正在从 {load_path} 加载激活统计量缓存...")
        start_time = time.time()
        if self.profiler is None:
            self.profiler = CMAProfiler(self.model)
        self.profiler.act_stats = torch.load(load_path, map_location="cpu", weights_only=False)
        print(f"✅ 激活缓存加载完成！耗时: {time.time() - start_time:.2f} 秒")
    # --------------------------------------------

    def execute_pruning(self):
        print(f"✂️ 执行 纯量级 (Magnitude) 剪枝 (Sparsity={self.sparsity})...")
        start_time = time.time()
        
        for i, layer in tqdm(enumerate(self.model.model.language_model.layers), total=len(self.model.model.language_model.layers)):
            for n, m in layer.named_modules():
                if isinstance(m, nn.Linear):
                    name = f"layer_{i}_{n}"
                    
                    # 【核心修改保留】：退化为纯幅度剪枝 Magnitude Pruning
                    s_score = torch.abs(m.weight.data) 
                    
                    # Row-wise 阈值计算
                    k = int(self.sparsity * s_score.shape[-1])
                    thresholds = torch.sort(s_score, dim=-1)[0][:, k].unsqueeze(-1)
                    
                    mask = (s_score >= thresholds).to(m.weight.dtype)
                    m.weight.data.mul_(mask)
                    
        print(f"⏱️ 剪枝掩码计算与权重截断耗时: {time.time() - start_time:.2f} 秒")

    def save(self, path):
        print(f"💾 正在保存至: {path}")
        start_time = time.time()
        
        self.model.save_pretrained(path, safe_serialization=True)
        self.processor.save_pretrained(path)
        with open(Path(path)/"magnitude_config.json", "w") as f: # 改名以表明是 magnitude 配置
            json.dump({"sparsity":self.sparsity, "method":"magnitude_baseline"}, f)
            
        print(f"⏱️ 模型持久化保存耗时: {time.time() - start_time:.2f} 秒")

# ==========================================
# 4. 运行配置
# ==========================================
if __name__ == "__main__":
    # --- 请根据实际路径修改 ---
    CONFIG = {
        "model": "/root/autodl-tmp/Qwen/Qwen3-VL-8B-Instruct",
        "txt_data": "/root/autodl-tmp/CMA-Pruning/data/text_only/text_256_3.jsonl",
        "vis_json": "/root/autodl-tmp/CMA-Pruning/data/image_text/merged_vision_32_6.json",
        "vis_imgs": "/root/autodl-tmp/CMA-Pruning/data/image_text",
        "save_to": "./qwen3-vl-magnitude-50",
        "stats_cache": "./magnitude_multimodal_stats_T768_V192.pt" # 新增：缓存文件路径，反映全量数据
    }

    total_start_time = time.time()

    pruner = Qwen3VLCmaPruner(CONFIG["model"], sparsity=0.50, lambda_f=1.0)
    pruner.load_model()
    
    # === 新增：缓存逻辑判断 ===
    if not Path(CONFIG["stats_cache"]).exists():
        print("\n=== 阶段 1: 未找到缓存，执行全量多模态校准 ===")
        # 即使只用 Magnitude，也跑一遍前向传播把激活值存下来，对齐其他实验
        pruner.run_calibration(CONFIG["txt_data"], CONFIG["vis_json"], CONFIG["vis_imgs"], num=None)
        pruner.save_calibration_stats(CONFIG["stats_cache"])
    else:
        print("\n=== 阶段 1: 发现缓存，跳过耗时的前向传播 ===")
        pruner.load_calibration_stats(CONFIG["stats_cache"])
    # ==========================

    # 执行 Magnitude 剪枝 (已在方法内部修改 s_score)
    pruner.execute_pruning()
    pruner.save(CONFIG["save_to"])
    
    print(f"\n🎉 纯幅度剪枝 (Magnitude) 全量数据任务完成！")
    print(f"⏱️ 本次脚本总运行时间: {time.time() - total_start_time:.2f} 秒")