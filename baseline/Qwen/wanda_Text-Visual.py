"""
标准 Wanda 剪枝 (多模态激活感知 + 极速缓存版)
用途：作为 CMA-Pruning 的完美 Baseline 对比实验。
特性：
1. 引入图文混合校准，真实反映 Wanda 在多模态下因“视觉霸权”导致的崩溃。
2. 解耦激活统计与掩码生成：校准前向传播只跑一次并缓存，后续修改稀疏度只需几秒钟即可完成剪枝。
3. 全量数据加载模式。
"""

import torch
import torch.nn as nn
from transformers import AutoModelForImageTextToText, AutoProcessor
from PIL import Image
from tqdm import tqdm
import json
from pathlib import Path
import datasets
import gc
import time  # 新增：用于耗时统计

# ==========================================
# 1. 跨模态校准集构建 (支持加载全量数据)
# ==========================================
class MultimodalCalibration:
    @staticmethod
    def get_text_samples(jsonl_path, num_samples=None):
        """读取 .jsonl 格式的混合文本校准集，如果不指定 num_samples 则加载全部"""
        print(f"📚 正在从本地磁盘加载 JSONL 格式文本集: {jsonl_path}")
        texts = []
        
        try:
            with open(jsonl_path, 'r', encoding='utf-8') as f:
                for line in f:
                    # 如果设定了数量上限则检查，否则一直读取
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
# 2. Wanda 核心：纯文本/视觉混合激活收集器
# ==========================================
class WandaProfiler:
    def __init__(self, model):
        self.model = model
        self.hooks = []
        self.act_stats = {} 

    def register_hooks(self):
        self.remove_hooks()
        def make_hook(name):
            def hook(module, input, output):
                # x shape: [batch, seq_len, dim]
                x = input[0].detach()
                dim = x.shape[-1]
                x_flat = x.view(-1, dim) 
                
                # Wanda 特性：直接累加平方和，不区分模态
                sq_sum = torch.sum(x_flat.pow(2), dim=0).cpu().double()

                if name not in self.act_stats:
                    self.act_stats[name] = torch.zeros(dim, dtype=torch.float64)
                
                self.act_stats[name] += sq_sum
            return hook

        for i, layer in enumerate(self.model.model.language_model.layers):
            for n, m in layer.named_modules():
                if isinstance(m, nn.Linear): 
                    full_name = f"layer_{i}_{n}"
                    self.hooks.append(m.register_forward_hook(make_hook(full_name)))

    def remove_hooks(self):
        for h in self.hooks: h.remove()
        self.hooks = []

    def get_wanda_norms(self, name):
        # 原版 Wanda: A = ||X||_2 = sqrt(sum(X^2))
        return torch.sqrt(self.act_stats[name]).float()

# ==========================================
# 3. 剪枝执行引擎 (Wanda Pruning Engine)
# ==========================================
class Qwen3VLWandaPruner:
    def __init__(self, model_path):
        self.model_path = model_path
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.processor = None
        self.profiler = None
        
    def load_model(self):
        """加载原始未剪枝的模型"""
        if self.model is not None:
            del self.model
            gc.collect()
            torch.cuda.empty_cache()
            
        print(f"📦 正在载入 Qwen3-VL (Original): {self.model_path}")
        start_time = time.time()  # 新增：记录加载时间
        
        self.processor = AutoProcessor.from_pretrained(self.model_path, trust_remote_code=True)
        self.model = AutoModelForImageTextToText.from_pretrained(
            self.model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
            attn_implementation="flash_attention_2"
        ).eval()
        
        print(f"⏱️ 模型载入完成！耗时: {time.time() - start_time:.2f} 秒")

    def run_calibration(self, txt_p, vis_json, vis_imgs, num=None):
        """执行耗时的前向传播以收集激活值"""
        print("▶️ 开始进行多模态前向校准 (收集激活值)...")
        start_time = time.time()
        
        t_samples = MultimodalCalibration.get_text_samples(txt_p, num)
        v_samples = MultimodalCalibration.get_vision_samples(vis_json, vis_imgs, num)
        
        self.profiler = WandaProfiler(self.model)
        self.profiler.register_hooks()
        
        # --- 文本校准 ---
        for text in tqdm(t_samples, desc="Wanda Calibration (Text)"):
            msg = [{"role": "user", "content": text}]
            p = self.processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
            inputs = self.processor(text=[p], return_tensors="pt", padding=True).to(self.device)
            with torch.no_grad(): self.model(**inputs)
                
        # --- 图像校准 ---
        for s in tqdm(v_samples, desc="Wanda Calibration (Vision)"):
            msg = [{"role": "user", "content": [{"type":"image","image":s["image"]},{"type":"text","text":s["text"]}]}]
            p = self.processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
            inputs = self.processor(text=[p], images=[s["image"]], return_tensors="pt").to(self.device)
            with torch.no_grad(): self.model(**inputs)
            # 新增：与 CMA 对齐的显存清理，防止 OOM
            del inputs; torch.cuda.empty_cache()

        self.profiler.remove_hooks()
        print(f"⏱️ 前向校准全流程耗时: {time.time() - start_time:.2f} 秒")

    def save_calibration_stats(self, save_path):
        """将激活统计量保存到本地磁盘"""
        print(f"💾 正在保存激活统计量到: {save_path}")
        start_time = time.time()
        
        stats_to_save = {k: v.cpu().float() for k, v in self.profiler.act_stats.items()}
        torch.save(stats_to_save, save_path)
        
        print(f"✅ 激活统计量缓存保存成功！耗时: {time.time() - start_time:.2f} 秒")

    def load_calibration_stats(self, load_path):
        """从本地磁盘加载激活统计量"""
        print(f"🔄 正在从 {load_path} 加载激活统计量缓存...")
        start_time = time.time()
        
        if self.profiler is None:
            self.profiler = WandaProfiler(self.model)
        loaded_stats = torch.load(load_path, map_location="cpu", weights_only=True)
        self.profiler.act_stats = {k: v.double() for k, v in loaded_stats.items()}
        
        print(f"✅ 激活缓存加载完成！耗时: {time.time() - start_time:.2f} 秒")

    def execute_pruning(self, sparsity):
        """基于缓存的统计量瞬间完成剪枝"""
        print(f"✂️ 正在执行 标准 Wanda 剪枝 (Sparsity={sparsity})...")
        start_time = time.time()
        
        for i, layer in tqdm(enumerate(self.model.model.language_model.layers), total=len(self.model.model.language_model.layers)):
            for n, m in layer.named_modules():
                if isinstance(m, nn.Linear):
                    name = f"layer_{i}_{n}"
                    a_wanda = self.profiler.get_wanda_norms(name).to(m.weight.device)
                    
                    # S = |W| * ||X||_2
                    s_score = torch.abs(m.weight.data) * a_wanda.unsqueeze(0)
                    
                    # 确定阈值并生成 Mask
                    k = int(sparsity * s_score.shape[-1])
                    thresholds = torch.sort(s_score, dim=-1)[0][:, k].unsqueeze(-1)
                    
                    mask = (s_score >= thresholds).to(m.weight.dtype)
                    m.weight.data.mul_(mask) # 原位修改权重
                    
        print(f"⏱️ 剪枝掩码计算与权重截断耗时: {time.time() - start_time:.2f} 秒")

    def save(self, path, sparsity):
        print(f"💾 正在保存剪枝后的模型至: {path}")
        start_time = time.time()
        
        self.model.save_pretrained(path, safe_serialization=True)
        self.processor.save_pretrained(path)
        with open(Path(path)/"wanda_config.json", "w") as f:
            json.dump({"sparsity": sparsity, "method": "multimodal_wanda"}, f)
            
        print(f"⏱️ 模型持久化保存耗时: {time.time() - start_time:.2f} 秒")

# ==========================================
# 4. 自动化批量剪枝流程 (Main Block)
# ==========================================
if __name__ == "__main__":
    CONFIG = {
        "model": "/root/autodl-tmp/Qwen/Qwen3-VL-8B-Instruct",
        "txt_data": "/root/autodl-tmp/CMA-Pruning/data/text_only/text_256_3.jsonl",
        "vis_json": "/root/autodl-tmp/CMA-Pruning/data/image_text/merged_vision_32_6.json",
        "vis_imgs": "/root/autodl-tmp/CMA-Pruning/data/image_text",
        "stats_cache": "./wanda_Text-Visual_multimodal_stats_T768_V192.pt", # 缓存文件名已更新，反映全量数据
        "sparsities_to_test": [0.65] # 你想批量生成的稀疏度列表
    }

    total_start_time = time.time()

    pruner = Qwen3VLWandaPruner(CONFIG["model"])
    
    # 步骤 1：检查是否已有激活缓存
    if not Path(CONFIG["stats_cache"]).exists():
        print("\n=== 阶段 1: 未找到缓存，执行全量多模态校准 ===")
        pruner.load_model()
        pruner.run_calibration(
            CONFIG["txt_data"], 
            CONFIG["vis_json"], 
            CONFIG["vis_imgs"],
            num=None # 传入 None，自动加载全部数据
        )
        pruner.save_calibration_stats(CONFIG["stats_cache"])
    else:
        print("\n=== 阶段 1: 发现缓存，跳过耗时的前向传播 ===")
        
    # 步骤 2：基于缓存，极速循环生成多个不同稀疏度的模型
    print("\n=== 阶段 2: 开始批量生成特定稀疏度模型 ===")
    for sp in CONFIG["sparsities_to_test"]:
        print(f"\n" + "="*50)
        print(f"🚀 任务启动: 生成 Sparsity = {sp} 的剪枝模型")
        print("="*50)
        
        # 每次剪枝前，重新加载原始的密集(Dense)模型，防止在已经变稀疏的权重上重复剪枝
        pruner.load_model() 
        pruner.load_calibration_stats(CONFIG["stats_cache"])
        
        # 执行极速剪枝
        pruner.execute_pruning(sparsity=sp)
        
        # 保存模型
        save_dir = f"./qwen3-vl-wanda-multimodal-{int(sp*100)}"
        pruner.save(save_dir, sparsity=sp)
        
    print("\n🎉 全部任务完成！全量校准集的 Baseline 模型已生成。")
    print(f"⏱️ 本次脚本总运行时间: {time.time() - total_start_time:.2f} 秒")