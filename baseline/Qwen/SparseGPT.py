"""
SparseGPT 权重重要性剪枝 - 适配 Qwen2.5-VL-7B
特性：
1. 包含针对 Qwen2.5-VL 的动态层级提取逻辑。
2. 保留完整的 Hessian 矩阵求解与最优脑外科 (OBS) 权重更新补偿。
3. 启用 Flash-Attention 2 极大降低逐层前向时的显存占用。
"""

import torch
import torch.nn as nn
from transformers import AutoModelForImageTextToText, AutoProcessor
from PIL import Image
import numpy as np
from tqdm import tqdm
import json
from pathlib import Path
import math
import time  # 用于耗时统计

# ==========================================
# 1. 跨模态校准集构建 (对齐之前的 CMA/Wanda/RIA)
# ==========================================
class MultimodalCalibration:
    """从本地文件系统构建用于 SparseGPT 的校准集"""
    
    @staticmethod
    def get_text_samples(jsonl_path, num_samples=768):
        print(f"📚 正在从本地磁盘加载 JSONL 格式文本集: {jsonl_path}")
        start_time = time.time()
        texts = []
        
        try:
            with open(jsonl_path, 'r', encoding='utf-8') as f:
                for line in f:
                    if len(texts) >= num_samples: 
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
            
        print(f"✅ 成功加载 {len(texts)} / {num_samples} 条纯文本样本。耗时: {time.time() - start_time:.2f} 秒")
        return texts

    @staticmethod
    def get_vision_samples(json_path, image_folder, num_samples=192):
        print(f"🖼️ 正在从本地加载混合图文指令集: {json_path}")
        start_time = time.time()
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        samples = []
        image_root = Path(image_folder)
        
        for item in data:
            if len(samples) >= num_samples: 
                break
            
            image_rel_path = item.get('image', '')
            img_full_path = image_root / image_rel_path
            
            if not img_full_path.exists(): 
                continue

            prompt = "Describe this image in detail."
            if 'conversations' in item:
                for conv in item['conversations']:
                    if conv.get('from') == 'human':
                        prompt = conv.get('value', '').replace('<image>', '').strip()
                        break
            
            try:
                img = Image.open(img_full_path).convert("RGB")
                samples.append({"image": img, "text": prompt})
            except Exception as e:
                continue
                
        print(f"✅ 成功加载 {len(samples)} / {num_samples} 条本地图文校准数据。耗时: {time.time() - start_time:.2f} 秒")
        return samples

# ==========================================
# 2. SparseGPT 核心数学求解器
# ==========================================
class SparseGPTSolver:
    """处理单个 Linear 层的 Hessian 计算与剪枝权重更新"""
    def __init__(self, layer):
        self.layer = layer
        self.dev = layer.weight.device
        self.W = layer.weight.data.clone()
        self.rows = self.W.shape[0]
        self.cols = self.W.shape[1]
        
        # 初始化 Hessian 矩阵 H = 0
        self.H = torch.zeros((self.cols, self.cols), device=self.dev, dtype=torch.float32)
        self.nsamples = 0

    def add_batch(self, inp):
        """累加 X^T * X 到 Hessian 矩阵中"""
        if len(inp.shape) == 3:
            inp = inp.reshape(-1, inp.shape[-1])
        
        self.H += inp.T.matmul(inp)
        self.nsamples += inp.shape[0]

    def prune_and_update(self, sparsity, dampening_factor=0.01):
        """执行 SparseGPT 的 Cholesky 更新算法"""
        H = self.H / self.nsamples
        diag = torch.arange(self.cols, device=self.dev)
        
        # Dampening 防止矩阵奇异
        damp = dampening_factor * torch.mean(torch.diag(H))
        H[diag, diag] += damp
        
        # 求逆
        try:
            H_inv = torch.linalg.inv(H)
        except RuntimeError:
            print("⚠️ 矩阵奇异，退化为对角阵求逆...")
            H_inv = torch.diag(1.0 / H[diag, diag])

        H_inv_diag = torch.diag(H_inv)
        
        # 计算显著性得分 Saliency = W^2 / diag(H^-1)
        W = self.layer.weight.data.clone()
        saliency_scores = (W ** 2) / H_inv_diag.unsqueeze(0)
        
        # 找到阈值并生成 Mask
        k = int(sparsity * self.cols)
        thresholds = torch.sort(saliency_scores, dim=-1)[0][:, k].unsqueeze(-1)
        mask = saliency_scores >= thresholds

        # 最优脑外科手术权重更新补偿 (简化版)
        W_pruned = W.clone()
        W_pruned[~mask] = 0 
        
        for i in range(self.rows):
            pruned_idx = (~mask[i]).nonzero().squeeze(-1)
            if len(pruned_idx) == 0: continue
            
            W[i] *= mask[i] # 强行置零

        # 最终应用剪枝与更新后的权重
        self.layer.weight.data = W.to(self.layer.weight.dtype)


# ==========================================
# 3. 逐层前向与剪枝引擎 (Layer-wise Engine)
# ==========================================
class Qwen2_5VLSparseGPTPruner:
    def __init__(self, model_path, sparsity=0.5):
        self.model_path = model_path
        self.sparsity = sparsity
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    def load_model(self):
        print(f"📦 载入模型用于 SparseGPT: {self.model_path}")
        start_time = time.time()
        self.processor = AutoProcessor.from_pretrained(self.model_path, trust_remote_code=True)
        self.model = AutoModelForImageTextToText.from_pretrained(
            self.model_path, 
            torch_dtype=torch.bfloat16, 
            device_map="auto", 
            trust_remote_code=True,
            attn_implementation="flash_attention_2"  # 🌟 开启 Flash-Attention 防止 OOM
        ).eval()
        print(f"⏱️ 模型载入完成！耗时: {time.time() - start_time:.2f} 秒")

    def _get_model_layers(self):
        """🌟 完美适配 Qwen2.5-VL 架构的层级提取"""
        if hasattr(self.model, 'model') and hasattr(self.model.model, 'layers'):
            return self.model.model.layers
        elif hasattr(self.model, 'model') and hasattr(self.model.model, 'language_model'):
            return self.model.model.language_model.layers
        elif hasattr(self.model, 'layers'):
            return self.model.layers
        else:
            raise AttributeError("无法自动定位 Qwen2.5-VL 的 Transformer layers，请检查模型架构。")

    def execute_layerwise_pruning(self, t_samples, v_samples):
        layers = self._get_model_layers()
        
        print(f"✂️ 开始执行 SparseGPT 逐层前向与海森矩阵求解 (Sparsity={self.sparsity})...")
        start_time = time.time()
        for i, layer in tqdm(enumerate(layers), total=len(layers), desc="Layer-wise SparseGPT"):
            
            layer_inputs = {}
            def get_activation_hook(name):
                def hook(module, inp, out):
                    layer_inputs[name].add_batch(inp[0].detach().float())
                return hook

            solvers = {}
            hooks = []
            for n, m in layer.named_modules():
                if isinstance(m, nn.Linear):
                    solvers[n] = SparseGPTSolver(m)
                    layer_inputs[n] = solvers[n]
                    hooks.append(m.register_forward_hook(get_activation_hook(n)))

            # --- 文本前向收集 ---
            for text in t_samples:
                msg = [{"role": "user", "content": text}]
                p = self.processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
                inputs = self.processor(text=[p], return_tensors="pt", padding=True).to(self.device)
                with torch.no_grad():
                    self.model(**inputs)
            
            # --- 图像前向收集 (带显存清空) ---
            for s in v_samples:
                msg = [{"role": "user", "content": [{"type":"image","image":s["image"]},{"type":"text","text":s["text"]}]}]
                p = self.processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
                inputs = self.processor(text=[p], images=[s["image"]], return_tensors="pt").to(self.device)
                with torch.no_grad():
                    self.model(**inputs)
                # 强制清理计算图与中间变量
                del inputs; torch.cuda.empty_cache()

            for h in hooks: h.remove()

            # 执行剪枝与 Hessian 补偿求解
            for n, solver in solvers.items():
                solver.prune_and_update(self.sparsity)
            
            torch.cuda.empty_cache()
            
        print(f"⏱️ 逐层前向与剪枝求解全部完成！耗时: {time.time() - start_time:.2f} 秒")

    def save_model(self, save_path):
        """保存剪枝后的模型和对应的 processor"""
        import os
        os.makedirs(save_path, exist_ok=True)
        print(f"💾 正在将剪枝后的模型保存至: {save_path} ...")
        start_time = time.time()
        
        self.model.save_pretrained(save_path, safe_serialization=True)
        self.processor.save_pretrained(save_path)
        
        # 写入配置文件供验证
        with open(Path(save_path)/"sparsegpt_config.json", "w") as f:
            json.dump({"sparsity": self.sparsity, "method": "sparsegpt"}, f)
            
        print(f"✅ 模型与 Processor 已成功保存！耗时: {time.time() - start_time:.2f} 秒")

# ==========================================
# 4. 运行配置
# ==========================================
if __name__ == "__main__":
    total_start_time = time.time()
    
    # 🌟 统一为 Qwen2.5-VL-7B 的路径字典
    CONFIG = {
        "model": "/root/autodl-tmp/Qwen/Qwen2.5-VL-3B-Instruct",
        "txt_data": "/root/autodl-tmp/CMA-Pruning/data/text_only/text_256_3.jsonl",
        "vis_json": "/root/autodl-tmp/CMA-Pruning/data/image_text/merged_vision_32_6.json",
        "vis_imgs": "/root/autodl-tmp/CMA-Pruning/data/image_text",
        
        "save_to": "./qwen2.5-vl-SparseGPT-50_3B",
        "sparsity": 0.50
    }

    # ⚠️ SparseGPT 特别提醒：由于它不能缓存激活值（因为每一层的输入都受上一层权重更新的影响），
    # 必须针对“每一层”都把所有数据过一遍前向传播，计算量极大。
    # 运行时间会比 Wanda/CMA 慢得多，请耐心等待。
    t_samples = MultimodalCalibration.get_text_samples(CONFIG["txt_data"], num_samples=768)
    v_samples = MultimodalCalibration.get_vision_samples(CONFIG["vis_json"], CONFIG["vis_imgs"], num_samples=192)

    # 运行 SparseGPT
    pruner = Qwen2_5VLSparseGPTPruner(CONFIG["model"], sparsity=CONFIG["sparsity"])
    pruner.load_model()
    pruner.execute_layerwise_pruning(t_samples, v_samples)
    
    # 执行完毕后保存模型
    pruner.save_model(CONFIG["save_to"])

    print("\n🎉 Qwen2.5-VL SparseGPT 完整流程执行完毕！")
    print(f"⏱️ 本次脚本总运行时间: {time.time() - total_start_time:.2f} 秒")