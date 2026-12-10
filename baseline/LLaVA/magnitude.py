"""
纯幅值剪枝 (Magnitude Pruning) - 适配 LLaVA-v1.6-Mistral-7B-HF
特性：
1. 【加载全量数据】：前向校准时可读取全部的文本和图文数据集。
2. 保留完整的 CMAProfiler 流程对齐实验环境。
3. 最终剪枝时，粗暴丢弃算出的激活值，将评分公式修改为纯权重大小：s_score = torch.abs(m.weight.data)
4. (自动修复) 导出模型时自带 Mistral 专属 Chat Template 注入，无缝衔接 lmms-eval。
5. (终极修复) 使用强硬 copy_ 机制和直白层级路由，杜绝假剪枝 (0%稀疏度) Bug。
"""

import torch
import torch.nn as nn
from transformers import LlavaNextForConditionalGeneration, AutoProcessor # 🌟 适配 v1.6 LlavaNext
from PIL import Image
import numpy as np
from tqdm import tqdm
import json
from pathlib import Path
import time
import os
import gc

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
                    if num_samples is not None and len(texts) >= num_samples: break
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
        return texts

    @staticmethod
    def get_vision_samples(json_path, image_folder, num_samples=None):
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
# 2. CMA 核心：激活收集器 (为了对齐 Pipeline)
# ==========================================
class CMAProfiler:
    def __init__(self, model):
        self.model = model
        self.hooks = []
        self.text_sq = {}
        self.vision_sq = {}
        self.current_mode = None 

    def _get_model_layers(self):
        """🌟 彻底移除 hasattr()，直接明文获取 LLaVA-NeXT 层级，防止静默跳过"""
        try:
            return self.model.language_model.model.layers
        except AttributeError:
            raise AttributeError("❌ 严重错误：无法定位到 LLaVA-NeXT 的 Transformer 层。")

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


# ==========================================
# 3. 幅值剪枝执行引擎 (Magnitude Baseline Engine)
# ==========================================
class LlavaNextMagnitudePruner:
    def __init__(self, model_path, sparsity=0.5, lambda_f=0.5):
        self.model_path = model_path
        self.sparsity = sparsity
        self.lambda_f = lambda_f
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.processor = None
        self.profiler = None
        
    def load_model(self):
        print(f"📦 正在载入 LLaVA-v1.6-Mistral-7B: {self.model_path}")
        self.processor = AutoProcessor.from_pretrained(self.model_path)
        # 🌟 适配 1.6 的 LlavaNextForConditionalGeneration
        self.model = LlavaNextForConditionalGeneration.from_pretrained(
            self.model_path, 
            torch_dtype=torch.bfloat16, 
            device_map="auto", 
            attn_implementation="flash_attention_2",
            low_cpu_mem_usage=True
        ).eval()

    def run_calibration(self, txt_p, vis_j, vis_i, num=None):
        """完全对齐 CMA 的前向跑通流程"""
        t_samples = MultimodalCalibration.get_text_samples(txt_p, num)
        v_samples = MultimodalCalibration.get_vision_samples(vis_j, vis_i, num)
        
        self.profiler = CMAProfiler(self.model)
        self.profiler.register_hooks()
        
        # 🌟 文本模式 (适配 Mistral [INST] 模板)
        self.profiler.current_mode = 'txt'
        for text in tqdm(t_samples, desc="Processing Text"):
            prompt = f"[INST] USER: {text}\nASSISTANT: [/INST]"
            inputs = self.processor(text=prompt, return_tensors="pt").to(self.device)
            with torch.no_grad(): self.model(**inputs)
                
        # 🌟 视觉模式 (适配 Mistral 图文混合 [INST] 模板)
        self.profiler.current_mode = 'vis'
        for s in tqdm(v_samples, desc="Processing Vision"):
            prompt = f"[INST] USER: <image>\n{s['text']}\nASSISTANT: [/INST]"
            inputs = self.processor(text=prompt, images=s['image'], return_tensors="pt").to(self.device)
            with torch.no_grad(): self.model(**inputs)
            del inputs; gc.collect(); torch.cuda.empty_cache()

        self.profiler.remove_hooks()

    def execute_pruning(self):
        print(f"\n✂️ 执行纯幅值 (Magnitude) 剪枝 (Sparsity={self.sparsity})...")
        t_start = time.time()
        
        layers = self.profiler._get_model_layers()
        pruned_layer_count = 0
        
        for i, layer in tqdm(enumerate(layers), total=len(layers), desc="Magnitude Pruning"):
            pruned_in_this_layer = False
            for n, m in layer.named_modules():
                if isinstance(m, nn.Linear):
                    name = f"layer_{i}_{n}"
                    
                    # 校验字典对齐 (防止层提取跑飞)
                    if name not in self.profiler.text_sq and name not in self.profiler.vision_sq:
                        continue
                    
                    # ==========================================================
                    # 🌟 核心替换：直接废弃算好的激活范数，纯凭权重的大小 (Magnitude) 剪枝！
                    s_score = torch.abs(m.weight.data)
                    # ==========================================================
                    
                    k = int(self.sparsity * s_score.shape[-1])
                    if k > 0:
                        thresholds = torch.sort(s_score, dim=-1)[0][:, k].unsqueeze(-1)
                        mask = (s_score >= thresholds).to(m.weight.dtype)
                        
                        # 🌟 强制使用 copy_ 覆写，解决 device_map 下的假剪枝 Bug
                        with torch.no_grad():
                            m.weight.copy_(m.weight * mask)
                            
                        pruned_in_this_layer = True
                        
            if pruned_in_this_layer:
                pruned_layer_count += 1
            else:
                print(f"⚠️ 警告: 第 {i} 层没有任何 Linear 模块被剪枝！")
                
        print(f"✅ Magnitude 剪枝执行完毕！成功处理了 {pruned_layer_count} / {len(layers)} 层。")
        print(f"⏱️ 掩码计算与权重截断耗时: {time.time() - t_start:.2f}s")

    def save(self, path):
        print(f"💾 保存 Baseline 至: {path}")
        self.model.save_pretrained(path, safe_serialization=True)
        self.processor.save_pretrained(path)
        
        # 🌟 自动注入对齐 Mistral 语法的 Chat Template，完美适配 lmms-eval
        tokenizer_config_path = os.path.join(path, 'tokenizer_config.json')
        if os.path.exists(tokenizer_config_path):
            with open(tokenizer_config_path, 'r', encoding='utf-8') as f:
                config_data = json.load(f)
            config_data['use_fast'] = False
            config_data['chat_template'] = "{% for message in messages %}{% if message['role'] == 'user' %}[INST] USER: {% else %}ASSISTANT: {% endif %}{% for item in message['content'] %}{% if item['type'] == 'text' %}{{ item['text'] }}{% elif item['type'] == 'image' %}<image>\n{% endif %}{% endfor %}{% if message['role'] == 'user' %}\n{% else %} [/INST]{% endif %}{% endfor %}{% if add_generation_prompt %}ASSISTANT: {% endif %}"
            with open(tokenizer_config_path, 'w', encoding='utf-8') as f:
                json.dump(config_data, f, indent=4)
        
        tokenizer_json_path = os.path.join(path, 'tokenizer.json')
        if os.path.exists(tokenizer_json_path):
            os.remove(tokenizer_json_path)

        with open(Path(path)/"magnitude_config.json", "w") as f:
            json.dump({"sparsity": self.sparsity, "method": "Magnitude_Baseline"}, f)


# ==========================================
# 4. 运行配置
# ==========================================
if __name__ == "__main__":
    CONFIG = {
        # 🌟 切换为您的 llava-v1.6-mistral 本地路径
        "model": "/root/autodl-tmp/llava-hf/llava-v1.6-mistral-7b-hf",
        "txt_data": "/root/autodl-tmp/CMA-Pruning/data/text_only/text_256_3.jsonl",
        "vis_json": "/root/autodl-tmp/CMA-Pruning/data/image_text/merged_vision_32_6.json",
        "vis_imgs": "/root/autodl-tmp/CMA-Pruning/data/image_text",
        
        # 更新输出命名
        "save_to": "./llava-v1.6-mistral-7b-magnitude-FULL-50",
        
        # 建议换个独立缓存名避免覆盖别的算法
        "stats_cache": "./magnitude_llava-v1.6-mistral-7b-hf.pt" 
    }

    total_start = time.time()

    pruner = LlavaNextMagnitudePruner(CONFIG["model"], sparsity=0.65, lambda_f=0.5)
    pruner.load_model()
    
    if not Path(CONFIG["stats_cache"]).exists():
        print(f"\n⚠️ 缓存 {CONFIG['stats_cache']} 不存在，开始全量数据前向传播 (耗时较长)...")
        # 传入 num=None 进行全量校准
        pruner.run_calibration(CONFIG["txt_data"], CONFIG["vis_json"], CONFIG["vis_imgs"], num=None)
        
        torch.save({
            "text_sq": pruner.profiler.text_sq,
            "vision_sq": pruner.profiler.vision_sq
        }, CONFIG["stats_cache"])
        print(f"💾 激活数据已保存至 {CONFIG['stats_cache']}")
    else:
        print(f"\n🚀 发现缓存 {CONFIG['stats_cache']}，跳过前向传播，直接执行剪枝。")
        stats = torch.load(CONFIG["stats_cache"], map_location="cpu", weights_only=False)
        
        pruner.profiler = CMAProfiler(pruner.model)
        pruner.profiler.text_sq = stats["text_sq"]
        pruner.profiler.vision_sq = stats["vision_sq"]

    # 执行 Magnitude 剪枝
    pruner.execute_pruning()
    
    # 稳妥保存
    pruner.save(CONFIG["save_to"])

    print(f"\n🏁 Magnitude (Baseline) 剪枝全部结束！总共耗时: {time.time() - total_start:.2f} 秒")