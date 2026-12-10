"""
标准 Wanda 剪枝 (多模态激活感知 + 极速缓存版) - 完美适配 3B/2B 架构
修复特性：
1. 【听取建议修复】：完美兼容 3B/2B 特有的 self.model.model.language_model.layers 嵌套架构。
2. 引入全路径动态探测，杜绝任何因层级路径不匹配导致的 0% 假剪枝空跑现象。
3. 保持 copy_ 强制物理覆写，彻底免疫 device_map 显存视图 Bug。
"""

import torch
import torch.nn as nn
from transformers import AutoModelForImageTextToText, AutoProcessor
from PIL import Image
from tqdm import tqdm
import json
from pathlib import Path
import gc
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
        return texts

    @staticmethod
    def get_vision_samples(json_path, image_folder, num_samples=None):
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
        return samples

# ==========================================
# 2. 专属 Wanda 剪枝核心引擎
# ==========================================
class QwenVLWandaPruner:
    def __init__(self, model_path):
        self.model_path = model_path
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.processor = None
        self.hooks = []
        self.scaler_row = {}  

    def load_model(self):
        print(f"📦 正在载入模型: {self.model_path}")
        start_time = time.time()  
        self.processor = AutoProcessor.from_pretrained(self.model_path, trust_remote_code=True)
        self.model = AutoModelForImageTextToText.from_pretrained(
            self.model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            attn_implementation="flash_attention_2",
            trust_remote_code=True
        ).eval()
        print(f"⏱️ 模型载入完成！耗时: {time.time() - start_time:.2f} 秒")

    def _get_model_layers(self):
        """🌟 核心修复：引入基于 3B/2B 架构的高优先级动态路径探测"""
        possible_paths = [
            # 最高优先级：适配 3B/2B 特有的深层嵌套架构
            lambda m: m.model.language_model.layers,
            lambda m: m.model.model.language_model.layers,
            # 适配 7B/8B 常见架构
            lambda m: m.language_model.layers,
            lambda m: m.model.layers,
            lambda m: m.language_model.model.layers,
        ]
        
        for path_func in possible_paths:
            try:
                layers = path_func(self.model)
                if isinstance(layers, nn.ModuleList) and len(layers) > 0:
                    print(f"🎯 成功定位到 Transformer 层！共 {len(layers)} 层。")
                    return layers
            except Exception:
                continue
                
        raise AttributeError("❌ 严重错误：全路径探测失败，未能定位到模型的 Transformer 层！")

    def register_hooks(self):
        self.remove_hooks()
        def make_hook(name):
            def hook(module, input, output):
                x = input[0].detach()
                if len(x.shape) == 3:
                    x = x.reshape(-1, x.shape[-1])
                x = x.to(torch.float32)
                sq_sum = torch.sum(x.pow(2), dim=0).cpu().double()
                if name not in self.scaler_row:
                    self.scaler_row[name] = torch.zeros_like(sq_sum)
                self.scaler_row[name] += sq_sum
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

    def run_calibration(self, txt_p, vis_json, vis_imgs, num=None):
        print("▶️ 开始进行多模态前向校准 (收集激活值)...")
        start_time = time.time()
        self.register_hooks()
        
        t_samples = MultimodalCalibration.get_text_samples(txt_p, num)
        for text in tqdm(t_samples, desc="Wanda Calibration (Text)"):
            messages = [{"role": "user", "content": text}]
            text_prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self.processor(text=[text_prompt], return_tensors="pt").to(self.device)
            with torch.no_grad(): self.model(**inputs)
                
        from qwen_vl_utils import process_vision_info
        v_samples = MultimodalCalibration.get_vision_samples(vis_json, vis_imgs, num)
        for s in tqdm(v_samples, desc="Wanda Calibration (Vision)"):
            messages = [{"role": "user", "content": [{"type": "image", "image": s['image']}, {"type": "text", "text": s['text']}]}]
            text_prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            image_inputs, video_inputs = process_vision_info(messages)
            
            inputs = self.processor(text=[text_prompt], images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt").to(self.device)
            with torch.no_grad(): self.model(**inputs)
            del inputs; gc.collect(); torch.cuda.empty_cache()

        self.remove_hooks()
        print(f"⏱️ 前向校准全流程耗时: {time.time() - start_time:.2f} 秒")

    def save_calibration_stats(self, save_path):
        torch.save(self.scaler_row, save_path)

    def load_calibration_stats(self, load_path):
        self.scaler_row = torch.load(load_path, map_location="cpu", weights_only=False)

    def execute_pruning(self, sparsity):
        print(f"\n✂️ 正在基于激活缓存执行统一 Wanda 剪枝 | 目标稀疏度: {sparsity:.2%}")
        t_start = time.time()
        
        layers = self._get_model_layers()
        pruned_layer_count = 0
        
        for i, layer in tqdm(enumerate(layers), total=len(layers), desc="Masking Weights"):
            pruned_in_this_layer = False
            for n, m in layer.named_modules():
                if isinstance(m, nn.Linear):
                    name = f"layer_{i}_{n}"
                    
                    if name not in self.scaler_row:
                        continue
                        
                    w_norm = torch.sqrt(self.scaler_row[name]).to(m.weight.device).float()
                    wanda_score = torch.abs(m.weight.data) * w_norm.unsqueeze(0)
                    
                    k = int(sparsity * wanda_score.shape[-1])
                    if k > 0:
                        thresholds = torch.sort(wanda_score, dim=-1)[0][:, k].unsqueeze(-1)
                        mask = (wanda_score >= thresholds).to(m.weight.dtype)
                        
                        # 🚀 强制物理覆写，写入真实底层权重内存
                        with torch.no_grad():
                            m.weight.copy_(m.weight * mask)
                            
                        pruned_in_this_layer = True
            
            if pruned_in_this_layer:
                pruned_layer_count += 1
                
        if pruned_layer_count == 0:
            print("❌ 警告：没有任何层被剪枝！请检查激活缓存匹配状态。")
        else:
            print(f"✅ 剪枝计算完毕！实际成功处理了 {pruned_layer_count} / {len(layers)} 层。")
            
        print(f"⏱️ 掩码计算与权重截断耗时: {time.time() - t_start:.2f} 秒")

    def save(self, path, sparsity):
        print(f"💾 正在保存剪枝后的模型至: {path}")
        self.model.save_pretrained(path, safe_serialization=True)
        self.processor.save_pretrained(path)
        with open(Path(path)/"wanda_config.json", "w") as f:
            json.dump({"sparsity": sparsity, "method": "multimodal_wanda"}, f)

# ==========================================
# 3. 运行配置与批量循环导出
# ==========================================
if __name__ == "__main__":
    CONFIG = {
        # ⚠️ 请确保这里是你 3B 模型的本地绝对路径
        "model": "/root/autodl-tmp/Qwen/Qwen2.5-VL-3B-Instruct",
        "txt_data": "/root/autodl-tmp/CMA-Pruning/data/text_only/text_256_3.jsonl",
        "vis_json": "/root/autodl-tmp/CMA-Pruning/data/image_text/merged_vision_32_6.json",
        "vis_imgs": "/root/autodl-tmp/CMA-Pruning/data/image_text",
        
        # 🟢 全新缓存名，强迫代码使用正确的新层级路径重新跑一次前向！
        "stats_cache": "./wanda_Text-Visual_Qwen2.5_stats_T768_V192_3B.pt", 
        
        "sparsities_to_test": [0.50] 
    }

    total_start_time = time.time()

    pruner = QwenVLWandaPruner(CONFIG["model"])
    
    if not Path(CONFIG["stats_cache"]).exists():
        print("\n=== 阶段 1: 未找到缓存，执行全量多模态校准 ===")
        pruner.load_model()
        pruner.run_calibration(CONFIG["txt_data"], CONFIG["vis_json"], CONFIG["vis_imgs"], num=None)
        pruner.save_calibration_stats(CONFIG["stats_cache"])
    else:
        print("\n=== 阶段 1: 发现缓存，跳过耗时的前向传播 ===")
        
    for sp in CONFIG["sparsities_to_test"]:
        print(f"\n" + "="*50)
        print(f"🚀 任务启动: 生成 Sparsity = {sp} 的剪枝模型")
        print("="*50)
        
        if pruner.model is None:
            pruner.load_model()
            
        pruner.load_calibration_stats(CONFIG["stats_cache"])
        pruner.execute_pruning(sparsity=sp)
        
        # 保存 3B 模型
        save_dir = f"./qwen2.5-vl-3b-wanda-{int(sp*100)}"
        pruner.save(save_dir, sparsity=sp)
        
        if len(CONFIG["sparsities_to_test"]) > 1:
            pruner.model = None
            gc.collect()
            torch.cuda.empty_cache()
        
    print("\n🎉 全部任务完成！")