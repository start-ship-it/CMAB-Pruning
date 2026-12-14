import torch
import numpy as np
from scipy.stats import spearmanr
from pathlib import Path

def compute_qwen_dynamic_cma_and_true_metric(s, sparsity=0.50, omega=1.0, tau_0=1.0, gamma=1):
    """
    完全对齐 cma_Log1p_Ada.py 中的 IT-CMG 动态平衡路由逻辑
    """
    eps = 1e-8
    
    # 1. 真实的二阶 Hessian 激活部分 (Fisher Information Diagonal)
    # H = E[X^2] = (sum_x_v^2 + sum_x_t^2) / (N_v + N_t)
    true_h_diag = (s['t_sq'] + s['v_sq']) / (s['t_cnt'] + s['v_cnt'] + eps)
    true_order_metric = torch.sqrt(true_h_diag).float().numpy() 

    # 2. 提取原始 RMS 激活强度
    a_t = torch.sqrt(s['t_sq'] / s['t_cnt']) if s['t_cnt'] > 0 else torch.zeros_like(s['t_sq'])
    a_v = torch.sqrt(s['v_sq'] / s['v_cnt']) if s['v_cnt'] > 0 else torch.zeros_like(s['v_sq'])
    a_t, a_v = a_t.float(), a_v.float()
    
    # 3. 对数平滑 (Log1p) 与 最大值归一化
    log_t = torch.log1p(a_t)
    log_v = torch.log1p(a_v)
    norm_t = log_t / (torch.max(log_t) + eps)
    norm_v = log_v / (torch.max(log_v) + eps)

    # 4. IT-CMG 自适应平衡因子计算 (对齐 cma_Log1p_Ada.py)
    p_t = norm_t / (torch.sum(norm_t) + eps)
    p_v = norm_v / (torch.sum(norm_v) + eps)
    
    energy_t = torch.sum(norm_t.pow(2))
    energy_v = torch.sum(norm_v.pow(2))
    E_l = torch.log((energy_v + eps) / (energy_t + eps))
    
    var_t = torch.var(norm_t)
    var_v = torch.var(norm_v)
    delta_sigma_l = (var_v - var_t) / (var_v + var_t + eps)
    
    M = 0.5 * (p_v + p_t)
    kl_v = torch.sum(p_v * torch.log((p_v + eps) / (M + eps)))
    kl_t = torch.sum(p_t * torch.log((p_t + eps) / (M + eps)))
    js_div = 0.5 * kl_v + 0.5 * kl_t
    
    G_l = E_l + omega * delta_sigma_l * js_div
    tau = max(tau_0 * ((1.0 - sparsity) ** gamma), 1e-4) 
    lambda_l = 1.0 / (1.0 + torch.exp(-G_l / tau))

    # 5. 跨模态自适应融合
    act_total = lambda_l * norm_v + (1.0 - lambda_l) * norm_t
    a_cma = act_total.numpy()
    
    return true_order_metric, a_cma

def run_qwen_correlation_analysis(stats_path):
    print(f"🔍 正在加载 Qwen 动态路由缓存统计量: {stats_path}")
    act_stats = torch.load(stats_path, map_location="cpu", weights_only=False)
    
    all_corrs = []
    attn_corrs = []
    mlp_corrs = []
    
    # 动态探测 Qwen 的最大层数，以便自适应划分深度
    max_layer = max([int(name.split('_')[1]) for name in act_stats.keys()])
    total_layers = max_layer + 1
    l_third = total_layers // 3
    
    depth_corrs = {'shallow': [], 'mid': [], 'deep': []}
    
    for name, s in act_stats.items():
        parts = name.split('_')
        layer_idx = int(parts[1])
        op_name = "_".join(parts[2:])
        
        # 传入与执行剪枝时相同的 sparsity=0.50
        true_metric, cma_metric = compute_qwen_dynamic_cma_and_true_metric(s, sparsity=0.50)
        
        rho, p_val = spearmanr(true_metric, cma_metric)
        
        if np.isnan(rho): continue
            
        all_corrs.append(rho)
        
        if any(x in op_name for x in ["q_proj", "k_proj", "v_proj", "o_proj"]):
            attn_corrs.append(rho)
        elif any(x in op_name for x in ["gate_proj", "up_proj", "down_proj"]):
            mlp_corrs.append(rho)
            
        if layer_idx < l_third:
            depth_corrs['shallow'].append(rho)
        elif layer_idx < 2 * l_third:
            depth_corrs['mid'].append(rho)
        else:
            depth_corrs['deep'].append(rho)

    print("\n📊 ==== Qwen-VL (IT-CMG 动态路由版) 单调等价性全面验证报告 ====")
    print(f"Total Evaluated Tensors: {len(all_corrs)} (Total Layers: {total_layers})")
    print(f"🌟 Global Average ρ : {np.mean(all_corrs):.4f} (Min: {np.min(all_corrs):.4f}, Max: {np.max(all_corrs):.4f})")
    print("-" * 50)
    print(f"🧩 Attention Blocks Mean ρ : {np.mean(attn_corrs):.4f}")
    print(f"🧬 MLP Blocks Mean ρ       : {np.mean(mlp_corrs):.4f}")
    print("-" * 50)
    print(f"🌊 Shallow Layers (0-{l_third-1}) Mean ρ    : {np.mean(depth_corrs['shallow']):.4f}")
    print(f"🌊 Middle Layers ({l_third}-{2*l_third-1}) Mean ρ  : {np.mean(depth_corrs['mid']):.4f}")
    print(f"🌊 Deep Layers ({2*l_third}-{total_layers-1}) Mean ρ   : {np.mean(depth_corrs['deep']):.4f}")
    print("=================================================================\n")

if __name__ == "__main__":
    # 请核对您实际跑出的 .pt 缓存文件名
    CACHE_PATH = "./cma_Log1p_Qwen3vl_stats_T768_V192.pt"
    if Path(CACHE_PATH).exists():
        run_qwen_correlation_analysis(CACHE_PATH)
    else:
        print(f"❌ 找不到文件: {CACHE_PATH}。请确认路径是否正确。")