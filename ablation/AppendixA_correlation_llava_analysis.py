import torch
import numpy as np
from scipy.stats import spearmanr
from pathlib import Path

def compute_dynamic_lambda_and_cma(s, sparsity=0.65, omega=1.0, tau_0=1.0, gamma=1):
    """Core IT-CMG logic extracted from cma_Log1p_llava_v1.6_mistral_7B_Ada.py"""
    eps = 1e-8
    
    # 1. Exact second-order Hessian activation term (Fisher Information Diagonal)
    # H = E[X^2] = (sum_x_v^2 + sum_x_t^2) / (N_v + N_t)
    true_h_diag = (s['t_sq'] + s['v_sq']) / (s['t_cnt'] + s['v_cnt'] + eps)
    true_order_metric = torch.sqrt(true_h_diag).float().numpy()  # Square root preserves rank order (monotonicity)

    # 2. Compute CMAB surrogate metric
    a_t = torch.sqrt(s['t_sq'] / s['t_cnt']) if s['t_cnt'] > 0 else torch.zeros_like(s['t_sq'])
    a_v = torch.sqrt(s['v_sq'] / s['v_cnt']) if s['v_cnt'] > 0 else torch.zeros_like(s['v_sq'])
    a_t, a_v = a_t.float(), a_v.float()
    
    log_t, log_v = torch.log1p(a_t), torch.log1p(a_v)
    norm_t = log_t / (torch.max(log_t) + eps)
    norm_v = log_v / (torch.max(log_v) + eps)

    p_t = norm_t / (torch.sum(norm_t) + eps)
    p_v = norm_v / (torch.sum(norm_v) + eps)
    
    energy_t, energy_v = torch.sum(norm_t.pow(2)), torch.sum(norm_v.pow(2))
    E_l = torch.log((energy_v + eps) / (energy_t + eps))
    
    var_t, var_v = torch.var(norm_t), torch.var(norm_v)
    delta_sigma_l = (var_v - var_t) / (var_v + var_t + eps)
    
    M = 0.5 * (p_v + p_t)
    kl_v = torch.sum(p_v * torch.log((p_v + eps) / (M + eps)))
    kl_t = torch.sum(p_t * torch.log((p_t + eps) / (M + eps)))
    js_div = 0.5 * kl_v + 0.5 * kl_t
    
    G_l = E_l + omega * delta_sigma_l * js_div
    tau = max(tau_0 * ((1.0 - sparsity) ** gamma), 1e-4) 
    lambda_l = 1.0 / (1.0 + torch.exp(-G_l / tau))

    a_cma = (lambda_l * norm_v + (1.0 - lambda_l) * norm_t).numpy()
    
    return true_order_metric, a_cma

def run_correlation_analysis(stats_path):
    print(f"🔍 Loading cached statistics: {stats_path}")
    act_stats = torch.load(stats_path, map_location="cpu", weights_only=False)
    
    all_corrs = []
    attn_corrs = []
    mlp_corrs = []
    depth_corrs = {'shallow': [], 'mid': [], 'deep': []}
    
    for name, s in act_stats.items():
        # Parse layer index and module name (assuming format: layer_15_q_proj)
        parts = name.split('_')
        layer_idx = int(parts[1])
        op_name = "_".join(parts[2:])
        
        # Compute exact second-order diagonal and CMAB first-order surrogate
        true_metric, cma_metric = compute_dynamic_lambda_and_cma(s)
        
        # Compute Spearman's rank correlation coefficient
        rho, p_val = spearmanr(true_metric, cma_metric)
        if p_val < 0.001:
            print(f"Actual p-value: {p_val}, significantly below 0.001!")
        
        if np.isnan(rho): continue
            
        all_corrs.append(rho)
        
        # Module categorization
        if any(x in op_name for x in ["q_proj", "k_proj", "v_proj", "o_proj"]):
            attn_corrs.append(rho)
        elif any(x in op_name for x in ["gate_proj", "up_proj", "down_proj"]):
            mlp_corrs.append(rho)
            
        # Depth categorization (for 32-layer models)
        if layer_idx <= 10:
            depth_corrs['shallow'].append(rho)
        elif layer_idx <= 21:
            depth_corrs['mid'].append(rho)
        else:
            depth_corrs['deep'].append(rho)

    # Print formatted analysis report
    print("\n📊 ==== CMAB Monotonic Equivalence Verification Report (Spearman's ρ) ====")
    print(f"Total Evaluated Tensors: {len(all_corrs)}")
    print(f"🌟 Global Average ρ : {np.mean(all_corrs):.4f} (Min: {np.min(all_corrs):.4f}, Max: {np.max(all_corrs):.4f})")
    print("-" * 50)
    print(f"🧩 Attention Blocks (q,k,v,o) Mean ρ : {np.mean(attn_corrs):.4f}")
    print(f"🧬 MLP Blocks (gate,up,down) Mean ρ  : {np.mean(mlp_corrs):.4f}")
    print("-" * 50)
    print(f"🌊 Shallow Layers (0-10) Mean ρ      : {np.mean(depth_corrs['shallow']):.4f}")
    print(f"🌊 Middle Layers (11-21) Mean ρ      : {np.mean(depth_corrs['mid']):.4f}")
    print(f"🌊 Deep Layers (22-31) Mean ρ        : {np.mean(depth_corrs['deep']):.4f}")
    print("=========================================================================\n")

if __name__ == "__main__":
    # Replace this path with your actual saved statistics cache path
    CACHE_PATH = "./cma_Log1p_LLaVA_v1.6_mistral_stats_7b.pt"
    if Path(CACHE_PATH).exists():
        run_correlation_analysis(CACHE_PATH)
    else:
        print(f"❌ File not found: {CACHE_PATH}")
