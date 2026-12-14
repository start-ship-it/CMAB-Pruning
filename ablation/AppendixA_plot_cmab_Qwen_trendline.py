import torch
import numpy as np
from scipy.stats import spearmanr
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from pathlib import Path

def compute_qwen_dynamic_cma_and_true_metric(s, sparsity=0.50, omega=1.0, tau_0=1.0, gamma=1):
    """Qwen-specific metric computation extracted from correlation_qwen_ada_analysis1.py"""
    eps = 1e-8
    
    # 1. Exact second-order Hessian activation term
    true_h_diag = (s['t_sq'] + s['v_sq']) / (s['t_cnt'] + s['v_cnt'] + eps)
    true_order_metric = torch.sqrt(true_h_diag).float().numpy() 

    # 2. Extract raw RMS activation magnitudes
    a_t = torch.sqrt(s['t_sq'] / s['t_cnt']) if s['t_cnt'] > 0 else torch.zeros_like(s['t_sq'])
    a_v = torch.sqrt(s['v_sq'] / s['v_cnt']) if s['v_cnt'] > 0 else torch.zeros_like(s['v_sq'])
    a_t, a_v = a_t.float(), a_v.float()
    
    # 3. Logarithmic smoothing (Log1p) and infinity-norm (max) normalization
    log_t = torch.log1p(a_t)
    log_v = torch.log1p(a_v)
    norm_t = log_t / (torch.max(log_t) + eps)
    norm_v = log_v / (torch.max(log_v) + eps)

    # 4. IT-CMG adaptive balancing factor computation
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

    # 5. Cross-modal adaptive fusion
    act_total = lambda_l * norm_v + (1.0 - lambda_l) * norm_t
    a_cma = act_total.numpy()
    
    return true_order_metric, a_cma

def generate_qwen_trend_plot(stats_path):
    print(f"🔍 Loading Qwen statistics for trendline plotting: {stats_path}")
    act_stats = torch.load(stats_path, map_location="cpu", weights_only=False)
    
    # Dynamically infer the layer count of Qwen (avoids hardcoding, compatible with 36-layer Qwen3-VL)
    max_layer = max([int(name.split('_')[1]) for name in act_stats.keys()])
    total_layers = max_layer + 1
    
    layer_data = {i: {'Attn': [], 'MLP': []} for i in range(total_layers)}
    
    for name, s in act_stats.items():
        parts = name.split('_')
        layer_idx = int(parts[1])
        op_name = "_".join(parts[2:])
        
        true_metric, cma_metric = compute_qwen_dynamic_cma_and_true_metric(s, sparsity=0.50)
        rho, p_val = spearmanr(true_metric, cma_metric)
        
        if np.isnan(rho): continue
            
        if any(x in op_name for x in ["q_proj", "k_proj", "v_proj", "o_proj"]):
            layer_data[layer_idx]['Attn'].append(rho)
        elif any(x in op_name for x in ["gate_proj", "up_proj", "down_proj"]):
            layer_data[layer_idx]['MLP'].append(rho)

    layers = list(range(total_layers))
    attn_means = [np.mean(layer_data[i]['Attn']) if layer_data[i]['Attn'] else np.nan for i in layers]
    mlp_means = [np.mean(layer_data[i]['MLP']) if layer_data[i]['MLP'] else np.nan for i in layers]
    
    df = pd.DataFrame({
        'Layer': layers * 2,
        'Rho': attn_means + mlp_means,
        'Module': ['Attention'] * total_layers + ['MLP'] * total_layers
    })
    
    # Drop potential NaN values to ensure stable plotting
    df = df.dropna()
    
    # Seaborn plotting logic adapted from plot_cmab_llava_trendline.py
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.4)
    plt.figure(figsize=(10, 6))
    
    # Plot regression trendlines (order=2 indicates quadratic polynomial fit)
    sns.lmplot(x='Layer', y='Rho', hue='Module', data=df, 
               palette=["#1f77b4", "#ff7f0e"], 
               scatter_kws={"s": 60, "alpha": 0.6, "edgecolor": "w"}, 
               line_kws={"linewidth": 3}, 
               order=2, ci=95, height=5.5, aspect=1.8, legend=False)
    
    plt.title("Correlation Trajectory via Polynomial Regression (Qwen)", fontweight='bold', pad=15)
    plt.xlabel("Transformer Layer Depth", fontweight='bold')
    plt.ylabel(r"Spearman's $\rho$", fontweight='bold')
    
    # Dynamically adapt Y-axis and X-axis ranges for Qwen
    plt.ylim(0.75, 1.01)  # Slightly relaxed lower bound to accommodate Qwen's minimum correlation (~0.79)
    plt.xticks(np.arange(0, total_layers + 1, 4))
    
    plt.legend(loc='lower right', frameon=True, shadow=True)
    
    # Save output figure
    out_path = "qwen_cma_correlation_trend.pdf"
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    print(f"✅ Qwen trendline plot generated and saved to: {out_path}")

if __name__ == "__main__":
    CACHE_PATH = "./cma_Log1p_Qwen3vl_stats_T768_V192.pt"
    if Path(CACHE_PATH).exists():
        generate_qwen_trend_plot(CACHE_PATH)
    else:
        print(f"❌ File not found: {CACHE_PATH}. Please verify the file path.")
