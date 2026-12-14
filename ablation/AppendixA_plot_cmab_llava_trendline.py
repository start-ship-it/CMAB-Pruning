import torch
import numpy as np
from scipy.stats import spearmanr
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

# (Reuses the same compute_dynamic_lambda_and_cma function as above...)
def compute_dynamic_lambda_and_cma(s, sparsity=0.65, omega=1.0, tau_0=1.0, gamma=1):
    eps = 1e-8
    true_h_diag = (s['t_sq'] + s['v_sq']) / (s['t_cnt'] + s['v_cnt'] + eps)
    true_order_metric = torch.sqrt(true_h_diag).float().numpy()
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

def generate_trend_plot(stats_path):
    print(f"🔍 Loading stats: {stats_path}")
    act_stats = torch.load(stats_path, map_location="cpu", weights_only=False)
    
    layer_data = {i: {'Attn': [], 'MLP': []} for i in range(32)}
    for name, s in act_stats.items():
        parts = name.split('_')
        layer_idx = int(parts[1])
        op_name = "_".join(parts[2:])
        true_metric, cma_metric = compute_dynamic_lambda_and_cma(s)
        rho, p_val = spearmanr(true_metric, cma_metric)
        if np.isnan(rho): continue
        if any(x in op_name for x in ["q_proj", "k_proj", "v_proj", "o_proj"]):
            layer_data[layer_idx]['Attn'].append(rho)
        elif any(x in op_name for x in ["gate_proj", "up_proj", "down_proj"]):
            layer_data[layer_idx]['MLP'].append(rho)

    layers = list(range(32))
    attn_means = [np.mean(layer_data[i]['Attn']) for i in layers]
    mlp_means = [np.mean(layer_data[i]['MLP']) for i in layers]
    
    df = pd.DataFrame({
        'Layer': layers * 2,
        'Rho': attn_means + mlp_means,
        'Module': ['Attention'] * 32 + ['MLP'] * 32
    })
    
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.4)
    plt.figure(figsize=(10, 6))
    
    # Plot regression trendlines (order=2 indicates quadratic polynomial fit)
    sns.lmplot(x='Layer', y='Rho', hue='Module', data=df, 
               palette=["#1f77b4", "#ff7f0e"], 
               scatter_kws={"s": 60, "alpha": 0.6, "edgecolor": "w"}, 
               line_kws={"linewidth": 3}, 
               order=2, ci=95, height=5.5, aspect=1.8, legend=False)
    
    plt.title("Correlation Trajectory via Polynomial Regression", fontweight='bold', pad=15)
    plt.xlabel("Transformer Layer Depth", fontweight='bold')
    plt.ylabel(r"Spearman's $\rho$", fontweight='bold')
    plt.ylim(0.85, 1.01)
    plt.xticks(np.arange(0, 32, 4))
    
    plt.legend(loc='lower right', frameon=True, shadow=True)
    plt.tight_layout()
    plt.savefig("cma_correlation_trend.pdf", dpi=300, bbox_inches='tight')
    print("✅ Trendline plot generated: cma_correlation_trend.pdf")

if __name__ == "__main__":
    CACHE_PATH = "./cma_Log1p_Qwen3vl_stats_T768_V192.pt"
    generate_trend_plot(CACHE_PATH)
