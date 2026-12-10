import warnings

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from matplotlib.ticker import FormatStrFormatter

# Suppress font warnings
warnings.filterwarnings("ignore", category=UserWarning)

# ==========================================
# 1. Global Style Configuration (Publication-Quality Standards)
# ==========================================
plt.rcParams.update({
    "font.size": 12,
    "axes.labelsize": 14,
    "axes.labelweight": "bold",
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 11,
    "axes.grid": False,
    "font.family": "serif",
    "axes.linewidth": 1.2,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

# ==========================================
# 2. Data Loading
# ==========================================
data_path = "./llava-1.5-7b-cma-50-tracked/cma_comprehensive_records.pt"
try:
    records = torch.load(data_path, map_location="cpu", weights_only=False)
    print(f"✅ Successfully loaded comprehensive tracking records ({len(records)} entries).")
except Exception as e:
    print(f"❌ Failed to load tracking records. Please check the file path: {e}")
    exit()


def get_record(layer_idx, module_suffix):
    prefix = f"layer_{layer_idx}_"
    for k in records.keys():
        if k.startswith(prefix) and k.endswith(module_suffix):
            return records[k]
    return None


# =====================================================================
# Plotting Module 1: (a) Channel-Level Feature Evolution
# =====================================================================
def plot_authentic_feature_evolution(layer_idx=15, module_name="v_proj"):
    print(f"🔍 Plotting Figure (a): Channel-level feature evolution (Layer {layer_idx} {module_name})...")
    pkg = get_record(layer_idx, module_name)
    if not pkg:
        return

    num_channels = 400
    raw_v = pkg["raw_vision_rms"].numpy()[:num_channels]
    raw_t = pkg["raw_text_rms"].numpy()[:num_channels]
    log_v = pkg["log1p_vision"].numpy()[:num_channels]
    log_t = pkg["log1p_text"].numpy()[:num_channels]
    norm_v = pkg["norm_vision"].numpy()[:num_channels]
    norm_t = pkg["norm_text"].numpy()[:num_channels]

    fig, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=True)

    axes[0].plot(raw_v, label="Vision (Raw)", color="#1f77b4", linewidth=1.5, alpha=0.9)
    axes[0].plot(raw_t, label="Text (Raw)", color="#d62728", linewidth=1.5, alpha=0.8)
    axes[0].set_title(f"Phase 1: Raw Activation Disparity (Layer {layer_idx})", fontweight="bold")
    axes[0].set_ylabel("Absolute RMS Magnitude", fontweight="bold")

    # Format Y-axis ticks for the first subplot (1.0 - 4.0)
    axes[0].set_ylim(0, 4.5)
    axes[0].set_yticks([1.0, 2.0, 3.0, 4.0])
    axes[0].yaxis.set_major_formatter(FormatStrFormatter("%.1f"))

    axes[1].plot(log_v, label="Vision (Log1p)", color="#1f77b4", linewidth=1.5, alpha=0.9)
    axes[1].plot(log_t, label="Text (Log1p)", color="#d62728", linewidth=1.5, alpha=0.8)
    axes[1].set_title("Phase 2: After Log1p Smoothing", fontweight="bold")
    axes[1].set_ylabel("Log1p Magnitude", fontweight="bold")

    axes[2].plot(norm_v, label="Vision (Norm)", color="#1f77b4", linewidth=1.5, alpha=0.9)
    axes[2].plot(norm_t, label="Text (Norm)", color="#d62728", linewidth=1.5, alpha=0.8)
    axes[2].set_title("Phase 3: After Infinity Norm Alignment", fontweight="bold")
    axes[2].set_ylabel("Relative Space [0, 1]", fontweight="bold")

    for ax in axes:
        ax.legend(loc="upper right", frameon=True, edgecolor="black")
        ax.grid(True, linestyle=":", alpha=0.4)

    axes[-1].set_xlabel("True Physical Channel Index", fontweight="bold")
    axes[-1].text(
        0.5,
        -0.30,
        "(a) Channel-level activation alignment and modality decoupling (Layer 15).",
        transform=axes[-1].transAxes,
        ha="center",
        va="top",
        fontsize=14,
        fontweight="normal",
        clip_on=False,
    )

    plt.tight_layout()
    plt.savefig(
        "authentic_fig1_channel_spikes.pdf",
        format="pdf",
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.02,
    )
    plt.close()


# =====================================================================
# Plotting Module 2: (b) Variance Contrast Mechanism
# =====================================================================
def plot_variance_contrast_mechanism(target_module="o_proj"):
    print(f"🔍 Plotting Figure (b): Modality variance contrast analysis ({target_module})...")
    layers = 32
    depths = list(range(layers))

    var_v_list, var_t_list, delta_sigma_list = [], [], []
    for i in depths:
        pkg = get_record(i, target_module)
        if pkg:
            var_v_list.append(pkg["var_v"])
            var_t_list.append(pkg["var_t"])
            delta_sigma_list.append(pkg["delta_sigma"])
        else:
            var_v_list.append(0)
            var_t_list.append(0)
            delta_sigma_list.append(0)

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(14, 9), sharex=True, gridspec_kw={"height_ratios": [1.5, 1]}
    )

    ax1.plot(depths, var_v_list, color="#1f77b4", label=r"Vision Variance ($\sigma_v^2$)", linewidth=2)
    ax1.fill_between(depths, var_v_list, alpha=0.2, color="#1f77b4")
    ax1.plot(depths, var_t_list, color="#d62728", label=r"Text Variance ($\sigma_t^2$)", linewidth=2)
    ax1.fill_between(depths, var_t_list, alpha=0.2, color="#d62728")
    ax1.set_ylabel("Normalized Variance", fontweight="bold")
    ax1.set_title("Micro-Level Modality Specificity in Output Projection", pad=10, fontweight="bold")
    ax1.legend(loc="upper left", frameon=True, edgecolor="black")

    # Format Y-axis tick labels to 3 decimal places
    ax1.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))

    colors = ["#1f77b4" if val > 0 else "#d62728" for val in delta_sigma_list]
    ax2.bar(depths, delta_sigma_list, color=colors, alpha=0.8, edgecolor="black", linewidth=0.5)
    ax2.axhline(0, color="black", linewidth=1.5)

    ax2.set_xlabel("Transformer Layer Depth", fontweight="bold")
    ax2.set_ylabel(r"Variance Contrast ($\Delta\sigma$)", fontweight="bold")
    ax2.set_title("Directional Lever (Vision Dominant > 0, Text Dominant < 0)", pad=10, fontweight="bold")

    # Format Y-axis tick labels to 3 decimal places
    ax2.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))

    ax2.text(
        0.5,
        -0.30,
        "(b) Layer-wise micro-level modality specificity and directional variance lever.",
        transform=ax2.transAxes,
        ha="center",
        va="top",
        fontsize=14,
        fontweight="normal",
        clip_on=False,
    )

    plt.tight_layout()
    plt.savefig(
        "exp_fig1_variance_contrast.pdf",
        format="pdf",
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.02,
    )
    plt.close()


# =====================================================================
# Plotting Module 3: (c) Layer-Wise Routing Oscillation Dynamics
# =====================================================================
def plot_authentic_it_cmg_drivers(target_module="o_proj"):
    print(f"🔍 Plotting Figure (c): Layer-wise routing oscillation dynamics ({target_module})...")
    layers = 32
    depths = list(range(layers))

    E_l_list, js_list, lambda_list = [], [], []

    for i in depths:
        pkg = get_record(i, target_module)
        if pkg:
            E_l_list.append(pkg["E_l"])
            js_list.append(pkg["js_div"])
            lambda_list.append(pkg["lambda_l"])
        else:
            E_l_list.append(0)
            js_list.append(0)
            lambda_list.append(0)

    fig, axes = plt.subplots(2, 1, figsize=(14, 9), sharex=True)

    ax1 = axes[0]
    color_e = "#d62728"
    ax1.plot(
        depths,
        E_l_list,
        color=color_e,
        marker="D",
        markersize=6,
        linewidth=1.5,
        label=r"Macro-Energy ($E_l$)",
    )
    ax1.set_ylabel(r"Energy Term ($E_l$)", color=color_e, fontweight="bold")
    ax1.tick_params(axis="y", labelcolor=color_e)
    ax1.axhline(0, color="black", linestyle="--", alpha=0.8, linewidth=1.5)

    ax2 = ax1.twinx()
    color_l = "#2ca02c"
    ax2.plot(
        depths,
        lambda_list,
        color=color_l,
        marker="o",
        markersize=6,
        linestyle="-",
        linewidth=1.5,
        label=r"Vision Ratio ($\lambda$)",
    )
    ax2.set_ylabel(r"Vision Routing Ratio ($\lambda$)", color=color_l, fontweight="bold")
    ax2.tick_params(axis="y", labelcolor=color_l)
    axes[0].set_title("Depth Dynamics of Macro-Energy vs. Routing Ratio", fontweight="bold")

    ax3 = axes[1]
    color_js = "#9467bd"
    ax3.bar(
        depths,
        js_list,
        color=color_js,
        alpha=0.7,
        label=r"JS Divergence ($D_{JS}$)",
        edgecolor="black",
        linewidth=0.5,
    )
    ax3.plot(depths, js_list, color="black", marker="x", markersize=5, linewidth=1.0)

    ax3.set_xlabel("Transformer Layer Depth", fontweight="bold")
    ax3.set_ylabel(r"JS Divergence ($D_{JS}$)", fontweight="bold")
    ax3.grid(True, linestyle=":", alpha=0.4)
    axes[1].set_title("Modality Distribution Discrepancy (JS Divergence)", fontweight="bold")

    ax3.text(
        0.5,
        -0.30,
        r"(c) Depth dynamics of macro-energy, routing ratio ($\lambda$), and JS divergence.",
        transform=ax3.transAxes,
        ha="center",
        va="top",
        fontsize=14,
        fontweight="normal",
        clip_on=False,
    )

    plt.tight_layout()
    plt.savefig(
        "authentic_fig2_depth_oscillation.pdf",
        format="pdf",
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.02,
    )
    plt.close()


# =====================================================================
# Plotting Module 4: High-Contrast Global Routing Matrix Heatmap
# =====================================================================
def plot_authentic_routing_matrix():
    print("🔍 Plotting Figure 4: Global vision routing matrix...")
    layers = 32
    modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    heatmap_data = np.zeros((len(modules), layers))

    for i in range(layers):
        for j, mod in enumerate(modules):
            pkg = get_record(i, mod)
            if pkg:
                heatmap_data[j, i] = pkg["lambda_l"]

    # Maintain wide aspect ratio
    plt.figure(figsize=(16, 6))

    ax = sns.heatmap(
        heatmap_data,
        cmap="coolwarm",
        annot=True,
        fmt=".2f",
        annot_kws={"size": 8, "family": "serif"},
        linewidths=1,
        linecolor="black",
        xticklabels=[f"{i}" for i in range(layers)],
        yticklabels=modules,
        cbar_kws={"label": r"Vision Routing Ratio ($\lambda$)"},
    )

    cbar = ax.collections[0].colorbar
    cbar.ax.yaxis.label.set_fontweight("bold")
    cbar.ax.yaxis.label.set_fontsize(14)

    plt.title(r"Global Vision Routing Matrix ($\lambda$)", pad=15, fontweight="bold")
    plt.xlabel("Transformer Layer Depth", fontweight="bold")
    plt.ylabel("Network Modules", fontweight="bold")
    plt.yticks(rotation=0)

    plt.tight_layout()
    plt.savefig("authentic_fig3_pixel_matrix.pdf", format="pdf", dpi=300)
    plt.close()


if __name__ == "__main__":
    print("🚀 Generating all 4 publication-quality vector figures...")
    plot_authentic_feature_evolution()
    plot_variance_contrast_mechanism()
    plot_authentic_it_cmg_drivers()
    plot_authentic_routing_matrix()
    print("✨ Generation completed! All vector PDF figures have been saved.")
