import matplotlib.pyplot as plt

# ==========================================
# 1. Global Style Configuration
# ==========================================
plt.rcParams.update({
    'font.size': 12,
    'axes.labelsize': 14,
    'axes.labelweight': 'bold',
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'legend.fontsize': 11,
    'axes.grid': False,
    'font.family': 'serif',
    'axes.linewidth': 1.2,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
})

# ------------------------------------------
# Global Unified Plotting Style Dictionary
# ------------------------------------------
STYLE_DICT = {
    'CMAB (Ours)': {
        'color': '#d62728',
        'marker': '*',
        'linestyle': '-',
        'linewidth': 1.5,
        'markersize': 8,
        'zorder': 10,
    },
    'RIA': {
        'color': '#1f77b4',
        'marker': 's',
        'linestyle': '-',
        'linewidth': 1.5,
        'markersize': 7,
    },
    'Wanda': {
        'color': '#2ca02c',
        'marker': '^',
        'linestyle': '-',
        'linewidth': 1.5,
        'markersize': 7,
    },
    'SparseGPT': {
        'color': '#ff7f0e',
        'marker': 'D',
        'linestyle': '-',
        'linewidth': 1.5,
        'markersize': 7,
    },
    'OWL': {
        'color': '#9467bd',
        'marker': 'o',
        'linestyle': '-',
        'linewidth': 1.5,
        'markersize': 7,
    },
    'ECoFLaP': {
        'color': '#8c564b',
        'marker': 'p',
        'linestyle': '-',
        'linewidth': 1.5,
        'markersize': 7,
    },
}

# ==========================================
# 2. Benchmark Data Preparation
# ==========================================
sparsities = [40, 50, 60, 65, 70]
x_labels = ['40%', '50%', '60%', '65%', '70%']

# LLaVA-1.5-7B: Rel_{ACC} (%)
data_llava15_acc = {
    'CMAB (Ours)': [96.91, 89.96, 73.43, 65.66, 30.71],
    'SparseGPT': [96.13, 90.40, 78.67, 70.21, 57.60],
    'Wanda': [97.28, 88.83, 74.32, 65.04, 31.65],
    'RIA': [96.96, 87.72, 73.78, 64.97, 31.59],
    'OWL': [93.73, 80.60, 63.79, 58.42, 22.99],
    'ECoFLaP': [94.68, 84.84, 69.77, 57.37, 11.56],
}

# LLaVA-1.5-7B: Rel_{PPL} (%)
data_llava15_ppl = {
    'CMAB (Ours)': [88.99, 79.80, 57.05, 36.49, 14.63],
    'SparseGPT': [84.49, 72.95, 54.61, 39.91, 20.04],
    'Wanda': [89.08, 79.22, 55.61, 34.04, 13.07],
    'RIA': [89.02, 77.92, 55.61, 32.79, 13.07],
    'OWL': [87.62, 74.37, 39.61, 22.60, 8.42],
    'ECoFLaP': [87.16, 69.32, 38.91, 22.78, 7.98],
}

# LLaVA-v1.6-Mistral-7B: Rel_{ACC} (%)
data_llava16_acc = {
    'CMAB (Ours)': [99.81, 97.32, 89.90, 79.24, 50.20],
    'SparseGPT': [97.97, 95.20, 83.80, 75.72, 55.77],
    'Wanda': [97.66, 95.00, 88.42, 77.45, 43.70],
    'RIA': [98.56, 95.25, 87.75, 78.45, 43.86],
    'OWL': [98.29, 89.34, 82.51, 55.49, 14.30],
    'ECoFLaP': [96.42, 93.11, 82.33, 58.87, 6.77],
}

# LLaVA-v1.6-Mistral-7B: Rel_{PPL} (%)
data_llava16_ppl = {
    'CMAB (Ours)': [93.38, 83.90, 60.60, 39.56, 15.82],
    'SparseGPT': [90.67, 80.99, 62.69, 48.26, 29.64],
    'Wanda': [93.36, 83.00, 56.50, 33.09, 12.81],
    'RIA': [92.34, 83.10, 56.54, 33.25, 12.40],
    'OWL': [91.90, 79.15, 49.56, 27.75, 13.76],
    'ECoFLaP': [86.85, 71.83, 38.11, 9.97, 3.55],
}

SUBPLOTS_CONFIG = [
    {
        'data_dict': data_llava15_acc,
        'ylabel': r'Rel$_{ACC}$ (%)',
        'sub_caption': r'(a) LLaVA-1.5-7B on Rel$_{ACC}$',
        'save_name': 'Fig_3a_Robustness_Rel_ACC',
        'y_limits': (0, 105),
        'legend_loc': 'lower left',
    },
    {
        'data_dict': data_llava15_ppl,
        'ylabel': r'Rel$_{PPL}$ (%)',
        'sub_caption': r'(b) LLaVA-1.5-7B on Rel$_{PPL}$',
        'save_name': 'Fig_3b_Robustness_Rel_PPL',
        'y_limits': (0, 105),
        'legend_loc': 'lower left',
    },
    {
        'data_dict': data_llava16_acc,
        'ylabel': r'Rel$_{ACC}$ (%)',
        'sub_caption': r'(c) LLaVA-v1.6-Mistral-7B on Rel$_{ACC}$',
        'save_name': 'Fig_3c_Robustness_Rel_ACC',
        'y_limits': (0, 105),
        'legend_loc': 'lower left',
    },
    {
        'data_dict': data_llava16_ppl,
        'ylabel': r'Rel$_{PPL}$ (%)',
        'sub_caption': r'(d) LLaVA-v1.6-Mistral-7B on Rel$_{PPL}$',
        'save_name': 'Fig_3d_Robustness_Rel_PPL',
        'y_limits': (0, 105),
        'legend_loc': 'lower left',
    },
]


# ==========================================
# 3. Plotting Functions
# ==========================================
def draw_on_axes(ax, data_dict, ylabel, sub_caption, y_limits=None, legend_loc='lower left'):
    """Draw a single metric curve panel onto the target matplotlib Axes."""
    for method, values in data_dict.items():
        if method in STYLE_DICT:
            ax.plot(sparsities, values, label=method, **STYLE_DICT[method])

    ax.set_ylabel(ylabel, fontweight='bold')
    if y_limits:
        ax.set_ylim(y_limits)

    ax.set_xlabel('Sparsity (%)', fontweight='bold', fontsize=14)
    ax.set_xticks(sparsities)
    ax.set_xticklabels(x_labels)

    ax.text(
        0.5,
        -0.18,
        sub_caption,
        transform=ax.transAxes,
        ha='center',
        va='top',
        fontsize=13,
        fontweight='normal',
        clip_on=False,
    )

    ax.legend(loc=legend_loc, frameon=True, edgecolor='black', framealpha=1, fontsize=10)


def plot_single_metric(cfg):
    """Export an individual subplot figure as PDF and PNG."""
    fig, ax = plt.subplots(figsize=(6, 5), dpi=120)
    draw_on_axes(
        ax=ax,
        data_dict=cfg['data_dict'],
        ylabel=cfg['ylabel'],
        sub_caption=cfg['sub_caption'],
        y_limits=cfg['y_limits'],
        legend_loc=cfg['legend_loc'],
    )
    plt.tight_layout()
    plt.savefig(f"{cfg['save_name']}.pdf", format='pdf', bbox_inches='tight', pad_inches=0.1)
    plt.savefig(f"{cfg['save_name']}.png", format='png', dpi=300, bbox_inches='tight', pad_inches=0.1)
    plt.close()


def plot_combined_grid(save_name='Fig_3_ABCD_Robustness'):
    """Export all four panels (a)-(d) into a combined 2x2 figure as PDF and PNG."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10), dpi=120)
    for ax, cfg in zip(axes.flat, SUBPLOTS_CONFIG):
        draw_on_axes(
            ax=ax,
            data_dict=cfg['data_dict'],
            ylabel=cfg['ylabel'],
            sub_caption=cfg['sub_caption'],
            y_limits=cfg['y_limits'],
            legend_loc=cfg['legend_loc'],
        )
    fig.subplots_adjust(hspace=0.42, wspace=0.28)
    plt.savefig(f'{save_name}.pdf', format='pdf', bbox_inches='tight', pad_inches=0.1)
    plt.savefig(f'{save_name}.png', format='png', dpi=300, bbox_inches='tight', pad_inches=0.1)
    plt.close()


# ==========================================
# 4. Execution
# ==========================================
if __name__ == '__main__':
    print('Generating figures for LLaVA-1.5-7B and LLaVA-v1.6-Mistral-7B...')

    for cfg in SUBPLOTS_CONFIG:
        plot_single_metric(cfg)

    plot_combined_grid('Fig_3_ABCD_Robustness')

    print('Done! Combined 2x2 figure and individual figures (a)-(d) have been generated.')
