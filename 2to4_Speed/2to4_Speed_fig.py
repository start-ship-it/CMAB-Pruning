import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

# ==========================================
# 1. Global Publication-Quality Style Configuration (White Background, No Grid)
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

# ==========================================
# 2. Empirical Speedup Benchmark Data (Merged Across Three Architectures)
# ==========================================
m_values = [1, 64, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536]

# 1. LLaVA-v1.6-Mistral-7B (GQA Architecture) Data
llava_mistral_data = {
    'qo': [
        0.03,
        0.05,
        0.10,
        0.17,
        0.34,
        0.66,
        1.33,
        1.84,
        1.68,
        1.58,
        1.54,
    ],
    'kv': [
        0.02,
        0.03,
        0.03,
        0.05,
        0.10,
        0.17,
        0.30,
        0.67,
        1.35,
        1.79,
        1.65,
    ],
    'up': [
        0.09,
        0.17,
        0.34,
        0.67,
        1.00,
        1.80,
        1.65,
        1.61,
        1.57,
        1.57,
        1.56,
    ],
    'down': [
        0.13,
        0.19,
        0.26,
        0.48,
        1.16,
        1.88,
        2.03,
        1.74,
        1.59,
        1.55,
        1.54,
    ],
}

# 2. LLaVA-1.5-7B (MHA Architecture) Data
llava15_data = {
    'qo': [
        0.03,
        0.05,
        0.10,
        0.17,
        0.29,
        0.65,
        1.32,
        1.81,
        1.65,
        1.58,
        1.55,
    ],
    'kv': [
        0.03,
        0.05,
        0.08,
        0.16,
        0.32,
        0.65,
        1.33,
        1.82,
        1.65,
        1.58,
        1.57,
    ],
    'up': [
        0.09,
        0.17,
        0.34,
        0.51,
        1.00,
        1.66,
        1.76,
        1.65,
        1.58,
        1.56,
        1.56,
    ],
    'down': [
        0.10,
        0.14,
        0.21,
        0.38,
        0.81,
        1.77,
        2.06,
        1.75,
        1.62,
        1.57,
        1.54,
    ],
}

# 3. Qwen3-VL-8B-Instruct (GQA Architecture) Data
qwen3_data = {
    'qo': [
        0.03,
        0.05,
        0.10,
        0.17,
        0.34,
        0.67,
        1.35,
        1.85,
        1.68,
        1.59,
        1.56,
    ],
    'kv': [
        0.02,
        0.03,
        0.03,
        0.05,
        0.10,
        0.17,
        0.34,
        0.68,
        1.39,
        1.79,
        1.63,
    ],
    'up': [
        0.10,
        0.17,
        0.35,
        0.67,
        1.00,
        1.66,
        1.77,
        1.64,
        1.57,
        1.57,
        1.56,
    ],
    'down': [
        0.11,
        0.16,
        0.23,
        0.43,
        1.01,
        1.92,
        2.08,
        1.77,
        1.63,
        1.59,
        1.57,
    ],
}


# ==========================================
# 3. Core Plotting Factory Function
# ==========================================
def plot_m_scaling_chart(data_dict, sub_caption, save_filename):
    """Unified plotting function to ensure consistent formatting and aspect ratios across all generated figures."""
    fig, ax = plt.subplots(figsize=(8.5, 6), dpi=300)

    # Plot the four core projection curves (consistent styling across all figures)
    ax.plot(
        m_values,
        data_dict['qo'],
        color='#d62728',
        marker='o',
        markersize=8,
        linewidth=2.5,
        label='q/o_proj',
    )
    ax.plot(
        m_values,
        data_dict['kv'],
        color='#1f77b4',
        marker='s',
        markersize=7,
        linewidth=2.5,
        label='k/v_proj',
    )
    ax.plot(
        m_values,
        data_dict['up'],
        color='#2ca02c',
        marker='^',
        markersize=8,
        linewidth=2.5,
        label='up/gate_proj',
    )
    ax.plot(
        m_values,
        data_dict['down'],
        color='#ff7f0e',
        marker='D',
        markersize=7,
        linewidth=2.5,
        label='down_proj',
    )

    # Add 1.0x break-even reference line
    ax.axhline(y=1.0, color='#808080', linestyle='--', linewidth=1.5, zorder=0)
    ax.text(
        x=1.2,
        y=1.03,
        s='Break-even Point (1.0x)',
        color='#505050',
        fontsize=11,
        fontweight='bold',
        zorder=5,
    )

    # Axis configuration
    ax.set_xscale('log', base=2)
    ax.set_xticks(m_values)
    ax.get_xaxis().set_major_formatter(ticker.ScalarFormatter())
    plt.xticks(rotation=45)

    # Y-axis label and range
    ax.set_ylabel('Speedup Ratio over Dense (x)', labelpad=10)
    ax.set_ylim(0, 2.3)

    # --- Layout: X-axis Label and Bottom Sub-caption ---
    ax.set_xlabel(
        r'Sequence Length / Arithmetic Intensity ($M$)',
        labelpad=10,
        fontweight='bold',
        fontsize=14,
    )

    # Floating sub-caption (positioned via ax.transAxes at y=-0.26 to avoid overlapping 45-degree rotated tick labels)
    ax.text(
        0.5,
        -0.26,
        sub_caption,
        transform=ax.transAxes,
        ha='center',
        va='top',
        fontsize=14,
        fontweight='normal',
        clip_on=False,
    )

    # Legend configuration
    ax.legend(
        loc='upper left',
        frameon=True,
        edgecolor='black',
        fontsize=11,
        fancybox=False,
        framealpha=1,
    )

    # Automatically adjust layout bounds to prevent clipping of the bottom sub-caption
    plt.tight_layout()

    # Export vector PDF figure
    plt.savefig(
        f'{save_filename}.pdf', format='pdf', bbox_inches='tight', pad_inches=0.1
    )
    plt.close()
    print(f'✅ Successfully generated vector figure: {save_filename}.pdf')


# ==========================================
# 4. Batch Execution
# ==========================================
if __name__ == '__main__':
    print('🚀 Merging benchmark data and generating 3 publication-quality M-Scaling vector figures...')

    # 1. Figure (a): LLaVA-v1.6-Mistral-7B (GQA Architecture)
    plot_m_scaling_chart(
        data_dict=llava_mistral_data,
        sub_caption='(a) LLaVA-v1.6-Mistral-7B (GQA Architecture)',
        save_filename='Fig_D1a_LLaVA_v16_Mistral_GQA',
    )

    # 2. Figure (b): LLaVA-1.5-7B (MHA Architecture)
    plot_m_scaling_chart(
        data_dict=llava15_data,
        sub_caption='(b) LLaVA-1.5-7B (MHA Architecture)',
        save_filename='Fig_5b_LLaVA15_MHA',
    )

    # 3. Standalone Figure: Qwen3-VL-8B-Instruct (GQA Architecture)
    plot_m_scaling_chart(
        data_dict=qwen3_data,
        sub_caption='Qwen3-VL-8B-Instruct (GQA Architecture)',
        save_filename='Fig_Qwen3_GQA_Only',
    )

    print('🎉 All tasks completed! Generated 3 standalone PDF vector figures with uniform formatting.')
