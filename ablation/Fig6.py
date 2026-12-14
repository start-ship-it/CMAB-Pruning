import matplotlib.pyplot as plt

# ==========================================
# 1. Global Style Configuration (Publication-Quality Standards)
# ==========================================
plt.rcParams.update({
    'font.size': 13,
    'axes.labelsize': 15,
    'axes.labelweight': 'bold',
    'xtick.labelsize': 13,
    'ytick.labelsize': 13,
    'axes.grid': False,          # Pure white background, no grid
    'font.family': 'serif',      # Serif font
    'axes.linewidth': 1.5,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
})

# ==========================================
# 2. Extracted Ablation Study Data
# ==========================================
ANCHOR_VAL = 1.0  # Baseline reference anchor for controlled variables

# (1) Gamma (γ) data
gamma_x = [0.5, 1.0, 1.5, 2.0]
gamma_pope = [66.83, 70.50, 67.17, 63.00]
gamma_lambda = [0.3133, 0.2223, 0.1303, 0.0658]

# (2) Omega (ω) data
omega_x = [0, 1.0, 2.0, 3.0, 4.0, 5.0]
omega_pope = [68.17, 70.50, 67.17, 67.67, 67.00, 67.10]
omega_lambda = [0.2219, 0.2223, 0.2227, 0.2231, 0.2235, 0.2239]

# (3) T0 data
t0_x = [0.5, 1.0, 1.5, 2.0]
t0_pope = [66.50, 70.50, 67.50, 69.00]
t0_lambda = [0.1056, 0.2223, 0.2941, 0.3384]

# Pack datasets and layout configurations (legend for T0 placed at lower right)
datasets = [
    {
        'x': gamma_x,
        'pope': gamma_pope,
        'lambda': gamma_lambda,
        'xlabel': r'Decoupling smoothing coefficient ($\gamma$)',
        'ticks': [0.5, 1.0, 1.5, 2.0],
        'filename': 'Fig_3a_Ablation_Gamma',
        'legend_loc': 'upper right',  # Downward trend; upper right has open space
    },
    {
        'x': omega_x,
        'pope': omega_pope,
        'lambda': omega_lambda,
        'xlabel': r'Divergence balancing coefficient ($\omega$)',
        'ticks': [0, 1, 2, 3, 4, 5],
        'filename': 'Fig_3b_Ablation_Omega',
        'legend_loc': 'upper right',  # Relatively flat trend; upper right has open space
    },
    {
        'x': t0_x,
        'pope': t0_pope,
        'lambda': t0_lambda,
        'xlabel': r'Base temperature coefficient ($T_0$)',
        'ticks': [0.5, 1.0, 1.5, 2.0],
        'filename': 'Fig_3c_Ablation_T0',
        'legend_loc': 'lower right',  # Upward trend toward top-right; lower right has open space
    },
]

# ==========================================
# 3. Generate Three Dual-Y-Axis Figures (With Embedded Legends)
# ==========================================
color_pope = '#d62728'    # Classic red
color_lambda = '#2ca02c'  # Classic green

for data in datasets:
    # Compact aspect ratio tailored for a 1x3 horizontal layout
    fig, ax1 = plt.subplots(figsize=(5.8, 4.5), dpi=150)

    # --- Primary Y-Axis (POPE) ---
    line1, = ax1.plot(
        data['x'],
        data['pope'],
        color=color_pope,
        marker='*',
        linestyle='-',
        linewidth=2.5,
        markersize=12,
        label='POPE Score',
    )
    ax1.tick_params(axis='y', labelcolor=color_pope)
    ax1.set_ylim(62, 72)  # Unified POPE axis range

    # --- Secondary Y-Axis (Balance Factor) ---
    ax2 = ax1.twinx()
    line2, = ax2.plot(
        data['x'],
        data['lambda'],
        color=color_lambda,
        marker='o',
        linestyle='--',
        linewidth=2.5,
        markersize=8,
        label=r'$\lambda_{16-31}$',
    )
    ax2.tick_params(axis='y', labelcolor=color_lambda)
    ax2.set_ylim(0.05, 0.35)  # Unified Lambda axis range

    # --- X-Axis Configuration ---
    ax1.set_xlabel(data['xlabel'], fontweight='bold')
    ax1.set_xticks(data['ticks'])

    # --- Optimal Baseline Reference Anchor ---
    ax1.axvline(x=ANCHOR_VAL, color='#808080', linestyle=':', linewidth=2, zorder=0)
    ax1.axvspan(
        ANCHOR_VAL - 0.1 * (max(data['x']) - min(data['x'])),
        ANCHOR_VAL + 0.1 * (max(data['x']) - min(data['x'])),
        color='#e0e0e0',
        alpha=0.4,
        zorder=0,
    )

    # --- Embedded Legend ---
    lines = [line1, line2]
    labels = [l.get_label() for l in lines]
    ax1.legend(
        lines,
        labels,
        loc=data['legend_loc'],
        frameon=True,
        edgecolor='black',
        fontsize=12,
        framealpha=0.9,  # Slight opacity to avoid visual collision
    )

    plt.tight_layout()

    # Save high-resolution vector PDF
    plt.savefig(f"{data['filename']}.pdf", format='pdf', bbox_inches='tight', pad_inches=0.1)
    plt.close()

print("✅ Legend positions updated! The legend for T0 has been moved to the lower right.")
```[cite: 47]
