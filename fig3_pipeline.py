from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
HERE = Path(__file__).resolve().parent
OUT = HERE / 'output'
plt.rcParams['font.family'] = 'Tahoma'
ROWS = [('stage', 'Raw trip records', '2023 · 38.3 M rows', None), ('gate', 'G1  Privacy gate', 'min k ≥ 5  ·  Data publisher', 'escalate granularity'), ('stage', 'Training and explanation layer', 'lag-based demand model', None), ('gate', 'G3  Explanation gate', 'top-4 stable  ·  Model owner', 're-score feature set'), ('stage', 'Allocation estimate', 'predicted share → coverage floor', None), ('gate', 'G2  Fairness gate', 'review > 10%  ·  block > 0.5 pp  ·  MLOps', 'manual review, recompute'), ('stage', 'Allocation executed', 'logged and published', None)]
MAIN_L, MAIN_R = (0.02, 0.6)
EXIT_L, EXIT_R = (0.66, 0.99)
H, STEP, Y0 = (0.088, 0.136, 0.972)
NAVY, GREY, RED, RED_FILL = ('#1f3b57', '#4a5563', '#a8555c', '#f7ebeb')
fig, ax = plt.subplots(figsize=(6.3, 4.5))
ax.set_xlim(0, 1)
ax.set_ylim(0.02, 1.0)
ax.axis('off')
ys = []
for i, (kind, title, detail, fail) in enumerate(ROWS):
    y = Y0 - i * STEP
    ys.append(y)
    if kind == 'gate':
        ax.add_patch(FancyBboxPatch((MAIN_L, y - H), MAIN_R - MAIN_L, H, boxstyle='round,pad=0,rounding_size=0.010', facecolor='white', edgecolor=NAVY, linewidth=1.25, zorder=3))
        ax.add_patch(FancyBboxPatch((MAIN_L + 0.004, y - H + 0.008), 0.008, H - 0.016, boxstyle='round,pad=0,rounding_size=0.002', facecolor=NAVY, edgecolor='none', zorder=4))
        ax.text(MAIN_L + 0.026, y - H * 0.32, title, fontsize=8.4, fontweight='bold', va='center', ha='left', zorder=5, color='#16293c')
        ax.text(MAIN_L + 0.026, y - H * 0.72, detail, fontsize=6.9, va='center', ha='left', zorder=5, color=GREY)
        ax.add_patch(FancyBboxPatch((EXIT_L, y - H * 0.8), EXIT_R - EXIT_L, H * 0.62, boxstyle='round,pad=0,rounding_size=0.010', facecolor=RED_FILL, edgecolor=RED, linewidth=0.8, linestyle=(0, (2.5, 1.5)), zorder=3))
        ax.text((EXIT_L + EXIT_R) / 2, y - H * 0.49, fail, fontsize=6.9, va='center', ha='center', color='#8a3f45', zorder=5)
        ax.add_patch(FancyArrowPatch((MAIN_R + 0.004, y - H * 0.49), (EXIT_L - 0.004, y - H * 0.49), arrowstyle='-|>', mutation_scale=6.5, linewidth=0.7, color=RED, linestyle=(0, (2.5, 1.5)), zorder=2))
        ax.text((MAIN_R + EXIT_L) / 2, y - H * 0.49 + 0.024, 'fail', fontsize=6.2, ha='center', va='bottom', color=RED)
    else:
        ax.add_patch(FancyBboxPatch((MAIN_L, y - H), MAIN_R - MAIN_L, H, boxstyle='round,pad=0,rounding_size=0.010', facecolor='#eef1f5', edgecolor='none', zorder=3))
        ax.text(MAIN_L + 0.02, y - H * 0.32, title, fontsize=8.2, va='center', ha='left', zorder=5)
        ax.text(MAIN_L + 0.02, y - H * 0.72, detail, fontsize=6.9, va='center', ha='left', zorder=5, color=GREY)
for i in range(len(ROWS) - 1):
    ax.add_patch(FancyArrowPatch(((MAIN_L + MAIN_R) / 2, ys[i] - H - 0.003), ((MAIN_L + MAIN_R) / 2, ys[i + 1] + 0.003), arrowstyle='-|>', mutation_scale=7, linewidth=0.7, color='#8a93a0', zorder=2))
fig.savefig(OUT / 'fig3_pipeline.png', dpi=300, bbox_inches='tight', facecolor='white')
print('saved:', OUT / 'fig3_pipeline.png')
