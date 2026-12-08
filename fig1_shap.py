from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
HERE = Path(__file__).resolve().parent
OUT = HERE / 'output'
plt.rcParams['font.family'] = 'Tahoma'
VAL = {'lag1d': 16.43, 'lag7d': 9.7033, 'dow': 1.2004, 'zone_id': 1.4098, 'hour': 0.8465, 'month': 0.8078, 'service_zone': 0.3966, 'borough': 0.0677}
total = sum(VAL.values())
pct = {k: v / total * 100 for k, v in VAL.items()}
lag_sum = pct['lag1d'] + pct['lag7d']
others = sorted([(k, pct[k]) for k in VAL if k not in ('lag1d', 'lag7d')], key=lambda kv: kv[1])
LABEL = {'dow': 'day of week', 'zone_id': 'zone identity', 'hour': 'hour of day', 'month': 'month', 'service_zone': 'service zone', 'borough': 'borough'}
fig, ax = plt.subplots(figsize=(6.3, 2.75))
NAVY, STEEL, GRAY = ('#1f3b57', '#5b7fa6', '#c2c8d0')
y_lag = len(others)
ax.barh(y_lag, pct['lag1d'], height=0.6, color=NAVY, zorder=3)
ax.barh(y_lag, pct['lag7d'], left=pct['lag1d'], height=0.6, color=STEEL, zorder=3)
ax.text(pct['lag1d'] / 2, y_lag, f"lag1d  {pct['lag1d']:.1f}%", ha='center', va='center', fontsize=7.4, color='white', zorder=4)
ax.text(pct['lag1d'] + pct['lag7d'] / 2, y_lag, f"lag7d  {pct['lag7d']:.1f}%", ha='center', va='center', fontsize=7.4, color='white', zorder=4)
for i, (k, v) in enumerate(others):
    ax.barh(i, v, height=0.6, color=GRAY, zorder=3)
    ax.text(v + 1.2, i, f'{v:.1f}%', va='center', fontsize=7.4, color='0.3')
ax.set_yticks(list(range(len(others))) + [y_lag])
ax.set_yticklabels([LABEL[k] for k, _ in others] + ['lagged supply  (lag1d + lag7d)'], fontsize=8)
ax.get_yticklabels()[-1].set_fontweight('bold')
ax.text(lag_sum + 1.2, y_lag, f'{lag_sum:.1f}%', va='center', fontsize=8.6, fontweight='bold', color=NAVY)
ax.set_xlim(0, 100)
ax.set_ylim(-0.55, y_lag + 0.6)
ax.set_xlabel('Share of total attribution (%)', fontsize=8.5)
ax.tick_params(axis='both', labelsize=8, length=3, width=0.6)
ax.grid(axis='x', color='0.88', linewidth=0.5, zorder=0)
ax.set_axisbelow(True)
for s in ('top', 'right'):
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(OUT / 'fig1_shap_attribution.png', dpi=300, bbox_inches='tight')
print('saved', f"| lag1d {pct['lag1d']:.1f}  lag7d {pct['lag7d']:.1f}  合计 {lag_sum:.1f}")
