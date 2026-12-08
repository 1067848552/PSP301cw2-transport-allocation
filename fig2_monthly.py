from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FixedLocator
HERE = Path(__file__).resolve().parent
OUT = HERE / 'output'
plt.rcParams['font.family'] = 'Tahoma'
b = pd.read_csv(OUT / 'borough_monthly.csv').set_index('month')
share = b[['Manhattan', 'Queens', 'Brooklyn', 'Bronx', 'Staten Island']].div(b.sum(axis=1), axis=0) * 100
x = list(range(1, 13))
STYLE = {'Manhattan': ('#1f3b57', '-', 'o'), 'Queens': ('#2a9d8f', '--', 's'), 'Brooklyn': ('#e9a13b', '-.', '^'), 'Bronx': ('#d1495b', ':', 'D'), 'Staten Island': ('#8d99ae', (0, (3, 1, 1, 1)), 'v')}
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.3, 2.9), gridspec_kw={'wspace': 0.3, 'width_ratios': [1, 1]})
for ax, names, ymax, yticks, tag in [(a1, ['Manhattan', 'Queens'], 100, [0, 25, 50, 75, 100], '(a)'), (a2, ['Brooklyn', 'Bronx'], 1.0, [0, 0.25, 0.5, 0.75, 1.0], '(b)')]:
    for n in names:
        c, ls, m = STYLE[n]
        y = share[n].to_numpy()
        ax.plot(x, y, color=c, linestyle=ls, marker=m, markersize=3.4, linewidth=1.3, clip_on=False, zorder=3)
        ax.text(12.4, y[-1], f' {n}\n {y.min():.2f}–{y.max():.2f}%', color=c, fontsize=7.0, va='center', ha='left', linespacing=1.35)
    ax.set_xlim(0.6, 17.5)
    ax.set_ylim(0, ymax)
    ax.set_yticks(yticks)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{v:g}'))
    ax.xaxis.set_major_locator(FixedLocator(x[::2]))
    ax.tick_params(axis='both', labelsize=7.8, length=3, width=0.6)
    ax.grid(axis='y', color='0.88', linewidth=0.5)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    title = '(a) high-share boroughs (0-100%)' if tag == '(a)' else '(b) low-share boroughs (0-1%)'
    ax.set_title(title, fontsize=7.8, pad=6)
a1.set_ylabel('Share of pickups (%)', fontsize=8.2)
a2.set_ylabel('Share of pickups (%)', fontsize=8.2)
a1.set_xlabel('Month of 2023 (every other month labelled)', fontsize=8.2)
a2.set_xlabel('Month of 2023 (every other month labelled)', fontsize=8.2)
fig.tight_layout()
fig.savefig(OUT / 'fig2_monthly_share.png', dpi=300, bbox_inches='tight')
print('saved | 面板刻度 (a) 0–100  (b) 0–1')
for n in ['Manhattan', 'Queens', 'Brooklyn', 'Bronx']:
    print(f'  {n:<12}{share[n].min():.3f} – {share[n].max():.3f}')
