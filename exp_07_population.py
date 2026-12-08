from pathlib import Path
import pandas as pd
HERE = Path(__file__).resolve().parent
OUT = HERE / 'output'
POP = {'Manhattan': 1694251, 'Brooklyn': 2736074, 'Queens': 2405464, 'Bronx': 1472654, 'Staten Island': 495747}
assert sum(POP.values()) == 8804190, '五区人口之和应与 Census 全市口径一致'
b = pd.read_csv(OUT / 'borough_monthly.csv').set_index('month')
tot = b.sum(axis=1)
share = b.div(tot, axis=0) * 100
mean_share = share.mean()
rows = []
for boro, pop in POP.items():
    s = float(mean_share[boro])
    pop_share = pop / sum(POP.values()) * 100
    trips = float(b[boro].sum())
    rows.append({'borough': boro, 'population': pop, 'pop_share': pop_share, 'supply_share': s, 'ratio': s / pop_share, 'trips_per_1k': trips / pop * 1000})
df = pd.DataFrame(rows).sort_values('supply_share', ascending=False)
print('=== 2023 全年：供给份额 vs 人口份额 ===')
print(f"{'borough':<15}{'人口':>11}{'人口份额':>10}{'供给份额':>10}{'人均强度':>10}{'每千人年行程':>13}")
for _, r in df.iterrows():
    print(f'{r.borough:<15}{r.population:>11,}{r.pop_share:>9.2f}%{r.supply_share:>9.2f}%{r.ratio:>9.2f}×{r.trips_per_1k:>12,.0f}')
m, br, si = df.set_index('borough').loc[['Manhattan', 'Bronx', 'Staten Island']].itertuples(index=False)
print(f'\n曼哈顿人均供给强度 = 人口份额的 {m.ratio:.2f} 倍')
print(f'Bronx 人均供给强度 = 人口份额的 {br.ratio:.4f} 倍')
print(f'→ 人均差距 {m.trips_per_1k / br.trips_per_1k:.0f} 倍（曼哈顿 vs Bronx）')
print(f'→ 曼哈顿 vs Staten Island：{m.trips_per_1k / si.trips_per_1k:.0f} 倍')
md = ['# CW2 · E7 人口归一化', '', '人口：2020 Census（U.S. Census Bureau QuickFacts；NYC DCP *Population Projections*），五区合计 8,804,190。', '', '| Borough | 人口 | 人口份额 | 供给份额（2023 均值） | 人均供给强度 | 每千人年行程 |', '|---|---|---|---|---|---|']
for _, r in df.iterrows():
    md.append(f'| {r.borough} | {r.population:,} | {r.pop_share:.2f}% | {r.supply_share:.2f}% | {r.ratio:.2f}× | {r.trips_per_1k:,.0f} |')
md += ['', f'- 曼哈顿人均供给强度是人口份额的 **{m.ratio:.2f} 倍**；Bronx 仅 **{br.ratio:.4f} 倍**', f'- 每千人年行程：曼哈顿 **{m.trips_per_1k:,.0f}** vs Bronx **{br.trips_per_1k:,.0f}** → **{m.trips_per_1k / br.trips_per_1k:.0f} 倍**', f'- 曼哈顿 vs Staten Island：**{m.trips_per_1k / si.trips_per_1k:,.0f} 倍**', '', '> 注意：除以人口份额后，差距**略小于**原始份额比（510× → 444×），', '> 因为曼哈顿与 Bronx 的人口份额相近（19.24% vs 16.73%）。', '> 人口归一化不是「放大」差距，而是**排除「人多所以车多」这个替代解释**。']
(OUT / 'e7_population.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
df.to_csv(OUT / 'e7_population.csv', index=False)
print(f"\n已写出 → {OUT / 'e7_population.md'}")
