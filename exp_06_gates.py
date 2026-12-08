from pathlib import Path
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, r2_score
HERE = Path(__file__).resolve().parent
OUT = HERE / 'output'
ZONE = HERE / 'data' / 'taxi_zone_lookup.csv'
panel = pd.read_parquet(OUT / 'panel_2023.parquet')
panel['date'] = pd.to_datetime(panel['date'])
z = pd.read_csv(ZONE)
zmap = dict(zip(z.LocationID, z.Borough))
smap = dict(zip(z.LocationID, z.service_zone))
dates = pd.date_range('2023-01-01', '2023-12-31', freq='D')
grid = pd.MultiIndex.from_product([dates, range(24), sorted(panel.zone.unique())], names=['date', 'hour', 'zone']).to_frame(index=False)
p = grid.merge(panel, on=['date', 'hour', 'zone'], how='left')
p['trips'] = p['trips'].fillna(0).astype(int)
p['borough'] = p['zone'].map(zmap).fillna('UNKNOWN')
p['svc'] = p['zone'].map(smap).fillna('UNKNOWN')
p['dow'] = p['date'].dt.dayofweek
p['month'] = p['date'].dt.month
for lag_days, name in [(1, 'lag1d'), (7, 'lag7d')]:
    lag = p[['date', 'hour', 'zone', 'trips']].copy()
    lag['date'] = lag['date'] + pd.Timedelta(days=lag_days)
    p = p.merge(lag.rename(columns={'trips': name}), on=['date', 'hour', 'zone'], how='left')
X = pd.concat([p[['hour', 'dow', 'month', 'lag1d', 'lag7d']], pd.get_dummies(p['borough'], prefix='boro', dtype=float), pd.get_dummies(p['svc'], prefix='svc', dtype=float), pd.get_dummies(p['zone'], prefix='zone', dtype=float)], axis=1)
y = p['trips'].to_numpy()
tr, te = ((p['date'] < '2023-10-01').to_numpy(), (p['date'] >= '2023-10-01').to_numpy())
PARAMS = dict(n_estimators=300, max_depth=5, learning_rate=0.08, subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0, n_jobs=4, eval_metric='rmse')
SEEDS = [0, 1, 2, 3, 42]
rng = np.random.default_rng(42)
idx_te = np.where(te)[0]
samp = rng.choice(idx_te, size=min(20000, len(idx_te)), replace=False)
res = {}
for seed in SEEDS:
    m = xgb.XGBRegressor(**PARAMS, random_state=seed)
    m.fit(X[tr], y[tr])
    pred = m.predict(X[te])
    d = p[te][['borough', 'trips']].copy()
    d['pred'] = pred
    g = d.groupby('borough').agg(obs=('trips', 'sum'), pred=('pred', 'sum'))
    g['bias'] = g['pred'] / g['obs']
    b = m.get_booster()
    dm = xgb.DMatrix(X.iloc[samp], feature_names=b.feature_names)
    sv = b.predict(dm, pred_contribs=True)[:, :-1]
    names = np.array(b.feature_names)
    var = np.array(['zone_id' if n.startswith('zone_') else 'borough' if n.startswith('boro_') else 'service_zone' if n.startswith('svc_') else n for n in names])
    imp = pd.Series(np.abs(sv).mean(0), index=names).groupby(var).sum()
    res[seed] = {'r2': r2_score(y[te], pred), 'mae': mean_absolute_error(y[te], pred), 'bias': g['bias'].to_dict(), 'top5': list(imp.sort_values(ascending=False).head(5).index)}
    print(f"seed {seed:>2}: R² {res[seed]['r2']:.4f}  MAE {res[seed]['mae']:.2f}  Top5 {res[seed]['top5']}", flush=True)
import json
stats = json.loads((OUT / 'privacy_hist.json').read_text(encoding='utf-8'))
print('\n' + '=' * 84)
print('G1 · 隐私门禁（要求 min k ≥ 5）')
print('=' * 84)
g1 = []
for name, label in [('min_zone_zone', '分钟 × zone × zone'), ('hour_zone_zone', '小时 × zone × zone'), ('hour_boro_boro', '小时 × borough × borough')]:
    s = stats[name]
    fired = s['min_k'] < 5
    print(f"  {label:<26} min k = {s['min_k']}  → {('❌ 触发' if fired else '✅ 通过')}  （若强制 k=5，需删 {s['pct_rows_deleted_for_k5'] * 100:.2f}% 行）")
    g1.append({'config': label, 'min_k': s['min_k'], 'fired': fired, 'delete_pct': s['pct_rows_deleted_for_k5'] * 100})
print('\n' + '=' * 84)
print('G2 · 公平门禁（任一 borough |预测/实际 − 1| > 10% 即阻断）')
print('=' * 84)
allb = sorted({b for s in res.values() for b in s['bias']})
rows = []
for b in allb:
    vals = [res[s]['bias'].get(b, np.nan) for s in SEEDS]
    dev = [abs(v - 1) * 100 for v in vals if v == v]
    over = sum((1 for d_ in dev if d_ > 10))
    rows.append({'borough': b, 'mean_bias': float(np.nanmean(vals)), 'max_dev_pct': float(np.nanmax(dev)) if dev else np.nan, 'seeds_over': over, 'systematic': over >= 4})
    print(f"  {b:<15} 平均预测/实际 {np.nanmean(vals):6.3f}×  最大偏差 {np.nanmax(dev):7.2f}%  超阈 {over}/{len(SEEDS)} 次  → {('系统性 ❌' if over >= 4 else '偶发 ⚠' if over else '✅')}")
print('\n' + '=' * 84)
print('G3 · 解释门禁（Top5 跨 5 个种子是否完全一致）')
print('=' * 84)
tops = [tuple(res[s]['top5']) for s in SEEDS]
uniq = set(tops)
jacc = set.intersection(*[set(t) for t in tops])
print(f'  不同 Top5 组合数：{len(uniq)} / {len(SEEDS)}')
print(f'  5 次共同进入 Top5 的变量：{sorted(jacc)}')
print(f"  → {('❌ 触发（需重评特征集）' if len(uniq) > 1 else '✅ 通过')}")
for s in SEEDS:
    print(f"    seed {s:>2}: {res[s]['top5']}")
md = ['# CW2 · E6 门禁回测', '', f'- 训练 2023-01–09，测试 2023-10–12（{int(te.sum()):,} 格），5 个随机种子', '', '## G1 隐私门禁（min k ≥ 5）', '', '| 发布粒度 | min k | 是否触发 | 强制 k=5 的删除成本 |', '|---|---|---|---|']
for r in g1:
    md.append(f"| {r['config']} | {r['min_k']} | {('触发' if r['fired'] else '通过')} | {r['delete_pct']:.2f}% |")
md += ['', '## G2 公平门禁（偏差 > 10%）', '', '| borough | 平均预测/实际 | 最大偏差 | 超阈次数（5 种子） | 判定 |', '|---|---|---|---|---|']
for r in rows:
    md.append(f"| {r['borough']} | {r['mean_bias']:.3f}× | {r['max_dev_pct']:.2f}% | {r['seeds_over']}/5 | {('系统性' if r['systematic'] else '偶发' if r['seeds_over'] else '通过')} |")
md += ['', '## G3 解释门禁（Top5 稳定性）', '', f'- 不同 Top5 组合：{len(uniq)} / {len(SEEDS)}', f"- 共同进入 Top5 的变量：{', '.join(sorted(jacc))}", f"- 判定：{('触发' if len(uniq) > 1 else '通过')}"]
md += ['', '## 各种子表现', '', '| seed | R² | MAE |', '|---|---|---|']
for s in SEEDS:
    md.append(f"| {s} | {res[s]['r2']:.4f} | {res[s]['mae']:.2f} |")
(OUT / 'gates_report.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
print(f"\n汇总 → {OUT / 'gates_report.md'}")
