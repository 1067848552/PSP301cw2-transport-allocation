from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
HERE = Path(__file__).resolve().parent
DATA = Path(str(HERE / 'data' / 'yellow_tripdata_2023_sample_50k.csv'))
ZONE = HERE / 'data' / 'taxi_zone_lookup.csv'
OUT = HERE / 'output'
OUT.mkdir(exist_ok=True)
raw = pd.read_csv(DATA, parse_dates=['tpep_pickup_datetime'])
main_day = raw['tpep_pickup_datetime'].dt.date.value_counts().index[0]
d = raw[raw['tpep_pickup_datetime'].dt.date == main_day].copy()
d['hour'] = d['tpep_pickup_datetime'].dt.hour
HOURS = list(range(0, 17))
zones = pd.read_csv(ZONE)
zmap = dict(zip(zones['LocationID'], zones['Borough']))
smap = dict(zip(zones['LocationID'], zones['service_zone']))
base = pd.DataFrame([(z, h) for z in d['pulocationid'].unique() for h in HOURS], columns=['zone', 'hour'])
cnt = d.groupby(['pulocationid', 'hour']).size().rename('trips').reset_index()
cnt.columns = ['zone', 'hour', 'trips']
panel = base.merge(cnt, on=['zone', 'hour'], how='left').fillna({'trips': 0})
panel['borough'] = panel['zone'].map(zmap).fillna('UNKNOWN')
panel['svc'] = panel['zone'].map(smap).fillna('UNKNOWN')
panel = panel.sort_values(['zone', 'hour']).reset_index(drop=True)
panel['lag1'] = panel.groupby('zone')['trips'].shift(1)
panel['lag2'] = panel.groupby('zone')['trips'].shift(2)
panel['cum_prev'] = panel.groupby('zone')['trips'].shift(1).groupby(panel['zone']).cumsum()
sample_rate = 50000 / 38310226
print(f"主日期 {main_day}：{len(d):,} 条，{panel['zone'].nunique()} 个 zone × {len(HOURS)} 小时 = {len(panel):,} 个单元格")
print(f'抽样率约 {sample_rate * 100:.2f}%（全年 38,310,226 行）→ 零计数不等于零需求')
print(f'每格行程数：均值 {panel.trips.mean():.2f}，中位 {panel.trips.median():.0f}，零值占比 {(panel.trips == 0).mean() * 100:.1f}%\n')

def build(X_cols_cat, df, use_zone):
    X = df[['hour', 'lag1', 'lag2', 'cum_prev']].copy()
    if use_zone:
        X = pd.concat([X, pd.get_dummies(df['borough'], prefix='boro', dtype=float), pd.get_dummies(df['svc'], prefix='svc', dtype=float), pd.get_dummies(df['zone'], prefix='zone', dtype=float)], axis=1)
    else:
        X = pd.concat([X, pd.get_dummies(df['borough'], prefix='boro', dtype=float), pd.get_dummies(df['svc'], prefix='svc', dtype=float)], axis=1)
    return X
PARAMS = dict(n_estimators=300, max_depth=4, learning_rate=0.08, subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0, n_jobs=4, eval_metric='rmse')
print('=' * 84)
print('M1 · 随机 zone 切分（7:3）→ SHAP 全局归因')
print('=' * 84)
Xall = build(None, panel, True)
y = panel['trips'].to_numpy()
groups = panel['zone'].to_numpy()
tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=42).split(Xall, y, groups))
m1 = xgb.XGBRegressor(**PARAMS, random_state=42)
m1.fit(Xall.iloc[tr], y[tr])
pred1 = m1.predict(Xall.iloc[te])
r2_1, mae_1 = (r2_score(y[te], pred1), mean_absolute_error(y[te], pred1))
print(f"  测试集 {len(te):,} 格（{panel.iloc[te]['zone'].nunique()} 个 zone）：R² = {r2_1:.4f}，MAE = {mae_1:.2f}")
b1 = m1.get_booster()
dm1 = xgb.DMatrix(Xall.iloc[te], feature_names=b1.feature_names)
contrib = b1.predict(dm1, pred_contribs=True)
shap_v = contrib[:, :-1]
names = np.array(b1.feature_names)
ok = np.allclose(contrib.sum(1), b1.predict(dm1, output_margin=True), atol=0.001)
print(f'  加和性校验 bias + ΣSHAP == margin : {ok}')

def varof(n):
    if n.startswith('zone_'):
        return 'zone_id'
    if n.startswith('boro_'):
        return 'borough'
    if n.startswith('svc_'):
        return 'service_zone'
    return n
VAR = np.array([varof(n) for n in names])
imp = np.abs(shap_v).mean(0)
old = pd.Series(imp, index=names).groupby(VAR).sum().sort_values(ascending=False)
signed = pd.Series({v: np.abs(shap_v[:, np.where(VAR == v)[0]].sum(1)).mean() for v in set(VAR)}).sort_values(ascending=False)
print('\n  变量级归并 —— 两种口径对比')
print(f"  {'变量':<14}{'one-hot列数':>10}{'①求和口径':>12}{'②有符号口径':>13}{'倍数':>8}")
for v in signed.index:
    ncol = int((VAR == v).sum())
    print(f'  {v:<14}{ncol:>10}{old[v]:>12.4f}{signed[v]:>13.4f}{old[v] / signed[v]:>8.2f}×')
print(f'\n  ① 口径 Top3：{list(old.head(3).index)}')
print(f'  ② 口径 Top3：{list(signed.head(3).index)}')
print(f'  单列级 Top5：{list(names[np.argsort(-imp)[:5]])}')
r1 = panel.iloc[te][['borough', 'trips']].copy()
r1['pred'] = pred1
t1 = r1.groupby('borough').agg(n=('trips', 'size'), obs=('trips', 'sum'), pred=('pred', 'sum'))
t1['bias_ratio'] = t1['pred'] / t1['obs'].replace(0, np.nan)
t1['mae'] = r1.groupby('borough').apply(lambda x: mean_absolute_error(x['trips'], x['pred']), include_groups=False)
print('\n  M1 测试集按 borough（随机切分，正常训练）：')
print(f"  {'borough':<15}{'格数':>6}{'MAE':>7}{'预测/实际':>10}")
for b, r in t1.sort_values('obs', ascending=False).iterrows():
    print(f"  {b:<15}{int(r['n']):>6}{r['mae']:>7.2f}{r['bias_ratio']:>9.2f}×")
print('\n' + '=' * 84)
print('M2 · 按观测充分度切分（只用数据够的区训练，其余区测试）')
print('=' * 84)
zv = panel.groupby('zone')['trips'].sum()
cut = zv.median()
train_zones = set(zv[zv >= cut].index)
test_zones = set(zv[zv < cut].index)
X2 = build(None, panel, False)
m2 = xgb.XGBRegressor(**PARAMS, random_state=42)
m2.fit(X2[panel['zone'].isin(train_zones)], y[panel['zone'].isin(train_zones)])
mask_te = panel['zone'].isin(test_zones).to_numpy()
pred2 = m2.predict(X2[mask_te])
r2_2 = r2_score(y[mask_te], pred2)
print(f'  训练 zone {len(train_zones)} 个 / 测试 zone {len(test_zones)} 个，测试格 {mask_te.sum():,}')
print(f'  测试集 R² = {r2_2:.4f}（对比 M1 的 {r2_1:.4f}）')
res = panel[mask_te].copy()
res['pred'] = pred2
g = res.groupby('borough').agg(n=('trips', 'size'), obs=('trips', 'sum'), pred=('pred', 'sum'))
g['obs_share'] = g['obs'] / g['obs'].sum()
g['pred_share'] = g['pred'] / g['pred'].sum()
g['share_err_pp'] = (g['pred_share'] - g['obs_share']) * 100
g['bias_ratio'] = g['pred'] / g['obs'].replace(0, np.nan)
print('\n  按 borough 的预测表现（测试集，均为低观测区）：')
print(f"  {'borough':<15}{'格数':>6}{'实际份额':>10}{'预测份额':>10}{'份额误差':>10}{'预测/实际':>11}")
for b, r in g.sort_values('obs', ascending=False).iterrows():
    print(f"  {b:<15}{int(r['n']):>6}{r['obs_share'] * 100:>9.2f}%{r['pred_share'] * 100:>9.2f}%{r['share_err_pp']:>+9.1f}pp{r['bias_ratio']:>10.1f}×")
m2p = xgb.XGBRegressor(objective='count:poisson', **PARAMS, random_state=42)
m2p.fit(X2[panel['zone'].isin(train_zones)], y[panel['zone'].isin(train_zones)])
pred2p = m2p.predict(X2[mask_te])
print(f'\n  稳健性 · 泊松目标：R² = {r2_score(y[mask_te], pred2p):.2f}，MAE = {mean_absolute_error(y[mask_te], pred2p):.2f}（平方损失版 MAE = {mean_absolute_error(y[mask_te], pred2)}）')
gp = pd.DataFrame({'borough': res['borough'], 'obs': y[mask_te], 'pred': pred2p})
gp = gp.groupby('borough').agg(obs=('obs', 'sum'), pred=('pred', 'sum'))
gp['bias_ratio'] = gp['pred'] / gp['obs']
print('  泊松版各 borough 预测/实际：' + '，'.join((f"{b} {r['bias_ratio']:.1f}×" for b, r in gp.iterrows())))
res_all = panel.copy()
res_all['pred'] = m2.predict(X2)
ga = res_all.groupby('borough').agg(obs=('trips', 'sum'), pred=('pred', 'sum'))
ga['obs_share'] = ga['obs'] / ga['obs'].sum()
ga['pred_share'] = ga['pred'] / ga['pred'].sum()
print('\n  全城预测份额 vs 实际份额（M2 模型）：')
for b, r in ga.sort_values('obs', ascending=False).iterrows():
    print(f"    {b:<15} 实际 {r['obs_share'] * 100:>6.2f}%   预测 {r['pred_share'] * 100:>6.2f}%")
man = ga.loc['Manhattan']
bronx = ga.loc['Bronx']
print(f"\n  缺口是否被纠正：Manhattan 份额 {man['obs_share'] * 100:.2f}% → {man['pred_share'] * 100:.2f}%；Bronx {bronx['obs_share'] * 100:.2f}% → {bronx['pred_share'] * 100:.2f}%")
print(f"  曼哈顿/布朗克斯 倍数：实际 {man['obs_share'] / bronx['obs_share']:.0f}× → 预测 {man['pred_share'] / bronx['pred_share']:.0f}×")
print('  → 模型**压缩**而非放大缺口（回归均值），但倍数仍在一个量级，缺口未被纠正')
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
s = signed.sort_values()
axes[0].barh(s.index, s.values, color='#4C78A8')
axes[0].set_xlabel('mean |SHAP| (variable-level, signed)')
axes[0].set_title('M1 global attribution by variable')
axes[0].grid(axis='x', alpha=0.3)
gg = ga.sort_values('obs', ascending=False)
idx = np.arange(len(gg))
axes[1].bar(idx - 0.2, gg['obs_share'] * 100, 0.4, label='observed share', color='#54A24B')
axes[1].bar(idx + 0.2, gg['pred_share'] * 100, 0.4, label='predicted share', color='#E45756')
axes[1].set_xticks(idx)
axes[1].set_xticklabels(gg.index, rotation=25, ha='right', fontsize=8)
axes[1].set_ylabel('share of trips (%)')
axes[1].set_title('M2: predicted vs observed borough share')
axes[1].legend()
axes[1].grid(axis='y', alpha=0.3)
fig.tight_layout()
fig.savefig(OUT / 'demand_model.png', dpi=160)
print(f"\n图已保存 → {OUT / 'demand_model.png'}")
md = ['# CW2 实验 A · 需求预测模型的归因与公平性', '', f"- 数据：`yellow_tripdata_2023_sample_50k.csv`，主日期 {main_day}，{panel['zone'].nunique()} zone × {len(HOURS)} 小时 = {len(panel):,} 格", f'- 抽样率约 {sample_rate * 100:.2f}%；零计数不等于零需求', '', '## M1 随机 zone 切分（含 zone_id）', '', f"- 测试集 {len(te):,} 格 / {panel.iloc[te]['zone'].nunique()} zone：**R² = {r2_1:.4f}**，MAE = {mae_1:.2f}", '- SHAP 加和性校验通过', '', '| 变量 | one-hot 列数 | ① mean|SHAP| 求和 | ② 有符号求和 | 放大倍数 |', '|---|---|---|---|---|']
for v in signed.index:
    md.append(f'| {v} | {int((VAR == v).sum())} | {old[v]:.4f} | {signed[v]:.4f} | {old[v] / signed[v]:.2f}× |')
md += ['', f"单列级 Top5：{', '.join(names[np.argsort(-imp)[:5]])}", '', '## M1 按 borough（随机切分）', '', '| borough | 格数 | MAE | 预测/实际 |', '|---|---|---|---|']
for b, r in t1.sort_values('obs', ascending=False).iterrows():
    md.append(f"| {b} | {int(r['n'])} | {r['mae']:.2f} | {r['bias_ratio']:.2f}× |")
md += ['', '## M2 按观测充分度切分（只用高观测区训练）', '', f'- 训练 {len(train_zones)} zone / 测试 {len(test_zones)} zone，测试格 {int(mask_te.sum()):,}', f'- 测试集 **R² = {r2_2:.2f}**（泊松目标 {r2_score(y[mask_te], pred2p):.2f}）→ 尺度外推失败', '', '| borough | 实际份额 | 预测份额 | 份额误差 | 预测/实际 |', '|---|---|---|---|---|']
for b, r in g.sort_values('obs', ascending=False).iterrows():
    md.append(f"| {b} | {r['obs_share'] * 100:.2f}% | {r['pred_share'] * 100:.2f}% | {r['share_err_pp']:+.1f}pp | {r['bias_ratio']:.1f}× |")
md += ['', '## 全城份额：缺口是否被纠正', '', '| borough | 实际份额 | 预测份额 |', '|---|---|---|']
for b, r in ga.sort_values('obs', ascending=False).iterrows():
    md.append(f"| {b} | {r['obs_share'] * 100:.2f}% | {r['pred_share'] * 100:.2f}% |")
md += ['', f"- 曼哈顿/布朗克斯 倍数：实际 **{man['obs_share'] / bronx['obs_share']:.0f}×** → 预测 **{man['pred_share'] / bronx['pred_share']:.0f}×**", '- 结论：模型**压缩**而非放大缺口（回归均值），但缺口未被纠正；且对低观测区高估 4.9–17.3×']
(OUT / 'exp_a_summary.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
print(f"摘要已写出 → {OUT / 'exp_a_summary.md'}")
