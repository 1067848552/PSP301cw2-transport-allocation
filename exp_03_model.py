from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, r2_score
HERE = Path(__file__).resolve().parent
OUT = HERE / 'output'
ZONE = HERE / 'data' / 'taxi_zone_lookup.csv'
panel = pd.read_parquet(OUT / 'panel_2023.parquet')
panel['date'] = pd.to_datetime(panel['date'])
zones = pd.read_csv(ZONE)
zmap = dict(zip(zones['LocationID'], zones['Borough']))
smap = dict(zip(zones['LocationID'], zones['service_zone']))
dates = pd.date_range('2023-01-01', '2023-12-31', freq='D')
zset = sorted(panel['zone'].unique())
grid = pd.MultiIndex.from_product([dates, range(24), zset], names=['date', 'hour', 'zone']).to_frame(index=False)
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
print(f'面板补齐：{len(p):,} 格（{len(dates)} 天 × 24 小时 × {len(zset)} zone）')
print(f'零值占比 {(p.trips == 0).mean() * 100:.1f}%；日均行程 {p.trips.sum() / len(dates):,.0f}\n')

def features(df, use_zone=True):
    X = df[['hour', 'dow', 'month', 'lag1d', 'lag7d']].copy()
    X = pd.concat([X, pd.get_dummies(df['borough'], prefix='boro', dtype=float), pd.get_dummies(df['svc'], prefix='svc', dtype=float)], axis=1)
    if use_zone:
        X = pd.concat([X, pd.get_dummies(df['zone'], prefix='zone', dtype=float)], axis=1)
    return X
PARAMS = dict(n_estimators=300, max_depth=5, learning_rate=0.08, subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0, n_jobs=4, eval_metric='rmse')
y = p['trips'].to_numpy()
print('=' * 86)
print('E3 · 时间外推：训练 2023-01–09，测试 2023-10–12')
print('=' * 86)
tr_m = p['date'] < '2023-10-01'
te_m = ~tr_m
Xall = features(p, True)
m = xgb.XGBRegressor(**PARAMS, random_state=42)
m.fit(Xall[tr_m], y[tr_m])
pred = m.predict(Xall[te_m])
print(f'  测试 {te_m.sum():,} 格：R² = {r2_score(y[te_m], pred):.4f}，MAE = {mean_absolute_error(y[te_m], pred):.2f}')
res = p[te_m][['date', 'borough', 'trips']].copy()
res['pred'] = pred
mon = res.assign(m=res['date'].dt.month).groupby('m').apply(lambda x: pd.Series({'MAE': mean_absolute_error(x.trips, x.pred), 'R2': r2_score(x.trips, x.pred) if x.trips.var() > 0 else np.nan, 'pred_obs': x.pred.sum() / x.trips.sum()}), include_groups=False)
print('\n  按月：')
for mth, r in mon.iterrows():
    print(f'    {mth:>2} 月  MAE {r.MAE:>6.2f}  R² {r.R2:>6.3f}  预测/实际 {r.pred_obs:.3f}')
gb = res.groupby('borough').agg(n=('trips', 'size'), obs=('trips', 'sum'), pred=('pred', 'sum'))
gb['bias'] = gb['pred'] / gb['obs']
gb['obs_share'] = gb['obs'] / gb['obs'].sum()
gb['pred_share'] = gb['pred'] / gb['pred'].sum()
print('\n  按 borough（测试期）：')
print(f"  {'borough':<15}{'格数':>9}{'实际份额':>10}{'预测份额':>10}{'预测/实际':>10}")
for b_, r in gb.sort_values('obs', ascending=False).iterrows():
    print(f'  {b_:<15}{int(r.n):>9,}{r.obs_share * 100:>9.2f}%{r.pred_share * 100:>9.2f}%{r.bias:>9.3f}×')
print('\n' + '=' * 86)
print('E5 · SHAP 归因（测试集抽样 40,000 格）')
print('=' * 86)
rng = np.random.default_rng(42)
idx_te = np.where(te_m)[0]
samp = rng.choice(idx_te, size=min(40000, len(idx_te)), replace=False)
Xs, ys = (Xall.iloc[samp], y[samp])
b = m.get_booster()
dm = xgb.DMatrix(Xs, feature_names=b.feature_names)
contrib = b.predict(dm, pred_contribs=True)
ok = np.allclose(contrib.sum(1), b.predict(dm, output_margin=True), atol=0.001)
print(f'  加和性校验：{ok}')
sv = contrib[:, :-1]
names = np.array(b.feature_names)

def varof(n):
    for pre, v in (('zone_', 'zone_id'), ('boro_', 'borough'), ('svc_', 'service_zone')):
        if n.startswith(pre):
            return v
    return n
VAR = np.array([varof(n) for n in names])
imp = np.abs(sv).mean(0)
old = pd.Series(imp, index=names).groupby(VAR).sum().sort_values(ascending=False)
signed = pd.Series({v: np.abs(sv[:, VAR == v].sum(1)).mean() for v in set(VAR)}).sort_values(ascending=False)
print(f"\n  {'变量':<14}{'列数':>5}{'①求和':>10}{'②有符号':>10}{'倍数':>7}")
for v in signed.index:
    print(f'  {v:<14}{int((VAR == v).sum()):>5}{old[v]:>10.4f}{signed[v]:>10.4f}{old[v] / signed[v]:>7.2f}×')
print(f'\n  ② 口径 Top5：{list(signed.head(5).index)}')
print('\n' + '=' * 86)
print('E4 · 空间外推：只用高观测区训练，低观测区测试（全年）')
print('=' * 86)
zv = p.groupby('zone')['trips'].sum()
cut = zv.median()
hi, lo = (set(zv[zv >= cut].index), set(zv[zv < cut].index))
X2 = features(p, False)
m2 = xgb.XGBRegressor(**PARAMS, random_state=42)
tr2 = p['zone'].isin(hi)
te2 = p['zone'].isin(lo)
m2.fit(X2[tr2], y[tr2])
pred2 = m2.predict(X2[te2])
print(f'  训练 {len(hi)} zone / 测试 {len(lo)} zone，测试 {te2.sum():,} 格')
print(f'  R² = {r2_score(y[te2], pred2):.4f}（对比 E3 的 {r2_score(y[te_m], pred):.4f}）')
g2 = pd.DataFrame({'b': p.loc[te2, 'borough'], 'obs': y[te2], 'pred': pred2})
g2 = g2.groupby('b').agg(obs=('obs', 'sum'), pred=('pred', 'sum'))
g2['bias'] = g2['pred'] / g2['obs']
print('  各 borough 预测/实际：' + '，'.join((f'{b_} {r.bias:.2f}×' for b_, r in g2.iterrows())))
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
s = signed.sort_values()
axes[0].barh(s.index, s.values, color='#4C78A8')
axes[0].set_xlabel('mean |SHAP| (variable-level, signed)')
axes[0].set_title('E5: full-year 2023 attribution')
axes[0].grid(axis='x', alpha=0.3)
gg = gb.sort_values('obs', ascending=False)
xi = np.arange(len(gg))
axes[1].bar(xi - 0.2, gg.obs_share * 100, 0.4, label='observed', color='#54A24B')
axes[1].bar(xi + 0.2, gg.pred_share * 100, 0.4, label='predicted', color='#E45756')
axes[1].set_xticks(xi)
axes[1].set_xticklabels(gg.index, rotation=25, ha='right', fontsize=8)
axes[1].set_ylabel('share of trips (%)')
axes[1].set_title('E3: Oct–Dec prediction vs actual')
axes[1].legend()
axes[1].grid(axis='y', alpha=0.3)
fig.tight_layout()
fig.savefig(OUT / 'exp_03_model.png', dpi=160)
print(f"\n图 → {OUT / 'exp_03_model.png'}")
