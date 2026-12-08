from pathlib import Path
import numpy as np
import pandas as pd
import xgboost as xgb
HERE = Path(__file__).resolve().parent
OUT = HERE / 'output'
ZONE = HERE / 'data' / 'taxi_zone_lookup.csv'
panel = pd.read_parquet(OUT / 'panel_2023.parquet')
panel['date'] = pd.to_datetime(panel['date'])
z = pd.read_csv(ZONE)
zmap = dict(zip(z['LocationID'], z['Borough']))
smap = dict(zip(z['LocationID'], z['service_zone']))
dates = pd.date_range('2023-01-01', '2023-12-31', freq='D')
zset = sorted(panel['zone'].unique())
grid = pd.MultiIndex.from_product([dates, range(24), zset], names=['date', 'hour', 'zone']).to_frame(index=False)
p = grid.merge(panel, on=['date', 'hour', 'zone'], how='left')
p['trips'] = p['trips'].fillna(0).astype(int)
p['borough'] = p['zone'].map(zmap).fillna('UNKNOWN')
p['svc'] = p['zone'].map(smap).fillna('UNKNOWN')
p['dow'] = p['date'].dt.dayofweek
p['month'] = p['date'].dt.month
for d, n in [(1, 'lag1d'), (7, 'lag7d')]:
    lg = p[['date', 'hour', 'zone', 'trips']].copy()
    lg['date'] = lg['date'] + pd.Timedelta(days=d)
    p = p.merge(lg.rename(columns={'trips': n}), on=['date', 'hour', 'zone'], how='left')
X = pd.concat([p[['hour', 'dow', 'month', 'lag1d', 'lag7d']], pd.get_dummies(p['borough'], prefix='boro', dtype=float), pd.get_dummies(p['svc'], prefix='svc', dtype=float), pd.get_dummies(p['zone'], prefix='zone', dtype=float)], axis=1)
y = p['trips'].to_numpy()
tr = p['date'] < '2023-10-01'
m = xgb.XGBRegressor(n_estimators=300, max_depth=5, learning_rate=0.08, subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0, n_jobs=4, eval_metric='rmse', random_state=42)
m.fit(X[tr], y[tr])
rng = np.random.default_rng(0)
idx = rng.choice(np.where(~tr.values)[0], size=2000, replace=False)
Xs = X.iloc[idx]
f = m.predict(Xs)
booster = m.get_booster()
dm = xgb.DMatrix(Xs, feature_names=list(Xs.columns))
contrib = booster.predict(dm, pred_contribs=True)
sv = contrib[:, :-1]
phi0 = contrib[:, -1]
recon = phi0 + sv.sum(axis=1)
err = np.abs(recon - f)
rel = err / np.maximum(np.abs(f), 1e-09)
print(f'抽样 {len(idx):,} 格，特征 {Xs.shape[1]} 列')
print(f'模型输出范围 {f.min():.2f} – {f.max():.2f}')
print(f'最大绝对误差 {err.max():.2e}；平均 {err.mean():.2e}')
print(f'最大相对误差 {rel.max():.2e}')
print(f'误差 < 1e-6 的比例 {(err < 1e-06).mean() * 100:.2f}%')
pd.DataFrame({'f': f, 'recon': recon, 'abs_err': err}).to_csv(OUT / 'shap_additivity.csv', index=False)
import time
dm100 = xgb.DMatrix(Xs.iloc[:100], feature_names=list(Xs.columns))
t0 = time.perf_counter()
booster.predict(dm100, pred_contribs=True)
dt = (time.perf_counter() - t0) / 100
print(f'单格归因耗时约 {dt * 1000:.2f} ms（100 格平均）')
