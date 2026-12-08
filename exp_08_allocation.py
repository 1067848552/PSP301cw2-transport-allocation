from pathlib import Path
import numpy as np
import pandas as pd
import xgboost as xgb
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
X = p[['hour', 'dow', 'month', 'lag1d', 'lag7d']].copy()
X = pd.concat([X, pd.get_dummies(p['borough'], prefix='boro', dtype=float), pd.get_dummies(p['svc'], prefix='svc', dtype=float), pd.get_dummies(p['zone'], prefix='zone', dtype=float)], axis=1)
y = p['trips'].to_numpy()
PARAMS = dict(n_estimators=300, max_depth=5, learning_rate=0.08, subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0, n_jobs=4, eval_metric='rmse')
tr = p['date'] < '2023-10-01'
m = xgb.XGBRegressor(**PARAMS, random_state=42)
m.fit(X[tr], y[tr])
pred = m.predict(X[~tr])
test = p[~tr][['borough']].copy()
test['pred'] = pred
agg = test.groupby('borough')['pred'].sum().sort_values(ascending=False)
print('测试期预测总需求按 borough：')
print((agg / agg.sum() * 100).round(3).to_string(), '\n')
BORO = ['Manhattan', 'Queens', 'Brooklyn', 'Bronx', 'Staten Island']
POP = {'Manhattan': 1694251, 'Brooklyn': 2736074, 'Queens': 2405464, 'Bronx': 1472654, 'Staten Island': 495747}
pop_tot = sum(POP.values())
pops = pd.Series({b: POP[b] / pop_tot for b in BORO})
s = agg.reindex(BORO).fillna(0) / agg.reindex(BORO).fillna(0).sum()
s = s / s.sum()
print('现状（五区内部归一）vs 人口份额：')
print(pd.DataFrame({'pred_share': s * 100, 'pop_share': pops * 100}).round(3).to_string(), '\n')

def allocate(X_floor):
    floor = X_floor * pops
    deficit = (floor - s).clip(lower=0)
    need = deficit.sum()
    if need <= 0:
        return s.copy()
    rich = (s - floor).clip(lower=0)
    if rich.sum() <= 0:
        return floor / floor.sum()
    return (s + deficit - need * rich / rich.sum()).clip(lower=0)
rows = []
for Xf in [0.0, 0.25, 0.4, 0.5, 0.6, 0.75, 1.0]:
    a = allocate(Xf)
    rows.append({'X': Xf, **{b: a[b] * 100 for b in BORO}, 'max_gap_pp': (a - pops).abs().max() * 100, 'tvd_vs_pred': 0.5 * (a - s).abs().sum()})
res = pd.DataFrame(rows)
res.to_csv(OUT / 'allocation_sim.csv', index=False)
pd.set_option('display.width', 200)
print(res.round(2).to_string(index=False))
print('\n合计份额校验（应为 100）：', res[BORO].sum(axis=1).round(4).tolist())
