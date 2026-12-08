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

def build(df):
    X = df[['hour', 'dow', 'month', 'lag1d', 'lag7d']].copy()
    return pd.concat([X, pd.get_dummies(df['borough'], prefix='boro', dtype=float), pd.get_dummies(df['svc'], prefix='svc', dtype=float), pd.get_dummies(df['zone'], prefix='zone', dtype=float)], axis=1)
y = p['trips'].to_numpy()
tr = p['date'] < '2023-10-01'
m = xgb.XGBRegressor(n_estimators=300, max_depth=5, learning_rate=0.08, subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0, n_jobs=4, eval_metric='rmse', random_state=42)
m.fit(build(p)[tr], y[tr])
te = p[~tr].copy()
OUTER = ['Bronx', 'Brooklyn', 'Staten Island']
BORO = ['Manhattan', 'Queens', 'Brooklyn', 'Bronx', 'Staten Island']
base = m.predict(build(te))
base_s = pd.Series(base).groupby(te['borough'].values).sum()
base_s = base_s.reindex(BORO).fillna(0) / base_s.reindex(BORO).fillna(0).sum() * 100
print('基准预测份额（五区归一）：')
print(base_s.round(3).to_string(), '\n')
rows = []
for k in [1, 2, 5, 10]:
    t = te.copy()
    if k != 1:
        mask = t['borough'].isin(OUTER)
        t.loc[mask, 'lag1d'] = t.loc[mask, 'lag1d'] * k
        t.loc[mask, 'lag7d'] = t.loc[mask, 'lag7d'] * k
    pr = m.predict(build(t))
    s = pd.Series(pr).groupby(t['borough'].values).sum()
    s = s.reindex(BORO).fillna(0) / s.reindex(BORO).fillna(0).sum() * 100
    outer = s[OUTER].sum()
    rows.append({'k': k, **{b: s[b] for b in BORO}, 'outer_total': outer, 'outer_vs_base': outer / base_s[OUTER].sum()})
res = pd.DataFrame(rows)
res.to_csv(OUT / 'lag_counterfactual.csv', index=False)
pd.set_option('display.width', 200)
print(res.round(3).to_string(index=False))
print('\n外区合计基准：', round(base_s[OUTER].sum(), 3), '%')
