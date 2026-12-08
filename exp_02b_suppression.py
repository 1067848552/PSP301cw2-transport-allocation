from glob import glob
from pathlib import Path
import pandas as pd
import pyarrow.parquet as pq
DATA = HERE.parent / 'data_full'
OUT = Path(__file__).resolve().parent / 'output'
z = pd.read_csv(str(HERE / 'data' / 'taxi_zone_lookup.csv'))
zmap = dict(zip(z.LocationID, z.Borough))
acc_total, acc_small = ({}, {})
for f in sorted(glob(str(DATA / '*.parquet'))):
    df = pq.read_table(f, columns=['tpep_pickup_datetime', 'PULocationID', 'DOLocationID']).to_pandas()
    df['h'] = df.tpep_pickup_datetime.dt.hour
    df['boro'] = df.PULocationID.map(zmap).fillna('UNKNOWN')
    for b, n in df.groupby('boro').size().items():
        acc_total[b] = acc_total.get(b, 0) + int(n)
    g = df.groupby(['h', 'PULocationID', 'DOLocationID'], observed=True).size()
    small = g[g < 5]
    if len(small):
        idx = small.index.to_frame(index=False)
        idx['n'] = small.to_numpy()
        idx['boro'] = idx.PULocationID.map(zmap).fillna('UNKNOWN')
        for b, n in idx.groupby('boro')['n'].sum().items():
            acc_small[b] = acc_small.get(b, 0) + int(n)
    del df, g, small
    print(f'{Path(f).stem}: 完成', flush=True)
t = pd.Series(acc_total).sort_values(ascending=False)
s = pd.Series(acc_small).reindex(t.index).fillna(0)
res = pd.DataFrame({'总行程': t, 'k5被删': s})
res['被删比例%'] = res['k5被删'] / res['总行程'] * 100
res['原份额%'] = res['总行程'] / res['总行程'].sum() * 100
res['删后份额%'] = (res['总行程'] - res['k5被删']) / (res['总行程'] - res['k5被删']).sum() * 100
print('\n=== k=5 抑制的行政区归属（QI = 小时 × 上车区 × 下车区）===')
print(res.round(3).to_string())
print(f"\n全城删除比例 {res['k5被删'].sum() / res['总行程'].sum() * 100:.2f}%")
if 'Bronx' in res.index and 'Manhattan' in res.index:
    print(f"Bronx 被删比例 {res.loc['Bronx', '被删比例%']:.2f}% vs Manhattan {res.loc['Manhattan', '被删比例%']:.2f}%  → 相差 {res.loc['Bronx', '被删比例%'] / max(res.loc['Manhattan', '被删比例%'], 1e-09):.1f} 倍")
    print(f"删后 Manhattan 份额：{res.loc['Manhattan', '原份额%']:.2f}% → {res.loc['Manhattan', '删后份额%']:.2f}%")
res.to_csv(OUT / 'suppression_by_boro.csv')
print(f"\n已写出 → {OUT / 'suppression_by_boro.csv'}")
