import gc
import json
from glob import glob
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
HERE = Path(__file__).resolve().parent
DATA = HERE.parent / 'data_full'
ZONE = HERE / 'data' / 'taxi_zone_lookup.csv'
OUT = HERE / 'output'
OUT.mkdir(exist_ok=True)
COLS = ['tpep_pickup_datetime', 'PULocationID', 'DOLocationID', 'fare_amount', 'trip_distance', 'passenger_count']
zones = pd.read_csv(ZONE)
zmap = dict(zip(zones['LocationID'], zones['Borough']))
audit, boro, panel = ([], [], [])
HIST = {k: {} for k in ('min_zone_zone', 'hour_zone_zone', 'hour_boro_boro')}
META = {k: {'groups': 0, 'rows': 0, 'min_k': None} for k in HIST}
exact_seconds_total, rows_total = (0, 0)
for f in sorted(glob(str(DATA / '*.parquet'))):
    month = Path(f).stem.replace('yellow_tripdata_', '')
    t = pq.read_table(f, columns=COLS)
    df = t.to_pandas()
    del t
    ts = df['tpep_pickup_datetime']
    pu, do = (df['PULocationID'], df['DOLocationID'])
    audit.append({'month': month, 'rows': len(df), 'ts_min': ts.min(), 'ts_max': ts.max(), 'neg_fare': int((df['fare_amount'] < 0).sum()), 'zero_dist': int((df['trip_distance'] == 0).sum()), 'zero_pax': int((df['passenger_count'] == 0).sum()), 'null_pax': int(df['passenger_count'].isna().sum()), 'hours_covered': int(ts.dt.hour.nunique()), 'days_covered': int(ts.dt.date.nunique()), 'dist_p99': float(df['trip_distance'].quantile(0.99))})
    b = pu.map(zmap).fillna('UNKNOWN').value_counts()
    boro.append({'month': month, **{k: int(v) for k, v in b.items()}})
    base = pd.DataFrame({'t_min': ts.dt.floor('min').to_numpy(), 't_hour': ts.dt.hour.to_numpy(), 'pu': pu.to_numpy(), 'do': do.to_numpy(), 'pb': pu.map(zmap).fillna('UNKNOWN').to_numpy(), 'db': do.map(zmap).fillna('UNKNOWN').to_numpy()})
    specs = {'min_zone_zone': ['t_min', 'pu', 'do'], 'hour_zone_zone': ['t_hour', 'pu', 'do'], 'hour_boro_boro': ['t_hour', 'pb', 'db']}
    for name, cols_ in specs.items():
        sizes = base.groupby(cols_, observed=True).size()
        vc = sizes.value_counts()
        h = HIST[name]
        for s, c in vc.items():
            h[int(s)] = h.get(int(s), 0) + int(c)
        META[name]['groups'] += int(len(sizes))
        META[name]['rows'] += int(sizes.sum())
        m = int(sizes.min())
        META[name]['min_k'] = m if META[name]['min_k'] is None else min(META[name]['min_k'], m)
        del sizes, vc
        gc.collect()
    del base
    exact_seconds_total += int(ts.nunique())
    rows_total += len(df)
    p = pd.DataFrame({'date': ts.dt.strftime('%Y-%m-%d'), 'hour': ts.dt.hour, 'zone': pu})
    panel.append(p.groupby(['date', 'hour', 'zone'], observed=True).size().rename('trips').reset_index())
    del df, p, ts, pu, do
    gc.collect()
    print(f"{month}: {audit[-1]['rows']:>9,} 行，{audit[-1]['days_covered']} 天，{audit[-1]['hours_covered']} 个整点", flush=True)
pd.DataFrame(audit).to_csv(OUT / 'audit_monthly.csv', index=False)
pd.DataFrame(boro).fillna(0).to_csv(OUT / 'borough_monthly.csv', index=False)
panel_df = pd.concat(panel, ignore_index=True)
panel_df.to_parquet(OUT / 'panel_2023.parquet', index=False)
stats = {'rows_total': rows_total, 'exact_second_unique': exact_seconds_total}
for name, h in HIST.items():
    g = META[name]['groups']
    unique = h.get(1, 0)
    del_k5 = int(sum((s * c for s, c in h.items() if s < 5)))
    stats[name] = {'groups': g, 'rows': META[name]['rows'], 'min_k': META[name]['min_k'], 'unique_groups': unique, 'unique_ratio': unique / g if g else None, 'rows_in_groups_lt5': del_k5, 'pct_rows_deleted_for_k5': del_k5 / META[name]['rows'] if META[name]['rows'] else None, 'hist_top': dict(sorted(h.items())[:8])}
(OUT / 'privacy_hist.json').write_text(json.dumps(stats, indent=1, ensure_ascii=False), encoding='utf-8')
print('\n=== 汇总 ===')
print(f'总行数 {rows_total:,}（官方 2023 口径 38,310,226）')
print(f"面板 {len(panel_df):,} 行 → {OUT / 'panel_2023.parquet'}")
print(f'秒级唯一时间戳 {exact_seconds_total:,}（占 {exact_seconds_total / rows_total * 100:.2f}%）')
for name, s in stats.items():
    if name in ('rows_total', 'exact_second_unique'):
        continue
    print(f"{name:<16} 组数 {s['groups']:>12,}  唯一组占比 {s['unique_ratio'] * 100:6.2f}%  min k {s['min_k']:>2}  k=5 需删 {s['pct_rows_deleted_for_k5'] * 100:5.2f}%")
