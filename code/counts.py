"""Anomaly counts by regime and type (mean over streams) and legitimate-repeat statistics.
Usage: python3 -I counts.py 1 2 3 4 5"""
import os
BASE = os.environ.get('M1_BASE', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW = os.environ.get('M1_RAW', os.path.join(BASE, 'raw'))
import sys, json
import numpy as np, pandas as pd
seeds = [int(s) for s in sys.argv[1:]]
frames, rep = [], []
for s in seeds:
    S = pd.read_parquet(f'{BASE}/data/stream_seed{s}.parquet',
                        columns=['date', 'regime', 'atype', 'y', 'dup_exact_30d', 'first_exact_repeat', 'vendor_new', 'same_amount_ever'])
    ev = S[S.date > '2023-09-30']
    neg = ev[ev.y == 0]
    rep.append({'seed': s, 'legit_exact_repeat_30d': float((neg.dup_exact_30d > 0).mean()),
                'legit_first_repeat': float(neg.first_exact_repeat.mean()), 'legit_new_vendor': float(neg.vendor_new.mean()),
                'dup_recurring_amount': float((np.expm1(ev[ev.atype == 'exact_dup'].same_amount_ever) >= 1.5).mean()),
                'dup_first_repeat': float(ev[ev.atype == 'exact_dup'].first_exact_repeat.mean()),
                'rows': len(S), 'anomalies': int(S.y.sum()), 'eval_anomalies': int(ev.y.sum()), 'eval_rows': len(ev)})
    c = S[S.y == 1].groupby(['regime', 'atype']).size().rename(s)
    frames.append(c)
C = pd.concat(frames, axis=1).fillna(0)
C['mean'] = C[seeds].mean(axis=1)
T = C['mean'].unstack(fill_value=0).round(0).astype(int)
T['Total'] = T.sum(axis=1); T.loc['Total'] = T.sum()
T.to_csv(BASE + '/results/anomaly_counts.csv')
json.dump(rep, open(BASE + '/results/stream_stats.json', 'w'), indent=1)
print(T.to_string()); print(pd.DataFrame(rep).to_string())
