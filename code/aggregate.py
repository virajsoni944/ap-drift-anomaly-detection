"""Aggregate per-seed result files into the tables used in the manuscript.

Usage: python3 -I aggregate.py [--tag main] [--seeds 1 2 3 4 5]
Writes results/tables_{tag}.json and CSV tables.
"""
import os
BASE = os.environ.get('M1_BASE', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW = os.environ.get('M1_RAW', os.path.join(BASE, 'raw'))
import json, argparse, glob
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('--tag', default='main')
ap.add_argument('--seeds', type=int, nargs='+', default=[1, 2, 3, 4, 5])
ap.add_argument('--suffix', default='')
args = ap.parse_args()
R = os.path.join(BASE, 'results') + '/'

runs = {s: json.load(open(f'{R}res_{args.tag}_seed{s}.json')) for s in args.seeds}
models = list(runs[args.seeds[0]]['models'])

def ms(vals):
    a = np.array(vals, float)
    return float(a.mean()), float(a.std(ddof=1)) if len(a) > 1 else 0.0

out = {'tag': args.tag, 'seeds': args.seeds,
       'n_eval': ms([r['n_eval'] for r in runs.values()]), 'n_pos': ms([r['n_pos'] for r in runs.values()]),
       'loss_total': ms([r['loss_total'] for r in runs.values()]), 'overall': {}, 'regime': {}, 'type': {}}
rows = []
for m in models:
    o = {}
    for k in ['precision', 'recall', 'f1', 'false_hold_rate', 'pr_auc', 'tp', 'fp', 'holds',
              'prevented', 'held_legit', 'review_cost', 'delay_cost', 'net']:
        o[k] = ms([runs[s]['models'][m][k] for s in args.seeds])
    out['overall'][m] = o
    rows.append([m] + [f'{o[k][0]:.3f} ± {o[k][1]:.3f}' for k in ['precision', 'recall', 'f1', 'pr_auc']]
                + [f'{o["false_hold_rate"][0]*100:.3f}', f'{o["prevented"][0]/1e6:.1f} ± {o["prevented"][1]/1e6:.1f}',
                   f'{o["net"][0]/1e6:.1f} ± {o["net"][1]/1e6:.1f}'])
    out['regime'][m] = {g: {k: ms([runs[s]['models'][m]['by_regime'][g][k] for s in args.seeds])
                            for k in ['precision', 'recall', 'f1', 'pr_auc']}
                        for g in runs[args.seeds[0]]['models'][m]['by_regime']}
    out['type'][m] = {t: ms([runs[s]['models'][m]['by_type'].get(t, np.nan) for s in args.seeds])
                      for t in runs[args.seeds[0]]['models'][m]['by_type']}
pd.DataFrame(rows, columns=['model', 'precision', 'recall', 'F1', 'PR-AUC', 'false-hold %', 'prevented $M', 'net $M']
             ).to_csv(f'{R}table_overall_{args.tag}{args.suffix}.csv', index=False)

# drift detection for Online LR + ADWIN: an alarm can respond to a drift only after post-drift
# labels are released (drift date + label delay); count the first alarm in the 60 days after that.
INJECTED = {'D1': '2024-04-01', 'D2': '2025-01-01', 'D3': '2025-10-01'}
NATURAL = {'FY2025': '2024-07-01', 'FY2026': '2025-07-01'}
det = {k: [] for k in list(INJECTED) + list(NATURAL)}; n_alarms = []; unexplained = []
for s in args.seeds:
    r = runs[s]; delay = r['delay']; al = [pd.Timestamp(a) for a in r['models']['Online LR + ADWIN']['alarms']]
    n_alarms.append(len(al)); used = set()
    for k, dp in {**INJECTED, **NATURAL}.items():
        lo = pd.Timestamp(dp) + pd.Timedelta(days=delay); hi = lo + pd.Timedelta(days=60)
        hit = [a for a in al if lo <= a <= hi]
        det[k].append((hit[0] - pd.Timestamp(dp)).days if hit else None)
        used.update(hit)
    unexplained.append(len([a for a in al if a not in used]))
out['detection'] = {k: {'detected': sum(v is not None for v in vals), 'of': len(vals),
                        'days_from_drift': ms([v for v in vals if v is not None]) if any(v is not None for v in vals) else None,
                        'per_seed': vals} for k, vals in det.items()}
out['alarms_per_run'] = ms(n_alarms); out['alarms_outside_windows'] = ms(unexplained)
out['alarm_lists'] = {s: runs[s]['models']['Online LR + ADWIN']['alarms'] for s in args.seeds}

# review-cost / hold-cost sensitivity of net benefit (recomputed from stored counts)
sens = {}
for m in models:
    for rc in [10, 25, 50, 100]:
        for hd in [2, 5, 10]:
            v = [runs[s]['models'][m]['prevented'] - rc * runs[s]['models'][m]['holds']
                 - 0.05 * hd / 365 * runs[s]['models'][m]['held_legit'] for s in args.seeds]
            sens[f'{m}|{rc}|{hd}'] = ms(v)
out['cost_sensitivity'] = sens
json.dump(out, open(f'{R}tables_{args.tag}{args.suffix}.json', 'w'), indent=1)

print(pd.read_csv(f'{R}table_overall_{args.tag}{args.suffix}.csv').to_string(index=False))
print('\nrecall by regime (mean)')
print(pd.DataFrame({m: {g: round(v['recall'][0], 3) for g, v in out['regime'][m].items()} for m in models}).T.to_string())
print('\nF1 by regime (mean)')
print(pd.DataFrame({m: {g: round(v['f1'][0], 3) for g, v in out['regime'][m].items()} for m in models}).T.to_string())
print('\nrecall by type (mean)')
print(pd.DataFrame({m: {t: round(v[0], 3) for t, v in out['type'][m].items()} for m in models}).T.to_string())
print('\ndetection', json.dumps(out['detection'], indent=0))
print('alarms per run', out['alarms_per_run'], 'outside windows', out['alarms_outside_windows'])

# paired differences across seeds (same stream, same budget)
def paired(a, b, k='f1'):
    d = [runs[s]['models'][a][k] - runs[s]['models'][b][k] for s in args.seeds]
    return {'mean': float(np.mean(d)), 'min': float(np.min(d)), 'max': float(np.max(d)), 'n_pos': int(sum(x > 0 for x in d))}
P = {}
pairs = [('Adaptive random forest (ADWIN)', 'Online logistic regression'),
         ('Online LR + ADWIN', 'Online logistic regression'),
         ('Online logistic regression', 'Logistic regression (monthly retrain)'),
         ('Logistic regression (monthly retrain)', 'Logistic regression (static)'),
         ('Logistic regression (static)', 'Rules'), ('Rules', 'Isolation Forest (static)'),
         ('Logistic regression (monthly retrain, 180-day window)', 'Logistic regression (monthly retrain)'),
         ('Online logistic regression', 'Logistic regression (monthly retrain, 180-day window)'),
         ('Adaptive random forest (ADWIN)', 'Logistic regression (monthly retrain, 180-day window)')]
pairs = [(a, b) for a, b in pairs if a in models and b in models]
for a, b in pairs:
    for k in ['f1', 'recall', 'pr_auc', 'net']:
        P[f'{a} - {b}|{k}'] = paired(a, b, k)
out['paired'] = P

# recall shortly after the sudden (D2) and gradual (D3) drifts, from weekly counts
W = pd.concat([pd.read_csv(f'{R}weekly_{args.tag}_seed{s}.csv').assign(seed=s) for s in args.seeds])
W['week'] = pd.to_datetime(W['week'])
win = {'D2 weeks 1-4': ('2024-12-30', '2025-01-27'), 'D2 weeks 5-12': ('2025-01-27', '2025-03-24'),
       'R3 after week 12': ('2025-03-24', '2025-09-29'),
       'D3 Oct-Dec 2025': ('2025-09-29', '2025-12-29'), 'R4 Jan-Jun 2026': ('2025-12-29', '2026-07-01'),
       'R1 eval': ('2023-10-02', '2024-04-01'), 'R2': ('2024-04-01', '2024-12-30')}
WR = {}
for m in models:
    g = W[W.model == m]
    for k, (a, b) in win.items():
        h = g[(g.week >= a) & (g.week < b)].groupby('seed')[['tp', 'pos']].sum()
        WR[f'{m}|{k}'] = ms((h.tp / h.pos).values)
out['windows'] = WR
json.dump(out, open(f'{R}tables_{args.tag}{args.suffix}.json', 'w'), indent=1)
print('\npaired F1 differences')
for k, v in P.items():
    if k.endswith('|f1'): print(f"{k:90s} mean {v['mean']:+.3f} range [{v['min']:+.3f}, {v['max']:+.3f}] positive {v['n_pos']}/{len(args.seeds)}")
print('\nwindow recall')
print(pd.DataFrame({m: {k: round(WR[f'{m}|{k}'][0], 3) for k in win} for m in models}).T.to_string())
