"""Figures for the manuscript.

Figure 1: weekly recall (4-week rolling, mean over seeds) for the adaptive and static models.
Figure 2: injected anomalies per week by type (one stream realisation).
Usage: python3 -I figures.py [--tag main] [--seeds 1 2 3 4 5] [--stream-seed 1]
"""
import os
BASE = os.environ.get('M1_BASE', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW = os.environ.get('M1_RAW', os.path.join(BASE, 'raw'))
import argparse
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

ap = argparse.ArgumentParser()
ap.add_argument('--tag', default='main')
ap.add_argument('--seeds', type=int, nargs='+', default=[1, 2, 3, 4, 5])
ap.add_argument('--stream-seed', type=int, default=1)
args = ap.parse_args()
R = os.path.join(BASE, 'results') + '/'
TEXT, TEXT2, GRID = '#191919', '#666666', '#e4e4e4'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.edgecolor': TEXT2, 'axes.labelcolor': TEXT,
                     'xtick.color': TEXT2, 'ytick.color': TEXT2, 'axes.spines.top': False, 'axes.spines.right': False})
DRIFT = [('2024-04-01', 'D1: prior drift'), ('2024-07-01', 'FY2025'), ('2025-01-01', 'D2: sudden'),
         ('2025-07-01', 'FY2026'), ('2025-10-01', 'D3: gradual')]

def drift_lines(ax, ytext):
    for d, lab in DRIFT:
        injected = lab.startswith('D')
        ax.axvline(pd.Timestamp(d), color=TEXT2 if injected else '#9c9c9c', lw=1, ls='--' if injected else ':', zorder=1)
        ax.text(pd.Timestamp(d) + pd.Timedelta(days=4), ytext, lab, fontsize=7.5, color=TEXT2, va='top', rotation=90)

# ---------------------------------------------------------------- Figure 1 (recall timeline, two panels)
W = pd.concat([pd.read_csv(f'{R}weekly_{args.tag}_seed{s}.csv').assign(seed=s) for s in args.seeds])
W['week'] = pd.to_datetime(W['week'])
SHORT = [('2024-04-01', 'D1'), ('2024-07-01', 'FY25'), ('2025-01-01', 'D2'), ('2025-07-01', 'FY26'), ('2025-10-01', 'D3')]
PANELS = [('(a) Batch learners', [
              ('Logistic regression (static)', 'Static LR', '#257de0', (0, (1, 1.5)), None),
              ('Logistic regression (monthly retrain)', 'Monthly LR, all history', '#f47230', (0, (4, 2)), None),
              ('Logistic regression (monthly retrain, 180-day window)', 'Monthly LR, 180-day window', '#00b894', '-', None)]),
          ('(b) Online learners', [
              ('Online logistic regression', 'Online LR', '#6a4ce2', '-', None),
              ('Online LR + ADWIN', 'Online LR + ADWIN', '#f2a600', (0, (6, 2, 1, 2)), None),
              ('Adaptive random forest (ADWIN)', 'Adaptive random forest', '#ee7fac', '-', 'o')])]
fig, axes = plt.subplots(2, 1, figsize=(7.0, 5.6), dpi=300, sharex=True)
for ax, (ptitle, series) in zip(axes, PANELS):
    for name, lab, col, ls, mk in series:
        g = W[W.model == name].sort_values('week')
        p = g.groupby('week')[['tp', 'pos']].sum().rolling(4, min_periods=4).sum()   # pooled over streams
        rec = (p.tp / p.pos).dropna()
        ax.plot(rec.index, rec.values, color=col, lw=2 if ls == '-' else 1.6, ls=ls, label=lab,
                marker=mk, markevery=8, markersize=4, markeredgecolor='white', markeredgewidth=0.6, zorder=3)
    ax.set_ylim(0, 1.0); ax.set_ylabel('Recall (4-week rolling)')
    ax.grid(axis='y', color=GRID, lw=0.6); ax.set_axisbelow(True)
    for d, lab in SHORT:
        ax.axvline(pd.Timestamp(d), color=TEXT2 if lab.startswith('D') else '#9c9c9c', lw=1,
                   ls='--' if lab.startswith('D') else ':', zorder=1)
        ax.text(pd.Timestamp(d), 1.015, lab, transform=ax.get_xaxis_transform(), ha='center', va='bottom',
                fontsize=7.5, color=TEXT2)
    ax.set_title(ptitle, loc='left', fontsize=9, color=TEXT, pad=14)
    leg = ax.legend(loc='upper left', frameon=True, fontsize=7.5, ncol=3, handlelength=3, framealpha=1, borderpad=0.3)
    leg.get_frame().set_edgecolor('none'); leg.set_zorder(5)
axes[1].xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
axes[1].xaxis.set_major_formatter(mdates.DateFormatter('%b\n%Y'))
fig.tight_layout(); fig.savefig(f'{R}fig3_recall_timeline_{args.tag}.png', bbox_inches='tight'); plt.close(fig)

# ---------------------------------------------------------------- Figure 2
S = pd.read_parquet(f'{BASE}/data/stream_seed{args.stream_seed}.parquet', columns=['date', 'y', 'atype'])
S = S[S.y == 1]; S['week'] = pd.to_datetime(S['date']).dt.to_period('W').dt.start_time
TYPES = [('exact_dup', 'Exact duplicate'), ('inflated', 'Inflated amount'), ('fictitious', 'Fictitious vendor'),
         ('near_dup', 'Near duplicate'), ('split', 'Split payment'), ('wrong_payee', 'Wrong payee'),
         ('low_slow', 'Low-and-slow overbilling'), ('fictitious_round', 'Fictitious vendor (round $1,000s)')]
COLS = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']
HATCH = ['', '////', '', '....', '', '\\\\\\\\', 'xx', '']
C = S.groupby(['week', 'atype']).size().unstack(fill_value=0).reindex(columns=[t for t, _ in TYPES], fill_value=0)
C = C[C.index <= pd.Timestamp('2026-06-22')]
fig, ax = plt.subplots(figsize=(7.0, 3.2), dpi=300)
bottom = np.zeros(len(C))
for (t, lab), col, h in zip(TYPES, COLS, HATCH):
    top = bottom + C[t].values
    ax.fill_between(C.index, bottom, top, step='post', facecolor=col, edgecolor='white', lw=0.4, hatch=h, label=lab)
    bottom = top
ax.set_ylabel('Injected anomalies per week'); ax.grid(axis='y', color=GRID, lw=0.6); ax.set_axisbelow(True)
ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10])); ax.xaxis.set_major_formatter(mdates.DateFormatter('%b\n%Y'))
ax.set_ylim(0, bottom.max() * 1.15)
for d, lab in SHORT:
    ax.axvline(pd.Timestamp(d), color=TEXT2 if lab.startswith('D') else '#9c9c9c', lw=1, ls='--' if lab.startswith('D') else ':', zorder=4)
    ax.text(pd.Timestamp(d), 1.015, lab, transform=ax.get_xaxis_transform(), ha='center', va='bottom', fontsize=7.5, color=TEXT2)
ax.axvspan(pd.Timestamp('2023-07-01'), pd.Timestamp('2023-09-30'), color='#efefef', zorder=0)
ax.text(pd.Timestamp('2023-08-15'), bottom.max() * 1.05, 'warm-up\n(not scored)', ha='center', fontsize=7.5, color=TEXT2)
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=4, frameon=False, fontsize=7.5)
fig.tight_layout(); fig.savefig(f'{R}fig2_anomaly_mix_stream{args.stream_seed}.png', bbox_inches='tight'); plt.close(fig)
print('figures written')
