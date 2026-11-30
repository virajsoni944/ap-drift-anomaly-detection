"""Figure 1 (study design) and Figure 4 (F1 under full vs partial feedback).
Usage: python3 -I figures_extra.py"""
import os
BASE = os.environ.get('M1_BASE', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

R = os.path.join(BASE, 'results') + '/'
TEXT, TEXT2, GRID = '#191919', '#666666', '#e4e4e4'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8.5})

# ------------------------------------------------------------------ Figure 1: study design
fig, ax = plt.subplots(figsize=(7.0, 4.6), dpi=300)
ax.set_xlim(0, 100); ax.set_ylim(0, 66); ax.axis('off')

def box(x0, y0, w, h, title, body, fill):
    ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle='round,pad=0.4,rounding_size=1.2',
                                facecolor=fill, edgecolor='#4d4d4d', lw=0.9))
    ax.text(x0 + w / 2, y0 + h - 2.0, title, ha='center', va='top', fontsize=8.3, weight='bold', color=TEXT)
    ax.text(x0 + w / 2, y0 + h - 5.6, body, ha='center', va='top', fontsize=7.1, color=TEXT, linespacing=1.4)

def arrow(x1, y1, x2, y2):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='-|>', color='#4d4d4d', lw=1.1, shrinkA=0, shrinkB=0, mutation_scale=10))

def path(points):   # polyline ending in an arrow
    xs, ys = zip(*points)
    ax.plot(xs[:-1], ys[:-1], color='#4d4d4d', lw=1.1, solid_capstyle='butt')
    ax.plot([xs[-2], xs[-2]], [ys[-2], ys[-2]])
    arrow(xs[-2], ys[-2], xs[-1], ys[-1])

A, B = '#f2f2f2', '#e6eef9'
ax.text(0.5, 65, 'A.  Building one labelled stream (repeated for streams 1 to 5)', fontsize=8.6, weight='bold', color=TEXT, va='top')
box(1, 44, 29, 16.5, 'Real payments', 'Indiana state vendor payments,\nJuly 2023 to June 2026:\n3.42 million vouchers,\n$24.9 billion', A)
box(35.5, 44, 29, 16.5, 'Anomaly injection', 'Eight anomaly types on a\ndrift schedule (R1 to R4):\nD1 prior drift, D2 sudden\ndrift, D3 gradual drift', A)
box(70, 44, 29, 16.5, 'Online features', '41 inputs per payment,\ncomputed in time order\nfrom past payments only', A)
arrow(30.6, 52, 34.9, 52); arrow(65.1, 52, 69.4, 52)

ax.text(15.5, 37.2, 'B.  Daily evaluation loop (1 October 2023 to 30 June 2026)', fontsize=8.6, weight='bold', color=TEXT, va='top')
path([(84.5, 43.4), (84.5, 39.6), (13, 39.6), (13, 31.6)])          # stream feeds the loop
box(1, 15.5, 24, 15.5, 'Score', 'Eight detectors score\nthe day\'s payments', B)
box(30, 15.5, 21, 15.5, 'Hold', 'Top 1% of the\nday\'s payments\nheld for review', B)
box(56, 15.5, 43, 15.5, 'Labels come back', 'Full feedback: every payment, after 14 days\nPartial feedback: held payments after 14 days,\n20% of missed anomalies after 60 days,\nthe rest treated as legitimate', B)
arrow(25.6, 23.2, 29.4, 23.2); arrow(51.6, 23.2, 55.4, 23.2)
box(40, 1.2, 50, 8.6, 'Learn', 'Adaptive detectors update from the released labels', B)
arrow(77.5, 14.9, 77.5, 10.4)                                         # labels -> learn
path([(39.4, 5.5), (13, 5.5), (13, 14.9)])                            # learn -> next day's scoring
ax.text(14.2, 7.0, 'next day', fontsize=7, color=TEXT2, ha='left', style='italic')
fig.savefig(R + 'fig1_study_design.png', bbox_inches='tight'); plt.close(fig)

# ------------------------------------------------------------------ Figure 4: full vs partial feedback
M3 = json.load(open(R + 'tables_main_s123.json')); PF = json.load(open(R + 'tables_pf.json'))
ORDER = [('Rules', 'Rules'), ('Isolation Forest (static)', 'Isolation forest (static)'),
         ('Logistic regression (static)', 'Logistic regression (static)'),
         ('Logistic regression (monthly retrain)', 'Monthly LR, all history'),
         ('Logistic regression (monthly retrain, 180-day window)', 'Monthly LR, 180-day window'),
         ('Online logistic regression', 'Online LR'), ('Online LR + ADWIN', 'Online LR + ADWIN'),
         ('Adaptive random forest (ADWIN)', 'Adaptive random forest')]
fig, ax = plt.subplots(figsize=(7.0, 3.6), dpi=300)
n = len(ORDER); h = 0.36
ys = list(range(n))[::-1]
full = [M3['overall'][k]['f1'][0] for k, _ in ORDER]; part = [PF['overall'][k]['f1'][0] for k, _ in ORDER]
ax.barh([y + h / 2 + 0.02 for y in ys], full, height=h, color='#257de0', label='All payments labelled (main design)')
ax.barh([y - h / 2 - 0.02 for y in ys], part, height=h, color='#f47230', hatch='////', edgecolor='white', lw=0,
        label='Only held payments labelled (partial feedback)')
ax.set_yticks(ys); ax.set_yticklabels([lab for _, lab in ORDER], color=TEXT)
ax.set_xlabel('F1 (mean over streams 1 to 3)', color=TEXT); ax.set_xlim(0, 0.42)
for s in ['top', 'right', 'left']: ax.spines[s].set_visible(False)
ax.spines['bottom'].set_color(TEXT2); ax.tick_params(axis='y', length=0); ax.tick_params(axis='x', colors=TEXT2)
ax.grid(axis='x', color=GRID, lw=0.6); ax.set_axisbelow(True)
ax.axhline(4.5, color='#9c9c9c', lw=0.8, ls=':')
ax.text(0.415, 4.62, 'static detectors (no learning) above the line', fontsize=7, color=TEXT2, ha='right', va='bottom')
ax.legend(loc='upper right', frameon=True, framealpha=1, edgecolor='none', fontsize=7.5)
fig.tight_layout(); fig.savefig(R + 'fig4_partial_feedback.png', bbox_inches='tight'); plt.close(fig)
print('written')
