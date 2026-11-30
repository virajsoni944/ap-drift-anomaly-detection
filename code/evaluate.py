"""Prequential evaluation of static and adaptive payment-screening models.

Each processing day: every model scores that day's payments with its current state, the
top BUDGET share of payments is held for review, and labels of payments older than
LABEL_DELAY days are released (verified outcomes) for the adaptive models to learn from.

Usage: python3 -I evaluate.py SEED [--no-arf] [--budget 0.01] [--delay 14] [--tag NAME]
       [--models RU,IF,SLR,MLR,MLR180,OLR,OLA,ARF] [--feedback full|partial] [--discover 0.2] [--discover-delay 60]

Feedback 'full': every payment's true label is released LABEL_DELAY days after its date.
Feedback 'partial': labels depend on what each model held. Held payments get their true label after
LABEL_DELAY days. Anomalies that were not held are discovered later (audit, vendor statements) with
probability DISCOVER, and their label is released DISCOVER_DELAY days after the payment date. All other
payments that were not held are treated as legitimate after LABEL_DELAY days, so undiscovered anomalies
enter training as legitimate payments.
"""
import os
BASE = os.environ.get('M1_BASE', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW = os.environ.get('M1_RAW', os.path.join(BASE, 'raw'))
import sys, math, json, time, argparse
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from river import drift as rdrift, forest as rforest

ap = argparse.ArgumentParser()
ap.add_argument('seed', type=int)
ap.add_argument('--no-arf', action='store_true')
ap.add_argument('--budget', type=float, default=0.01)
ap.add_argument('--delay', type=int, default=14)
ap.add_argument('--tag', default='main')
ap.add_argument('--models', default='')
ap.add_argument('--feedback', choices=['full', 'partial'], default='full')
ap.add_argument('--discover', type=float, default=0.2)
ap.add_argument('--discover-delay', type=int, default=60)
args = ap.parse_args()
SEED, BUDGET, LABEL_DELAY = args.seed, args.budget, args.delay
rng = np.random.default_rng(1000 + SEED)

WARMUP_END = pd.Timestamp('2023-09-30')
DRIFT_POINTS = {'D1 prior drift (rate doubles)': '2024-04-01', 'Fiscal year FY2025 starts': '2024-07-01',
                'D2 sudden concept drift': '2025-01-01', 'Fiscal year FY2026 starts': '2025-07-01',
                'D3 gradual concept drift': '2025-10-01'}

S = pd.read_parquet(f'{BASE}/data/stream_seed{SEED}.parquet')
META = ['pay_id', 'date', 'regime', 'file', 'vendor', 'agency', 'category', 'amount', 'orig_amount', 'y', 'atype', 'loss']
FEATS = [c for c in S.columns if c not in META]
X = S[FEATS].values.astype(np.float32); y = S['y'].values.astype(np.int8)
dates = S['date'].values; day_codes = pd.factorize(S['date'], sort=True)[0]
days = np.sort(S['date'].unique())
warm = S['date'].values <= np.datetime64(WARMUP_END)
scaler = StandardScaler().fit(X[warm])
Xs = np.clip(scaler.transform(X), -10, 10).astype(np.float32)
F = {f: i for i, f in enumerate(FEATS)}

# ------------------------------------------------------------------ models
class Rules:
    """Typical accounts-payable audit rules; score = weighted rule hits (amount as tie-break)."""
    name = 'Rules'
    def score(self, idx):
        x = X[idx]
        # duplicate tests skip amounts the vendor is normally paid on repeat (recurring billing),
        # as an AP reviewer would; plain "same vendor, same amount within 30 days" fires on 46% of payments
        s = (3 * (x[:, F['first_exact_repeat']] > 0) + 2 * (x[:, F['unexpected_near_repeat']] > 0.5)
             + 2 * (x[:, F['dup_transposed_45d']] > 0)
             + 2 * ((x[:, F['below_threshold']] > 0) & (x[:, F['vendor_count_7d']] > 0))
             + 2 * ((x[:, F['vendor_new']] > 0) & (x[:, F['log_amount']] > math.log1p(10000)))
             + 1 * ((x[:, F['agency_vendor_new']] > 0) & (x[:, F['log_amount']] > math.log1p(5000)))
             + 1 * (x[:, F['vendor_amount_z']] > 3) + 1 * (x[:, F['round_1000']] > 0))
        return s + x[:, F['log_amount']] / 100.0
    def learn(self, idx): pass

class StaticIF:
    name = 'Isolation Forest (static)'
    def __init__(self):
        self.m = IsolationForest(n_estimators=200, random_state=SEED).fit(Xs[warm])
    def score(self, idx): return -self.m.score_samples(Xs[idx])
    def learn(self, idx): pass

def fit_lr(idx, Y=None):
    """Balanced logistic regression on all positives and a 20% random sample of negatives.
    Y is the label array the model has observed (the true labels under full feedback)."""
    Y = y if Y is None else Y
    idx = np.asarray(idx)
    keep = idx[(Y[idx] == 1) | (np.random.default_rng(len(idx)).random(len(idx)) < 0.2)]
    m = LogisticRegression(class_weight='balanced', max_iter=3000, C=1.0)
    m.fit(Xs[keep], Y[keep]); return m

class StaticLR:
    name = 'Logistic regression (static)'
    def __init__(self): self.m = fit_lr(np.where(warm)[0])
    def score(self, idx): return self.m.decision_function(Xs[idx])
    def learn(self, idx): pass

class MonthlyLR:
    """Batch logistic regression refitted at the start of every month on all verified labels released so far,
    or, with a window, on those whose payment date falls in the trailing `window` days."""
    def __init__(self, window=None):
        self.Y = y; self.window = window
        self.name = ('Logistic regression (monthly retrain)' if window is None
                     else f'Logistic regression (monthly retrain, {window}-day window)')
        self.released = warm.copy(); self.m = fit_lr(np.where(self.released)[0], self.Y); self.month = None
    def new_day(self, day):
        m = pd.Timestamp(day).to_period('M')
        if self.month is not None and m != self.month:
            idx = np.where(self.released)[0]
            if self.window is not None:
                idx = idx[dates[idx] >= np.datetime64(pd.Timestamp(day) - pd.Timedelta(days=self.window))]
            self.m = fit_lr(idx, self.Y)
        self.month = m
    def score(self, idx): return self.m.decision_function(Xs[idx])
    def learn(self, idx): self.released[idx] = True

class OnlineLR:
    """Logistic regression initialised like the static model, then updated by single-pass SGD
    on every batch of verified labels (positives up-weighted)."""
    name = 'Online logistic regression'
    LR, L2, WPOS, BATCH = 0.002, 1e-4, 50.0, 128
    def __init__(self):
        self.Y = y
        base = fit_lr(np.where(warm)[0]); self.w = base.coef_[0].copy(); self.b = float(base.intercept_[0])
        self.buffer = []          # (day, idx) of released labels, for replay after drift
    def score(self, idx): return Xs[idx] @ self.w + self.b
    def _sgd(self, idx, epochs=1):
        for _ in range(epochs):
            order = idx if epochs == 1 else rng.permutation(idx)
            for k in range(0, len(order), self.BATCH):
                bi = order[k:k + self.BATCH]; xb = Xs[bi]; yb = self.Y[bi]
                p = 1 / (1 + np.exp(-(xb @ self.w + self.b)))
                wt = np.where(yb == 1, self.WPOS, 1.0)
                g = wt * (p - yb)
                self.w -= self.LR * (xb.T @ g / len(bi) + self.L2 * self.w)
                self.b -= self.LR * g.mean()
    def learn(self, idx): self._sgd(idx)

class OnlineLR_ADWIN(OnlineLR):
    """Online LR plus ADWIN on the stream of missed-anomaly indicators (class-conditional error).
    On a detected rise in the miss rate the model is re-initialised from the static start point and
    retrained (3 epochs) on the verified labels of the last 30 days."""
    name = 'Online LR + ADWIN'
    def __init__(self):
        super().__init__(); self.w0, self.b0 = self.w.copy(), self.b
        self.adwin = rdrift.ADWIN(delta=0.002); self.alarms = []; self.recent = []
    def observe(self, idx, flagged, day):
        """Feed verified outcomes of positives to ADWIN; returns True if a degradation was detected."""
        hit = False
        for j in idx[self.Y[idx] == 1]:
            before = self.adwin.estimation
            self.adwin.update(0.0 if flagged[j] else 1.0)
            if self.adwin.drift_detected and self.adwin.estimation > before:
                hit = True
        if hit: self.alarms.append(pd.Timestamp(day))
        return hit
    def learn(self, idx, day=None):
        self.recent.append((day, idx))
        cutoff = pd.Timestamp(day) - pd.Timedelta(days=30)
        self.recent = [(d, i) for d, i in self.recent if pd.Timestamp(d) >= cutoff]
        self._sgd(idx)
    def reset(self):
        self.w, self.b = self.w0.copy(), self.b0
        if self.recent:
            self._sgd(np.concatenate([i for _, i in self.recent]), epochs=3)

class ARF:
    """Adaptive Random Forest (River) with ADWIN drift detection inside each tree.
    Learns from all verified positives and a 5% random sample of verified negatives."""
    name = 'Adaptive random forest (ADWIN)'
    NEG_RATE = 0.05
    def __init__(self):
        self.Y = y
        self.m = rforest.ARFClassifier(n_models=10, seed=SEED)
        self.learn(np.where(warm)[0])
    def _x(self, j): return dict(zip(FEATS, X[j]))
    def score(self, idx):
        return np.array([self.m.predict_proba_one(self._x(j)).get(1, 0.0) for j in idx])
    def learn(self, idx):
        keep = idx[(self.Y[idx] == 1) | (rng.random(len(idx)) < self.NEG_RATE)]
        for j in keep: self.m.learn_one(self._x(j), int(self.Y[j]))

t0 = time.time()
REG = [('RU', Rules), ('IF', StaticIF), ('SLR', StaticLR), ('MLR', MonthlyLR), ('MLR180', lambda: MonthlyLR(window=180)),
       ('OLR', OnlineLR), ('OLA', OnlineLR_ADWIN), ('ARF', ARF)]
keys = args.models.split(',') if args.models else ['RU', 'IF', 'SLR', 'MLR', 'OLR', 'OLA'] + ([] if args.no_arf else ['ARF'])
models = [f() for k, f in REG if k in keys]
FEEDBACK = args.feedback
discovered = np.random.default_rng(5000 + SEED).random(len(y)) < args.discover   # same draw for every model
if FEEDBACK == 'partial':
    for m in models: m.Y = y.copy()       # observed labels: overwritten as they are released
pending = {m.name: np.empty(0, dtype=np.int64) for m in models}
print('models ready %.0fs' % (time.time() - t0), flush=True)

# ------------------------------------------------------------------ prequential loop
n = len(S); score = {m.name: np.full(n, np.nan) for m in models}; flag = {m.name: np.zeros(n, bool) for m in models}
eval_days = [d for d in days if d > np.datetime64(WARMUP_END)]
day_index = {d: np.where(day_codes == k)[0] for k, d in enumerate(days)}
ptr = int(warm.sum())                     # stream is sorted by date: rows < ptr have released labels
for di, d in enumerate(eval_days):
    idx = day_index[d]
    for m in models:
        if hasattr(m, 'new_day'): m.new_day(d)
        s = m.score(idx); score[m.name][idx] = s
        k = max(1, int(math.ceil(BUDGET * len(idx))))
        top = idx[np.argsort(-(s + rng.random(len(idx)) * 1e-9))[:k]]
        flag[m.name][top] = True
    # release verified labels for payments at least LABEL_DELAY days old
    cutoff = np.datetime64(pd.Timestamp(d) - pd.Timedelta(days=LABEL_DELAY))
    new_ptr = int(np.searchsorted(dates, cutoff, side='right'))
    if FEEDBACK == 'full':
        if new_ptr > ptr:
            rel = np.arange(ptr, new_ptr); ptr = new_ptr
            for m in models:
                if isinstance(m, OnlineLR_ADWIN):
                    drifted = m.observe(rel, flag[m.name], d)
                    m.learn(rel, d)
                    if drifted: m.reset()
                else:
                    m.learn(rel)
    else:
        rel = np.arange(ptr, new_ptr) if new_ptr > ptr else np.empty(0, dtype=np.int64); ptr = max(ptr, new_ptr)
        cutoff2 = np.datetime64(pd.Timestamp(d) - pd.Timedelta(days=args.discover_delay))
        for m in models:
            r = rel
            if len(rel):
                f = flag[m.name][rel]
                back = (y[rel] == 1) & ~f & discovered[rel]       # missed anomalies that will be found later
                r = rel[~back]
                m.Y[r] = np.where(f[~back], y[r], 0)                # held: true label; not held: assumed legitimate
                if back.any(): pending[m.name] = np.concatenate([pending[m.name], rel[back]])
            P = pending[m.name]
            if len(P):
                ok = dates[P] <= cutoff2
                if ok.any():
                    found = P[ok]; pending[m.name] = P[~ok]; m.Y[found] = 1; r = np.concatenate([r, found])
            if len(r):
                if isinstance(m, OnlineLR_ADWIN):
                    drifted = m.observe(r, flag[m.name], d)
                    m.learn(r, d)
                    if drifted: m.reset()
                else:
                    m.learn(r)
    if di % 100 == 0: print(f'day {di}/{len(eval_days)} {str(d)[:10]} {time.time()-t0:.0f}s', flush=True)

# ------------------------------------------------------------------ metrics
from sklearn.metrics import average_precision_score
ev = ~warm
REVIEW_COST, RATE, HOLD_DAYS = 25.0, 0.05, 5
res = {'seed': SEED, 'budget': BUDGET, 'delay': LABEL_DELAY, 'feedback': FEEDBACK,
       'discover': args.discover if FEEDBACK == 'partial' else None,
       'discover_delay': args.discover_delay if FEEDBACK == 'partial' else None, 'n_eval': int(ev.sum()), 'n_pos': int(y[ev].sum()),
       'loss_total': float(S.loc[ev, 'loss'].sum()), 'models': {}}
week = pd.to_datetime(S['date']).dt.to_period('W').dt.start_time.values
wk_frames = []
for m in models:
    f = flag[m.name]; sc = score[m.name]
    tp = int((f & (y == 1) & ev).sum()); fp = int((f & (y == 0) & ev).sum()); fn = int((~f & (y == 1) & ev).sum())
    neg = int(((y == 0) & ev).sum())
    prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1); f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    prevented = float(S.loc[f & (y == 1) & ev, 'loss'].sum()); missed = float(S.loc[~f & (y == 1) & ev, 'loss'].sum())
    held_legit = float(S.loc[f & (y == 0) & ev, 'amount'].sum())
    cost = REVIEW_COST * (tp + fp) + RATE * HOLD_DAYS / 365 * held_legit
    r = dict(precision=prec, recall=rec, f1=f1, false_hold_rate=fp / neg, pr_auc=float(average_precision_score(y[ev], sc[ev])),
             tp=tp, fp=fp, fn=fn, holds=tp + fp, prevented=prevented, missed=missed, held_legit=held_legit,
             review_cost=REVIEW_COST * (tp + fp), delay_cost=RATE * HOLD_DAYS / 365 * held_legit, net=prevented - cost)
    r['by_regime'] = {}
    for g in sorted(S.loc[ev, 'regime'].unique()):
        gm = ev & (S['regime'].values == g)
        gtp = int((f & (y == 1) & gm).sum()); gfp = int((f & (y == 0) & gm).sum()); gfn = int((~f & (y == 1) & gm).sum())
        gp = gtp / max(gtp + gfp, 1); gr = gtp / max(gtp + gfn, 1)
        r['by_regime'][g] = dict(precision=gp, recall=gr, f1=2 * gp * gr / max(gp + gr, 1e-12),
                                 pr_auc=float(average_precision_score(y[gm], sc[gm])))
    r['by_type'] = {t: float((f & (S['atype'].values == t) & ev).sum() / max(((S['atype'].values == t) & ev).sum(), 1))
                    for t in sorted(S.loc[ev & (y == 1), 'atype'].unique())}
    if isinstance(m, OnlineLR_ADWIN):
        r['alarms'] = [str(a.date()) for a in m.alarms]
        dl = {}
        for k, dp in DRIFT_POINTS.items():
            after = [a for a in m.alarms if a >= pd.Timestamp(dp) and a <= pd.Timestamp(dp) + pd.Timedelta(days=60)]
            if after:
                a = after[0]
                npay = int(((S['date'] >= dp) & (S['date'] < a)).sum())
                dl[k] = dict(days=(a - pd.Timestamp(dp)).days, payments=npay)
            else:
                dl[k] = None
        r['detection'] = dl
    res['models'][m.name] = r
    wdf = pd.DataFrame({'week': week[ev], 'pos': y[ev] == 1, 'flag': f[ev]})
    wdf['tp'] = wdf.pos & wdf.flag
    g = wdf.groupby('week').agg(n=('pos', 'size'), pos=('pos', 'sum'), flagged=('flag', 'sum'), tp=('tp', 'sum')).reset_index()
    g['model'] = m.name; wk_frames.append(g)
json.dump(res, open(f'{BASE}/results/res_{args.tag}_seed{SEED}.json', 'w'), indent=1)
pd.concat(wk_frames).to_csv(f'{BASE}/results/weekly_{args.tag}_seed{SEED}.csv', index=False)
print('done %.0fs' % (time.time() - t0))
for name, r in res['models'].items():
    print(f"{name:40s} P={r['precision']:.3f} R={r['recall']:.3f} F1={r['f1']:.3f} FHR={r['false_hold_rate']:.4f} "
          f"PRAUC={r['pr_auc']:.3f} prevented=${r['prevented']/1e6:.2f}M net=${r['net']/1e6:.2f}M")
    if 'detection' in r: print('   alarms', r['alarms'], '\n   detection', r['detection'])
import resource; print('max RSS GB %.2f' % (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6))
