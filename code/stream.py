"""Build a labelled accounts-payable payment stream from real Indiana vendor payments.

Real payments (Indiana Management Performance Hub, "Vendors Data") are treated as legitimate.
Synthetic anomalies are injected under a documented drift schedule, then leakage-free
features are computed in strict time order from past payments only.

Usage: python3 -I stream.py SEED
"""
import os
BASE = os.environ.get('M1_BASE', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW = os.environ.get('M1_RAW', os.path.join(BASE, 'raw'))
import sys, math, collections
import numpy as np, pandas as pd

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0
rng = np.random.default_rng(SEED)

# ---------------------------------------------------------------- drift schedule
# Each regime: (start, end, anomaly rate per real payment, {type: share})
MIX_A = {'exact_dup': .5, 'inflated': .3, 'fictitious': .2}
MIX_B = {'near_dup': .3, 'split': .4, 'wrong_payee': .3}
MIX_C = {'low_slow': .5, 'fictitious_round': .25, 'exact_dup': .25}
GRADUAL_START, GRADUAL_DAYS = pd.Timestamp('2025-10-01'), 92
def mix_R4(d):
    """Gradual drift: the share of MIX_C rises linearly from 0 to 1 over Oct-Dec 2025."""
    return MIX_C if rng.random() < min(max((d - GRADUAL_START).days / GRADUAL_DAYS, 0.0), 1.0) else MIX_B
REGIMES = [
    ('R1', '2023-07-01', '2024-03-31', .005, lambda d: MIX_A),   # baseline (first quarter = warm-up)
    ('R2', '2024-04-01', '2024-12-31', .010, lambda d: MIX_A),   # D1: prior drift, anomaly rate doubles
    ('R3', '2025-01-01', '2025-09-30', .005, lambda d: MIX_B),   # D2: sudden concept drift, new anomaly types
    ('R4', '2025-10-01', '2026-06-30', .005, mix_R4),            # D3: gradual, partly recurring concept drift
]
THRESHOLDS = [5000, 10000, 25000, 50000, 100000]

v = pd.read_parquet(BASE + '/data/vouchers.parquet')
v = v[['pay_id', 'Vendor ID', 'Agency ID', 'Expenditure Category', 'Account ID',
       'Funding Source', 'file', 'amount', 'date', 'n_lines']].copy()
v.columns = ['pay_id', 'vendor', 'agency', 'category', 'account', 'fund', 'file', 'amount', 'date', 'n_lines']
v['y'] = 0; v['atype'] = 'legit'; v['loss'] = 0.0; v['orig_amount'] = v['amount']
v['regime'] = ''
for name, s, e, *_ in REGIMES:
    v.loc[(v.date >= s) & (v.date <= e), 'regime'] = name
v = v[v.regime != ''].reset_index(drop=True)

# business days that actually occur in the data (with real volume), per regime
day_counts = v.groupby('date').size()
busy_days = day_counts[day_counts >= 100].index
all_vendors = v['vendor'].unique()
agency_vendors = v.groupby('agency')['vendor'].agg(set).to_dict()

def later_business_day(d, lo, hi, end):
    """A processing day lo..hi calendar days after d, not after regime end."""
    cands = busy_days[(busy_days >= d + pd.Timedelta(days=lo)) & (busy_days <= min(d + pd.Timedelta(days=hi), end))]
    return None if len(cands) == 0 else cands[rng.integers(len(cands))]

def transpose_digits(a):
    s = f'{a:.2f}'; ip, fp = s.split('.')
    if len(ip) < 2: return None
    i = rng.integers(len(ip) - 1)
    if ip[i] == ip[i + 1]: return None
    ip = ip[:i] + ip[i + 1] + ip[i] + ip[i + 2:]
    if ip[0] == '0': return None
    return float(ip + '.' + fp)

new_rows = []
fv_counter = [0]
mods = {}          # row index -> dict of field updates (inflated, low_slow, wrong_payee)
AMT = v['amount'].values; AGV = v['agency'].values
for name, s, e, rate, mixfn in REGIMES:
    s, e = pd.Timestamp(s), pd.Timestamp(e)
    idx = v.index[(v.regime == name)]
    n_anom = int(round(rate * len(idx)))
    for _ in range(n_anom):
        j = idx[rng.integers(len(idx))]
        src = v.loc[j]
        mix = mixfn(src.date)
        t = rng.choice(list(mix), p=list(mix.values()))
        if t in ('exact_dup', 'near_dup'):
            d = later_business_day(src.date, 1, 30 if t == 'exact_dup' else 45, e)
            if d is None: continue
            amt = src.amount
            if t == 'near_dup':
                if rng.random() < .5:
                    amt = round(src.amount + rng.choice([-1, 1]) * rng.uniform(.01, 5.0), 2)
                else:
                    amt = transpose_digits(src.amount)
                if amt is None or amt <= 0 or abs(amt - src.amount) < .005: continue
            row = src.to_dict(); row.update(date=d, amount=amt, y=1, atype=t, loss=amt, orig_amount=amt)
            new_rows.append(row)
        elif t in ('inflated', 'low_slow'):
            if j in mods: continue
            f = rng.uniform(1.5, 4.0) if t == 'inflated' else rng.uniform(1.10, 1.30)
            old = AMT[j]; new = round(old * f, 2)
            mods[j] = dict(amount=new, y=1, atype=t, loss=new - old)
        elif t == 'wrong_payee':
            if j in mods: continue
            ag = AGV[j]
            for _ in range(20):
                nv = all_vendors[rng.integers(len(all_vendors))]
                if nv not in agency_vendors.get(ag, set()): break
            mods[j] = dict(vendor=nv, y=1, atype=t, loss=AMT[j])
        elif t == 'split':
            T = THRESHOLDS[rng.integers(4)]
            k = int(rng.integers(2, 5))
            for _ in range(k):
                d = later_business_day(src.date, 0, 3, e)
                if d is None: continue
                amt = round(rng.uniform(.90, .995) * T, 2)
                row = src.to_dict(); row.update(date=d, amount=amt, y=1, atype=t, loss=amt, orig_amount=amt, n_lines=1)
                new_rows.append(row)
        elif t in ('fictitious', 'fictitious_round'):
            fv_counter[0] += 1
            unit = 100 if t == 'fictitious' else 1000
            amt = float(max(unit, round(math.exp(rng.uniform(math.log(2000), math.log(49000))) / unit) * unit))
            cat = rng.choice(['Contractual Services', 'Administrative and Operating Expenses'])
            row = src.to_dict()
            row.update(vendor=f'FV{SEED}-{fv_counter[0]:05d}', category=cat, amount=amt, y=1, atype=t,
                       loss=amt, orig_amount=amt, n_lines=1)
            new_rows.append(row)

for j, upd in mods.items():
    for k, val in upd.items():
        v.at[j, k] = val
ins = pd.DataFrame(new_rows)
ins['pay_id'] = [f'SYN{SEED}-{i:06d}' for i in range(len(ins))]
S = pd.concat([v, ins], ignore_index=True)
# order within a day is unknown in the source data: shuffle within day
S['tiebreak'] = rng.random(len(S))
S = S.sort_values(['date', 'tiebreak']).reset_index(drop=True).drop(columns='tiebreak')
CATS = sorted(v['category'].unique()); FUNDS = sorted(v['fund'].unique())
del v, ins, new_rows
import gc; gc.collect()

# ---------------------------------------------------------------- online features (past only)
vend = {}                          # vendor -> [n, sum log, sumsq log, max, first, last]
w7 = {}                            # vendor -> [deque of (date, amount) in last 7 days, running sum]
exact = {}                         # (vendor, cents) -> deque of dates (30-day window)
nearq = {}                         # (vendor, cents) -> deque of dates (45-day window)
buckets = collections.defaultdict(set)   # (vendor, amount bucket) -> set of cents keys
transp = {}                        # (vendor, sorted integer digits, cents part) -> {cents: deque of dates}
amt_ever = collections.Counter()   # (vendor, cents) -> number of prior payments of exactly this amount
rep = {}                           # vendor -> [payments with an exact repeat in 30d, payments with a near repeat in 45d]
LB = math.log(1.02)
av_seen, vc_seen = set(), set()
ac_stats = collections.defaultdict(lambda: [0, 0.0, 0.0])   # Welford n, mean, M2 for agency-category log amount
NB = 29
feat = np.zeros((len(S), NB + len(CATS) + len(FUNDS)), dtype=np.float32)
dates = S['date'].values.astype('datetime64[D]').astype(np.int64)
A = S['amount'].values; VEN = S['vendor'].values; AG = S['agency'].values; CAT = S['category'].values
FU = S['fund'].values; NL = S['n_lines'].values
dow = S['date'].dt.dayofweek.values; dom = S['date'].dt.day.values; dim = S['date'].dt.days_in_month.values
cat_ix = {c: i for i, c in enumerate(CATS)}; fund_ix = {f: i for i, f in enumerate(FUNDS)}
def bucket_of(cents):
    return ('s', cents // 500) if cents < 50000 else ('l', int(math.log(cents / 100) / LB))
expq = collections.deque()          # (date, vendor, cents, transposition key) for memory clean-up
cur_day = None
for i in range(len(S)):
    a = A[i]; la = math.log1p(a); d = dates[i]; ve = VEN[i]; ag = AG[i]; ca = CAT[i]
    if d != cur_day:                # once per processing day: drop state older than 45 days
        cur_day = d
        while expq and d - expq[0][0] > 45:
            _, kv, kc, kt = expq.popleft(); key = (kv, kc)
            q = exact.get(key)
            if q is not None:
                while q and d - q[0] > 30: q.popleft()
                if not q: del exact[key]
            q = nearq.get(key)
            if q is not None:
                while q and d - q[0] > 45: q.popleft()
                if not q:
                    del nearq[key]; bk = (kv, bucket_of(kc)); bs = buckets.get(bk)
                    if bs is not None:
                        bs.discard(kc)
                        if not bs: del buckets[bk]
            if kt is not None and kt in transp:
                td = transp[kt]; q = td.get(kc)
                if q is not None:
                    while q and d - q[0] > 45: q.popleft()
                    if not q: del td[kc]
                if not td: del transp[kt]
    cents = int(round(a * 100)); b = bucket_of(cents)
    ip = str(cents // 100); tkey = (ve, ''.join(sorted(ip)), cents % 100)
    st = vend.get(ve)
    if st is None:
        cnt = 0; age = 0.0; gap = 0.0; z = 0.0; maxr = 0.0; dupx = 0; dupn = 0; dupt = 0; c7 = 0; s7 = 0.0; vc_new = 0
    else:
        cnt = st[0]; age = math.log1p(d - st[4]); gap = math.log1p(min(d - st[5], 400))
        mu = st[1] / cnt; sd = math.sqrt(max(st[2] / cnt - mu * mu, 0.0))
        z = max(-10.0, min(10.0, (la - mu) / sd)) if (cnt >= 3 and sd > 1e-6) else 0.0
        maxr = math.log(a / st[3])
        q = exact.get((ve, cents))
        if q:
            while q and d - q[0] > 30: q.popleft()
        dupx = len(q) if q else 0
        dupn = 0
        tol = max(5.0, .01 * a)
        for bb in ((b[0], b[1] - 1), b, (b[0], b[1] + 1)):
            keys = buckets.get((ve, bb))
            if not keys: continue
            for ck in list(keys):
                qq = nearq.get((ve, ck))
                if qq is None:
                    keys.discard(ck); continue
                while qq and d - qq[0] > 45: qq.popleft()
                if not qq: continue
                if ck != cents and abs(ck - cents) <= tol * 100: dupn += len(qq)
        dupt = 0
        tdict = transp.get(tkey)
        if tdict:
            for ck in list(tdict):
                tq = tdict[ck]
                while tq and d - tq[0] > 45: tq.popleft()
                if tq and ck != cents: dupt += len(tq)
        dq, _ = w = w7[ve]
        while dq and d - dq[0][0] > 7:
            w[1] -= dq.popleft()[1]
        c7 = len(dq); s7 = max(w[1], 0.0)
        vc_new = int((ve, ca) not in vc_seen)
    below = int(any(.9 * T <= a < T for T in THRESHOLDS))
    acs = ac_stats[(ag, ca)]
    acz = 0.0
    if acs[0] >= 10:
        sdd = math.sqrt(acs[2] / acs[0])
        acz = max(-10.0, min(10.0, (la - acs[1]) / sdd)) if sdd > 1e-6 else 0.0
    row = feat[i]
    row[0] = la; row[1] = math.log1p(cnt); row[2] = cnt == 0; row[3] = age; row[4] = gap; row[5] = z; row[6] = maxr
    row[7] = min(dupx, 5); row[8] = min(dupn, 5); row[9] = math.log1p(c7); row[10] = math.log1p(s7); row[11] = below
    row[12] = cents % 10000 == 0; row[13] = cents % 100000 == 0; row[14] = (ag, ve) not in av_seen; row[15] = vc_new
    row[16] = acz; row[17] = math.log1p(NL[i]); row[18] = cents % 100 != 0
    row[19] = dow[i] >= 5; row[20] = dom[i] >= dim[i] - 2; row[21] = min(c7, 10) * below
    row[22] = min(dupt, 5)
    ever = amt_ever[(ve, cents)]
    rp = rep.get(ve, [0, 0]); rshare = rp[0] / cnt if cnt else 0.0; nshare = rp[1] / cnt if cnt else 0.0
    row[23] = math.log1p(ever); row[24] = rshare; row[25] = (dupx > 0) * (1 - rshare)
    row[26] = (dupx > 0) and ever == 1; row[27] = nshare; row[28] = (dupn > 0) * (1 - nshare)
    row[NB + cat_ix[ca]] = 1; row[NB + len(CATS) + fund_ix[FU[i]]] = 1
    # update state with this payment (it has been paid)
    if st is None:
        st = vend[ve] = [0, 0.0, 0.0, 0.0, d, d]
        w7[ve] = [collections.deque(), 0.0]
    st[0] += 1; st[1] += la; st[2] += la * la; st[3] = max(st[3], a); st[5] = d
    w = w7[ve]; w[0].append((d, a)); w[1] += a
    exact.setdefault((ve, cents), collections.deque()).append(d)
    nearq.setdefault((ve, cents), collections.deque()).append(d)
    buckets[(ve, b)].add(cents)
    amt_ever[(ve, cents)] += 1
    rp = rep.setdefault(ve, [0, 0]); rp[0] += dupx > 0; rp[1] += dupn > 0
    if len(ip) >= 2: transp.setdefault(tkey, {}).setdefault(cents, collections.deque()).append(d)
    expq.append((d, ve, cents, tkey if len(ip) >= 2 else None))
    av_seen.add((ag, ve)); vc_seen.add((ve, ca))
    acs[0] += 1; delta = la - acs[1]; acs[1] += delta / acs[0]; acs[2] += delta * (la - acs[1])

FEATS = ['log_amount', 'vendor_count', 'vendor_new', 'vendor_age', 'vendor_gap', 'vendor_amount_z',
         'vendor_max_ratio', 'dup_exact_30d', 'dup_near_45d', 'vendor_count_7d', 'vendor_sum_7d',
         'below_threshold', 'round_100', 'round_1000', 'agency_vendor_new', 'vendor_category_new',
         'agency_category_amount_z', 'n_lines', 'has_cents', 'weekend', 'month_end', 'below_threshold_x_count7',
         'dup_transposed_45d', 'same_amount_ever', 'vendor_repeat_share', 'unexpected_exact_repeat',
         'first_exact_repeat', 'vendor_near_share', 'unexpected_near_repeat'] \
        + ['cat_' + c for c in CATS] + ['fund_' + f for f in FUNDS]
F = pd.DataFrame(feat, columns=FEATS)
out = pd.concat([S[['pay_id', 'date', 'regime', 'file', 'vendor', 'agency', 'category', 'amount', 'orig_amount',
                    'y', 'atype', 'loss']].reset_index(drop=True), F], axis=1)
out.to_parquet(f'{BASE}/data/stream_seed{SEED}.parquet')
print('seed', SEED, 'rows', len(out), 'anomalies', int(out.y.sum()), 'rate %.4f' % out.y.mean())
print(out[out.y == 1].groupby(['regime', 'atype']).size().unstack(fill_value=0))

import resource; print('max RSS GB %.2f' % (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6))
