"""Aggregate Indiana vendor-payment lines (FY2024 Q1 - FY2026 Q4) to voucher-level payments."""
import os
BASE = os.environ.get('M1_BASE', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW = os.environ.get('M1_RAW', os.path.join(BASE, 'raw'))
import pandas as pd, numpy as np, glob
COLS = ['Agency ID', 'Agency Name', 'Amount', 'Expenditure Category', 'Account ID', 'Funding Source',
        'Journal Date', 'Journal Agency ID', 'Vendor ID', 'Vendor Name', 'Voucher ID', 'Fiscal Year']
files = sorted(f for f in glob.glob(os.path.join(RAW, 'vendor_20*q*.csv')) if '__' not in os.path.basename(f))
dfs = []
for f in files:
    d = pd.read_csv(f, dtype=str, usecols=COLS)
    b = os.path.basename(f); d['file'] = 'FY' + b.split('vendor_')[1][2:4] + 'Q' + b.split('q')[-1][0]
    dfs.append(d)
df = pd.concat(dfs, ignore_index=True)
df['Amount'] = pd.to_numeric(df['Amount'])
df['date'] = pd.to_datetime(df['Journal Date'], format='%m/%d/%Y')
print('lines', len(df), 'files', sorted(df.file.unique()))
print('line-level: vendors', df['Vendor ID'].nunique(), 'agencies', df['Agency ID'].nunique(),
      'total $bn', round(df.Amount.sum() / 1e9, 3), 'negative lines', int((df.Amount < 0).sum()))
df['absamt'] = df['Amount'].abs()
df['pay_id'] = df['Journal Agency ID'] + '-' + df['Voucher ID']   # PeopleSoft voucher IDs are unique within a business unit
df = df.sort_values(['pay_id', 'absamt'], ascending=[True, False])
first = df.drop_duplicates('pay_id')[['pay_id', 'Voucher ID', 'Vendor ID', 'Vendor Name', 'Agency ID', 'Agency Name',
                                      'Expenditure Category', 'Account ID', 'Funding Source', 'file']]
agg = df.groupby('pay_id').agg(amount=('Amount', 'sum'), date=('date', 'min'), n_lines=('Amount', 'size'),
                               n_vendors=('Vendor ID', 'nunique'))
v = first.set_index('pay_id').join(agg).reset_index()
print('vouchers', len(v), 'multi-vendor', int((v.n_vendors > 1).sum()))
print('amount<=0 vouchers', int((v.amount <= 0).sum()), 'sum', round(v.loc[v.amount <= 0, 'amount'].sum()))
v = v[v.amount > 0].sort_values(['date', 'pay_id']).reset_index(drop=True)
print('positive vouchers', len(v), 'total $bn', round(v.amount.sum() / 1e9, 3), 'vendors', v['Vendor ID'].nunique(),
      'agencies', v['Agency ID'].nunique(), 'dates', v.date.min().date(), v.date.max().date())
by = v.groupby('file').agg(n=('amount', 'size'), total=('amount', 'sum'), median=('amount', 'median'),
                           vendors=('Vendor ID', 'nunique'))
print(by)
by.to_csv(BASE + '/results/quarter_summary.csv')
v.groupby('file')['Expenditure Category'].value_counts(normalize=True).unstack().round(4).to_csv(
    BASE + '/results/category_mix_by_quarter.csv')
v.to_parquet(BASE + '/data/vouchers.parquet')
