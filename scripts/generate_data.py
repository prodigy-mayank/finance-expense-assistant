"""Synthetic test fixture, not bank data or real fraud labels."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
def generate(rows=100000, seed=42):
    rng = np.random.default_rng(seed)
    cats = np.array(['Meals','Travel','Office','Software','Utilities'])
    merchants = {'Meals':['Cafe lunch','Restaurant dinner','Team breakfast'],
                 'Travel':['Taxi trip','Train ticket','Flight booking'],
                 'Office':['Printer paper','Office stationery','Desk supplies'],
                 'Software':['Cloud subscription','Software license','Hosting invoice'],
                 'Utilities':['Electricity bill','Internet service','Water bill']}
    cat = rng.choice(cats, rows)
    amount = np.clip(rng.lognormal(6.4, .65, rows), 10, 9000)
    hour = rng.integers(8, 21, rows)
    injected = rng.random(rows) < .025
    amount[injected] *= rng.uniform(25, 80, injected.sum())
    hour[injected] = rng.integers(0, 5, injected.sum())
    df = pd.DataFrame({'transaction_id':[f'SYN-{seed}-{i:07}' for i in range(rows)],
       'description':[str(rng.choice(merchants[c])) + f' reference {i}' for i,c in enumerate(cat)],
       'category':cat,'amount':amount.round(2),'currency':'INR',
       'occurred_at':pd.Timestamp('2025-01-01') + pd.to_timedelta(np.arange(rows)//200,unit='D') + pd.to_timedelta(hour,unit='h'),
       'receipt_present':rng.random(rows) > .06,
       'is_injected_anomaly':injected.astype(int),'data_origin':'synthetic_generated'})
    return df
if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('--rows',type=int,default=100000);p.add_argument('--seed',type=int,default=42);a=p.parse_args()
    if a.rows < 1000: p.error('Use at least 1000 rows for train/validation/test splits')
    ROOT.joinpath('data').mkdir(exist_ok=True)
    generate(a.rows,a.seed).to_csv(ROOT/'data/synthetic_transactions.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    print(f'Generated {a.rows:,} explicitly synthetic rows')
