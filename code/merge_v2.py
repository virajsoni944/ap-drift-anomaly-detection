"""Merge the window-detector runs (tags *w) into the seven-detector result files (tags main, b005, b02, d60).
Run once, after evaluate.py has written both. The paper's numbers come from this two-step procedure:
the seven detectors share one random stream for tie-breaks and sampling, so adding the window detector to
the same run would change those draws. Usage: python3 -I code/merge_v2.py"""
import os
BASE = os.environ.get('M1_BASE', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW = os.environ.get('M1_RAW', os.path.join(BASE, 'raw'))
import json, os
import pandas as pd
R = os.path.join(BASE, 'results') + '/'
B = R
for tag, seeds in [('main', [1, 2, 3, 4, 5]), ('b005', [1, 2, 3]), ('b02', [1, 2, 3]), ('d60', [1, 2, 3])]:
    for s in seeds:
        base = json.load(open(f'{B}res_{tag}_seed{s}.json'))
        add = json.load(open(f'{R}res_{tag}w_seed{s}.json'))
        if any(k in base['models'] for k in add['models']):
            print(tag, s, 'already merged'); continue
        assert (base['budget'], base['delay'], base['n_eval'], base['n_pos']) == (add['budget'], add['delay'], add['n_eval'], add['n_pos'])
        models = {}
        for k, v in base['models'].items():            # keep the window model next to the other monthly model
            models[k] = v
            if k == 'Logistic regression (monthly retrain)':
                models.update(add['models'])
        base['models'] = models
        json.dump(base, open(f'{R}res_{tag}_seed{s}.json', 'w'), indent=1)
        w = pd.concat([pd.read_csv(f'{B}weekly_{tag}_seed{s}.csv'), pd.read_csv(f'{R}weekly_{tag}w_seed{s}.csv')])
        w.to_csv(f'{R}weekly_{tag}_seed{s}.csv', index=False)
        print(tag, s, len(base['models']), 'models')
