"""Paired holdout-instance confirmation of the fixed-query comparison."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[1]


def summarize(directory, *, write=True):
    out = Path(directory)
    rows=[json.loads(x) for x in (out/'runs.jsonl').read_text().splitlines()]
    assert len(rows)==300 and len({r['id'] for r in rows})==300
    by={s:{r['seed']:r for r in rows if r['strategy']==s} for s in ['single','majority_5','soft_5']}
    assert all(set(v)==set(range(1001,1101)) for v in by.values())
    contrasts=[]
    for a,b in [('soft_5','majority_5'),('soft_5','single')]:
     d=np.array([by[a][seed]['accuracy']-by[b][seed]['accuracy'] for seed in sorted(by[a])])
     mean=float(d.mean());se=float(d.std(ddof=1)/np.sqrt(len(d)))
     # Bonferroni family-wise 95% intervals for two contrasts.
     half=float(t.ppf(1-.05/(2*2),len(d)-1)*se)
     contrasts.append(dict(comparison=f'{a} - {b}',mean=mean,low=mean-half,high=mean+half,n=len(d)))
    if write:
        (out/'confirmation.json').write_text(json.dumps(contrasts,indent=2)+'\n')
    return contrasts


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=ROOT/'results/confirmation')
    args = parser.parse_args()
    for contrast in summarize(args.output):
        print(contrast)
