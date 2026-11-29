"""Statistics and figures for outcome-dependent repeated measurements."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', '/tmp/puf-matplotlib')
import numpy as np
from scipy.stats import t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .method import stopped_mean
from .experiments import verify_signature


def summarize(directory, verbose=True, *, write=True):
    OUT=Path(directory)
    manifest=json.loads((OUT/'manifest.json').read_text())
    config=manifest['config']
    if not verify_signature(config, manifest['sha256']):
        raise ValueError('source has changed')
    rows=[json.loads(s) for s in (OUT/'runs.jsonl').read_text().splitlines()]
    expected=len(config['seeds'])*len(config['sigmas'])*len(config['budgets'])*len(config['caps'])*4
    assert len(rows)==expected
    assert len({(r['seed'],r['sigma'],r['budget'],r['cap'],r['method']) for r in rows})==expected
    assert all(r['converged'] for r in rows)
    assert all(r['queries']<=r['budget'] for r in rows)
    assert all(r['budget']-r['queries']<r['cap'] for r in rows if r['method'] in ['unweighted','count_likelihood'])
    contrasts=[];means=[]
    for sigma in config['sigmas']:
     for budget in config['budgets']:
      for cap in config['caps']:
       cell=[r for r in rows if (r['sigma'],r['budget'],r['cap'])==(sigma,budget,cap)]
       by={method:{r['seed']:r for r in cell if r['method']==method}
           for method in ['unweighted','count_likelihood','fixed5','single']}
       for method,items in by.items():
        means.append(dict(sigma=sigma,budget=budget,cap=cap,method=method,
           **{metric:float(np.mean([r[metric] for r in items.values()]))
              for metric in ['probability_mse','expected_nll','accuracy','queries','unique']}))
       for a,b in [('count_likelihood','unweighted'),('count_likelihood','single')]:
        for metric in ['probability_mse','expected_nll','accuracy']:
         delta=np.array([by[a][s][metric]-by[b][s][metric] for s in config['seeds']])
         primary=(a,b,metric)==('count_likelihood','unweighted','probability_mse')
         n=len(delta);mean=float(delta.mean())
         half=float(t.ppf(1-.05/(2*(len(config['sigmas'])*len(config['budgets'])*len(config['caps']) if primary else 1)),n-1)*delta.std(ddof=1)/np.sqrt(n))
         contrasts.append(dict(sigma=sigma,budget=budget,cap=cap,a=a,b=b,metric=metric,primary=primary,
                               n=n,difference=mean,ci_low=mean-half,ci_high=mean+half))
    if not write:
        return means, contrasts
    for name,data in [('contrasts',contrasts),('summary',means)]:
     with (OUT/f'{name}.csv').open('w',newline='') as f:
      writer=csv.DictWriter(f,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
    primary=[r for r in contrasts if r['primary']]
    if verbose: print('All models:',len(rows),'Primary contrasts:')
    if verbose:
     for r in primary:print(r)
    # Standalone figures.
    p=np.linspace(0,1,501)
    fig,ax=plt.subplots(figsize=(7,4.5),layout='constrained')
    ax.plot(p,p,'--',color='gray',label='fixed repeats: E[Q]=p')
    for cap in [5,15]:ax.plot(p,stopped_mean(p,cap),label=f'stop at 3 or {cap}')
    ax.set(xlabel='True response probability p',ylabel='Expected soft label E[Q]',title='Outcome-dependent stopping distorts calibration')
    ax.legend();ax.grid(alpha=.25)
    fig.savefig(OUT/'stopping_bias.png',dpi=180);fig.savefig(OUT/'stopping_bias.pdf');plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5),layout='constrained')
    labels=[f"σ={r['sigma']} B={r['budget']} M={r['cap']}" for r in primary]
    y=np.arange(len(primary));v=np.array([r['difference'] for r in primary])
    err=np.array([r['ci_high']-r['difference'] for r in primary])
    ax.errorbar(v,y,xerr=err,fmt='o',capsize=4)
    ax.axvline(0,color='gray',linestyle='--');ax.set_yticks(y,labels)
    ax.set(xlabel='Probability MSE: count likelihood minus unweighted',title=f"{len(config['seeds'])} independent PUFs; family-wise 95% intervals")
    ax.grid(alpha=.25);fig.savefig(OUT/'primary_contrasts.png',dpi=180);fig.savefig(OUT/'primary_contrasts.pdf');plt.close(fig)

    (OUT/'audit.json').write_text(json.dumps(dict(runs=len(rows),expected=expected,instances=len(config['seeds']),
     primary_cells=len(primary),primary_intervals_below_zero=sum(r['ci_high']<0 for r in primary),
     protocol_sha256=hashlib.sha256((Path(__file__).parent/'protocol.json').read_bytes()).hexdigest(),
     all_optimizers_converged=True,source_verified=True),indent=2)+'\n')
    return means, contrasts


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Analyze adaptive-repetition results')
    parser.add_argument('--output', type=Path, default=Path('results/stopping_confirmatory'))
    args = parser.parse_args()
    summarize(args.output)
