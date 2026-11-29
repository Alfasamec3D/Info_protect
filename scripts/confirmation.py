"""Paired contrasts for the independent fixed-repeat cohort."""
import json
from pathlib import Path
import numpy as np
from scipy.stats import t
from check_results import check_study


def contrasts(rows):
    groups = {}
    for r in rows:
        groups.setdefault(r['strategy'], {})[r['seed']] = r['accuracy']
    results = []
    for reference in ('majority_5', 'single'):
        differences = np.array([a-groups[reference][s] for s, a in groups['soft_5'].items()])
        n = len(differences)
        mean = float(differences.mean())
        half = float(t.isf(.05/4, n-1)*differences.std(ddof=1)/np.sqrt(n))
        results.append(dict(comparison=f'soft_5 - {reference}', mean=mean, low=mean-half, high=mean+half, n=n))
    return results


if __name__ == '__main__':
    out = Path(__file__).resolve().parents[1]/'results/confirmation/confirmation.json'
    out.write_text(json.dumps(contrasts(check_study('confirmation')), indent=2)+'\n')
