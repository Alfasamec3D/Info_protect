"""Read-only verification of the five archived study grids and Fisher simulation."""
import csv
import hashlib
import json
import math
import subprocess
import sys
from itertools import product
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from puf_attacks.experiments import fingerprint, jobs

FIXED = ('baseline', 'query_budget', 'confirmation')
STOPPED = ('stopping_pilot', 'stopping_confirmatory')
METHODS = ('unweighted', 'count_likelihood', 'fixed5', 'single')
# First committed snapshot containing the source bytes of the three fixed-repeat archives.
ARCHIVE_REVISION = 'e55877687387362a79039efa0f26fce13a2433a8'
STOPPED_REVISION = 'b8d12e7d7f638fd3846538d0a72da4ef2ebc1dee'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def verify_grid(observed, expected, label):
    expected = set(expected)
    actual = set(observed)
    require(len(observed) == len(actual) and actual == expected,
            f'{label}: grid mismatch, {len(observed)-len(actual)} duplicate(s), '
            f'{len(expected-actual)} missing, {len(actual-expected)} unexpected')


def fixed_signature(config, stored):
    if fingerprint(config) == stored:
        return
    h = hashlib.sha256(json.dumps(config, sort_keys=True).encode())
    tree = subprocess.check_output(['git', 'ls-tree', '--name-only', ARCHIVE_REVISION + ':src/puf_attacks'],
                                  cwd=ROOT, text=True)
    for name in sorted(s for s in tree.splitlines() if s.endswith('.py')):
        h.update(name.encode())
        h.update(subprocess.check_output(['git', 'show', f'{ARCHIVE_REVISION}:src/puf_attacks/{name}'], cwd=ROOT))
    require(h.hexdigest() == stored, 'archived source/config fingerprint mismatch')


def check_study(name):
    out = ROOT / 'results' / name
    config = read_json(ROOT / 'configs' / (name + '.json'))
    manifest = read_json(out / 'manifest.json')
    require(config == manifest['config'], f'{name}: config differs from manifest')
    rows = [json.loads(s) for s in (out / 'runs.jsonl').read_text().splitlines()]
    with (out / 'runs.csv').open(newline='') as source:
        mirror = list(csv.DictReader(source))
    require(len(rows) == len(mirror), f'{name}: CSV length')
    for i, (r, c) in enumerate(zip(rows, mirror), 1):
        require({k: '' if v is None else str(v) for k, v in r.items()} == c,
                f'{name}: CSV differs from JSONL at row {i}')
    if name in FIXED:
        fixed_signature(config, manifest['fingerprint'])
        planned = list(jobs(config))
        fields = list(planned[0])
        verify_grid([tuple(r[k] for k in fields) for r in rows],
                    (tuple(j[k] for k in fields) for j in planned), name)
        for r in rows:
            key = digest(json.dumps({k: r[k] for k in fields}, sort_keys=True).encode())[:20]
            require(key == r['id'], f'{name}: job ID {key}')
            v, b, n = config['validation_queries'], r['budget'], r['repeats']
            require(r['validation_queries'] == v and r['train_unique'] == (b-v)//n
                    and r['queries_used'] == v+n*r['train_unique']
                    and r['test_size'] == config['test_size'] and r['n'] == config['n'],
                    f'{name}: budget or dimensions {key}')
            require((out/'traces'/f'{key}.json').is_file(), f'{name}: missing trace {key}')
            require(0 <= r['noisy_accuracy'] <= 1, f'{name}: noisy accuracy {key}')
    else:
        files = ('research/stopping/run.py', 'research/stopping/method.py', 'src/puf_attacks/puf.py')
        for revision in (None, STOPPED_REVISION):
            h = hashlib.sha256(json.dumps(config, sort_keys=True).encode())
            for path in files:
                h.update(Path(path).name.encode())
                data = ((ROOT/path).read_bytes() if revision is None else
                        subprocess.check_output(['git','show',f'{revision}:{path}'], cwd=ROOT))
                h.update(data)
            if h.hexdigest() == manifest['sha256']:
                break
        else:
            raise ValueError(f'{name}: source/config fingerprint')
        fields = ('seed', 'sigma', 'budget', 'cap', 'method')
        verify_grid([tuple(r[k] for k in fields) for r in rows],
                    product(config['seeds'], config['sigmas'], config['budgets'], config['caps'], METHODS), name)
        for r in rows:
            b, q, u, m = (r[k] for k in ('budget', 'queries', 'unique', 'cap'))
            if r['method'] == 'single':
                valid = q == u == b
            elif r['method'] == 'fixed5':
                valid = q == 5*u and 0 <= b-q < 5
            else:
                valid = 3*u <= q <= m*u and 0 <= b-q < m
            require(valid and r['converged'] is True, f'{name}: budget or convergence at {r["seed"]}')
            require(0 <= r['probability_mse'] <= 1 and 0 <= r['expected_accuracy'] <= 1
                    and math.isfinite(r['expected_nll']) and r['expected_nll'] >= 0, f'{name}: metric')
    for r in rows:
        key = r['id'] if name in FIXED else '_'.join(str(r[k]) for k in fields)
        require(0 <= r['accuracy'] <= 1 and (out/'models'/f'{key}.npz').is_file(), f'{name}: record {key}')
    return rows


def check_fisher():
    out = ROOT/'results/fisher'
    m = read_json(out/'manifest.json')
    for path, field in [('scripts/fisher_experiment.py','source_sha256'), ('src/puf_attacks/puf.py','puf_source_sha256')]:
        require(digest((ROOT/path).read_bytes()) == m[field], 'Fisher source hash')
    with (out/'trials.csv').open() as source:
        rows = list(csv.DictReader(source))
    repeats = (1, 3, 5)
    verify_grid([(int(r['repeats']), int(r['trial'])) for r in rows], product(repeats, range(m['trials'])), 'Fisher')
    require(all(int(r['queries']) == m['queries'] and math.isfinite(float(r['information']))
                and float(r['information']) >= 0 for r in rows), 'Fisher observation')
    with (out/'summary.csv').open() as source:
        summary = list(csv.DictReader(source))
    verify_grid([int(s['repeats']) for s in summary], repeats, 'Fisher summary')
    values = {n: np.array([float(r['information']) for r in rows if int(r['repeats']) == n]) for n in repeats}
    for r in summary:
        n = int(r['repeats'])
        variance = values[n].var(ddof=1)
        require(int(r['trials']) == len(values[n]) and int(r['predicted_ratio']) == n
                and np.allclose([float(r[k]) for k in ('mean','variance','variance_ratio')],
                                [values[n].mean(), variance, variance/values[1].var(ddof=1)], rtol=1e-11, atol=0),
                f'Fisher summary, repeats={n}')
    return summary


if __name__ == '__main__':
    for study in FIXED + STOPPED:
        print(f'{study}: {len(check_study(study))} verified records')
    print(f"Fisher: {sum(int(r['trials']) for r in check_fisher())} verified designs")
