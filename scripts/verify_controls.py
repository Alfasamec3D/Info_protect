"""Rerun the constant controls and record the scope of the numerical review."""
import contextlib
import datetime
import io
import json
import os
import platform
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import scipy
from check_results import ROOT, check_study, require
from puf_attacks.experiments import jobs, run_one

OUT = ROOT/'results/review'


def cases():
    for study in ('smoke', 'baseline'):
        config = json.loads((ROOT/'configs'/f'{study}.json').read_text())
        archived = {r['id']: r for r in check_study(study)} if study == 'baseline' else {}
        with tempfile.TemporaryDirectory() as temp:
            scratch = Path(temp)
            (scratch/'models').mkdir()
            (scratch/'traces').mkdir()
            for job in jobs(config):
                if job['model'] == 'majority':
                    row = run_one(config, job, scratch)
                    if archived:
                        old = archived[row['id']]
                        for metric in ('accuracy', 'noisy_accuracy', 'queries_used', 'positive_prediction_rate'):
                            require(row[metric] == old[metric], f'{study}: control mismatch {row["id"]} {metric}')
                    yield dict(study=study, **job, accuracy=row['accuracy'], queries=row['queries_used'])


def flatten(suite):
    for case in suite:
        if isinstance(case, unittest.TestSuite):
            yield from flatten(case)
        else:
            yield case


if __name__ == '__main__':
    os.chdir(ROOT)
    excluded = {'test_core.ModelTests.test_learns_and_roundtrips', 'test_core.ModelTests.test_product_learns_xor',
                'test_core.ExperimentTests.test_budget_resume_and_provenance'}
    tests = []
    for folder in ('tests','research/stopping'):
        tests.extend(flatten(unittest.TestLoader().discover(str(ROOT/folder))))
    selected = [case for case in tests if case.id() not in excluded]
    names = [case.id() for case in selected]
    with contextlib.redirect_stdout(io.StringIO()):
        result = unittest.TextTestRunner(verbosity=2).run(unittest.TestSuite(selected))
    if not result.wasSuccessful() or result.skipped:
        raise SystemExit(1)
    rows = list(cases())
    evidence = dict(date=datetime.date.today().isoformat(), python=platform.python_version(),
                    numpy=np.__version__, scipy=scipy.__version__, passed=names,
                    not_run=sorted(case.id() for case in tests if case.id() in excluded), controls=rows)
    OUT.mkdir(exist_ok=True)
    (OUT/'verification.json').write_text(json.dumps(evidence, indent=2)+'\n')
    print(f'{len(names)} tests, {len(rows)} constant controls')
