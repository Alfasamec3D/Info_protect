import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
from check_results import verify_grid
from puf_attacks.experiments import jobs, run_one
import json
import tempfile


class ReportingTests(unittest.TestCase):
    def test_wrong_grid_of_correct_length(self):
        for observed in ([1, 1], [1, 3]):
            with self.assertRaisesRegex(ValueError, 'grid mismatch'):
                verify_grid(observed, [1, 2], 'fixture')

    def test_selected_epoch_is_local_to_winning_restart(self):
        config = json.loads((ROOT/'configs/smoke.json').read_text())
        job = next(jobs(config))
        with tempfile.TemporaryDirectory() as temp, patch('puf_attacks.experiments.Attack') as factory:
            model = factory.return_value
            model.trace = [dict(restart=0, epoch=1, validation_loss=.6),
                           dict(restart=1, epoch=1, validation_loss=.3),
                           dict(restart=1, epoch=2, validation_loss=.4)]
            model.predict.side_effect = lambda c: np.ones(len(c))
            model.converged = None
            out = Path(temp)
            (out/'traces').mkdir()
            row = run_one(config, job, out)
            self.assertEqual((row['total_epochs'], row['selected_restart'], row['validation_selected_epochs']),
                             (3, 1, 1))

    def test_partial_stopping_group_rejected_before_training(self):
        sys.path.insert(0, str(ROOT/'research/stopping'))
        from run import run
        config = json.loads((ROOT/'configs/stopping_pilot.json').read_text())
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            cfg = out/'config.json'
            cfg.write_text(json.dumps(config))
            journal = out/'runs.jsonl'
            journal.write_text(json.dumps(dict(seed=1, sigma=.25, budget=4096, cap=5, method='single'))+'\n')
            with self.assertRaisesRegex(ValueError, 'without provenance'):
                run(cfg, out)
            import platform
            import scipy
            from run import signature
            (out/'manifest.json').write_text(json.dumps(dict(config=config, sha256=signature(config),
                numpy=np.__version__, scipy=scipy.__version__, python=platform.python_version(),
                note='all queries charged; test probabilities evaluator-only')))
            with self.assertRaisesRegex(ValueError, 'incomplete or duplicate'):
                run(cfg, out)
