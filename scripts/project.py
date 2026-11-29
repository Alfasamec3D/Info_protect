"""Run and analyze the complete PUF project from one entry point."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from puf_attacks.experiments import run as run_fixed
from puf_attacks.analysis import summarize as summarize_fixed
from puf_attacks.stopping.experiments import run as run_adaptive
from puf_attacks.stopping.analysis import summarize as summarize_adaptive
from confirmation import summarize as summarize_confirmation

FIXED_STAGES = [
    ('baseline', 'baseline.json'),
    ('query_budget', 'query_budget.json'),
    ('confirmation', 'confirmation.json'),
]


def analyze(results):
    for stage, _ in FIXED_STAGES:
        print(f'Analyzing {stage}', flush=True)
        summarize_fixed(results / stage)
    summarize_confirmation(results / 'confirmation')
    print('Analyzing adaptive repetitions', flush=True)
    summarize_adaptive(results / 'stopping_confirmatory')


def run(results):
    for stage, config in FIXED_STAGES:
        print(f'Running {stage}', flush=True)
        run_fixed(ROOT / 'configs' / config, results / stage)
    print('Running adaptive repetitions', flush=True)
    run_adaptive(ROOT / 'configs/stopping_confirmatory.json', results / 'stopping_confirmatory')
    subprocess.run([
        sys.executable, str(ROOT / 'scripts/fisher_experiment.py'),
        '--output', str(results / 'fisher'),
    ], check=True)
    analyze(results)


def main():
    parser = argparse.ArgumentParser(description='Complete PUF experiment workflow')
    commands = parser.add_subparsers(dest='command', required=True)
    experiment = commands.add_parser('run', help='run every experiment and analyze its results')
    experiment.add_argument('--output', type=Path, required=True, help='root directory for this run')
    analysis = commands.add_parser('analyze', help='recalculate statistics for every experiment')
    analysis.add_argument('--results', type=Path, default=ROOT / 'results')
    args = parser.parse_args()
    if args.command == 'run':
        run(args.output.resolve())
    else:
        analyze(args.results.resolve())


if __name__ == '__main__':
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    main()
