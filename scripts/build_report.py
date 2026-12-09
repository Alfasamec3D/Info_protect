"""Compile the report and presentation from completed PUF experiments."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import shutil
from statistics import mean
from string import Template
import subprocess
import sys
import tempfile

import re
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TEMPLATES = Path(__file__).resolve().parent / 'templates'
sys.path.insert(0, str(ROOT / 'src'))
from puf_attacks.experiments import mean_ci
from puf_attacks.stopping.analysis import summarize as summarize_adaptive
from confirmation import summarize as summarize_confirmation

BASELINE_MODELS = ('majority', 'raw_lr', 'lr', 'xor_lr', 'mlp')
BUDGET_STRATEGIES = ('single', 'majority_3', 'soft_3', 'majority_5', 'soft_5')


def adaptive_statistics(directory):
    """Analyze a temporary copy so the historical analyzer leaves results intact."""
    with tempfile.TemporaryDirectory(prefix='puf-adaptive-summary-') as temporary:
        copied = Path(temporary)
        for name in ('manifest.json', 'runs.jsonl'):
            shutil.copyfile(directory / name, copied / name)
        return summarize_adaptive(copied, verbose=False)


def read_complete(directory, *, adaptive=False):
    config = json.loads((directory / 'manifest.json').read_text())['config']
    rows = [json.loads(line) for line in (directory / 'runs.jsonl').read_text().splitlines()]
    dimensions = ('seeds', 'sigmas', 'budgets', 'caps') if adaptive else (
        'seeds', 'chains', 'budgets', 'noise', 'strategies', 'models'
    )
    expected = 4 if adaptive else 1
    for key in dimensions:
        expected *= len(config[key])
    if len(rows) != expected:
        raise ValueError(f'{directory}: expected {expected} results, found {len(rows)}')
    return config, rows


def percent(value, digits=2):
    return f'{100 * value:.{digits}f}'


def number(value):
    return f'{value:,}'.replace(',', r'\,')


def table_rows(rows):
    return '\n'.join(' & '.join(map(str, cells)) + r' \\' for cells in rows)


def interval(low, high, digits=2):
    return rf'\([{low:.{digits}f};\,{high:.{digits}f}]\)'


def baseline_values(config, runs):
    total = max(config['budgets'])
    training = total - config['validation_queries']
    groups = defaultdict(list)
    for row in runs:
        if row['budget'] == total and row['noise'] == 0 and row['strategy'] == 'single':
            groups[row['k'], row['model']].append(row['accuracy'])

    report_rows = []
    slide_rows = []
    for k in sorted(config['chains']):
        cells = []
        for model in BASELINE_MODELS:
            scores = groups[k, model]
            if not scores:
                raise ValueError(f'Missing baseline results for k={k}, model={model}')
            center, low, high = mean_ci(scores)
            ci = interval(100 * low, 100 * high) if low is not None else '—'
            cells.append(rf'\shortstack{{{percent(center)}\\\scriptsize {ci}}}')
        scores = groups[k, 'xor_lr']
        successes = f'{sum(score >= .95 for score in scores)}/{len(scores)}'
        report_rows.append((k, *cells, successes))
        slide_rows.append((k, percent(mean(groups[k, 'lr'])), percent(mean(scores)), successes))

    return dict(baseline_table=table_rows(report_rows), baseline_slide=table_rows(slide_rows),
                baseline_training=number(training), baseline_instances=len(config['seeds']))


def budget_values(config, runs, confirmation, contrasts):
    groups = defaultdict(list)
    for row in runs:
        groups[row['noise'], row['budget'], row['strategy']].append(row['accuracy'])
    budget_rows = [
        (noise, rf'\({number(budget)}\)',
         *(percent(mean(groups[noise, budget, strategy])) for strategy in BUDGET_STRATEGIES))
        for noise in sorted(config['noise'])
        for budget in sorted(config['budgets'])
    ]
    confirmation_rows = []
    for contrast in contrasts:
        left, right = contrast['comparison'].split(' - ')
        left = left.replace('_', r'\_')
        right = right.replace('_', r'\_')
        confirmation_rows.append((
            rf'\texttt{{{left}}} \(-\) \texttt{{{right}}}',
            rf'\({100 * contrast["mean"]:+.3f}\)',
            interval(100 * contrast['low'], 100 * contrast['high'], 3),
        ))
    return dict(budget_table=table_rows(budget_rows), budget_instances=len(config['seeds']),
                validation_queries=config['validation_queries'],
                confirmation_table=table_rows(confirmation_rows),
                confirmation_budget=number(confirmation['budgets'][0]),
                confirmation_noise=confirmation['noise'][0],
                confirmation_instances=contrasts[0]['n'])


def adaptive_values(config, means, contrasts):
    mse = {(r['sigma'], r['budget'], r['cap'], r['method']): r['probability_mse'] for r in means}
    primary = [r for r in contrasts if r['primary']]
    rows = []
    improvements = []
    plot_rows = []
    plot_labels = []
    for index, row in enumerate(primary, 1):
        cell = row['sigma'], row['budget'], row['cap']
        old = mse[(*cell, 'unweighted')]
        new = mse[(*cell, 'count_likelihood')]
        improvement = 1 - new / old
        improvements.append(improvement)
        rows.append((
            row['sigma'], rf'\({number(row["budget"])}\)', row['cap'],
            f'{1000 * old:.3f}', f'{1000 * new:.3f}',
            interval(1000 * row['ci_low'], 1000 * row['ci_high'], 3),
            percent(improvement, 1),
        ))
        center = row['difference']
        plot_rows.append(f'{1000 * center:.6f} {index} '
                         f'{1000 * (center - row["ci_low"]):.6f} '
                         f'{1000 * (row["ci_high"] - center):.6f}')
        plot_labels.append(rf'\({row["sigma"]}/{row["budget"]}/{row["cap"]}\)')
    return dict(stopping_table=table_rows(rows), stopping_cells=len(primary),
                stopping_instances=len(config['seeds']),
                stopping_reduction=f'{percent(min(improvements), 0)}–{percent(max(improvements), 0)}',
                stopping_significant=sum(r['ci_high'] < 0 for r in primary),
                stopping_plot_rows='\n'.join(row + r'\\' for row in plot_rows),
                stopping_plot_labels=','.join(plot_labels),
                stopping_plot_end=len(primary) + .6)


def stage_figures(results, staged, baseline_config, budget_config):
    figures = staged / 'figures'
    figures.mkdir()
    sources = {}
    for k in baseline_config['chains']:
        sources[f'plot_baseline_{k}'] = results / 'baseline' / 'figures' / f'k{k}_noise0.0'
    for noise in budget_config['noise']:
        if noise:
            key = f'plot_budget_{noise}'.replace('.', '_')
            sources[key] = results / 'query_budget' / 'figures' / f'k1_noise{noise}'
    values = {}
    for key, source in sources.items():
        pdf = source.parent / f'{source.name}.pdf'
        png = source.parent / f'{source.name}.png'
        original = pdf if pdf.is_file() else png
        name = key.replace('_', '-') + original.suffix
        shutil.copyfile(original, figures / name)
        values[key] = f'figures/{name}'
    return values


def context(results, staged):
    baseline, baseline_runs = read_complete(results / 'baseline')
    budget, budget_runs = read_complete(results / 'query_budget')
    confirmation, confirmation_runs = read_complete(results / 'confirmation')
    adaptive, adaptive_runs = read_complete(results / 'stopping_confirmatory', adaptive=True)
    confirmation_contrasts = summarize_confirmation(results / 'confirmation', write=False)
    adaptive_means, adaptive_contrasts = adaptive_statistics(results / 'stopping_confirmatory')
    with (results / 'fisher' / 'summary.csv').open(encoding='utf-8', newline='') as handle:
        fisher_rows = [
            (int(r['repeats']), f'{float(r["mean"]):.2f}',
             f'{float(r["variance_ratio"]):.2f}', int(r['predicted_ratio']))
            for r in csv.DictReader(handle)
        ]

    return dict(
        baseline_runs=number(len(baseline_runs)), budget_runs=number(len(budget_runs)),
        confirmation_runs=number(len(confirmation_runs)), stopping_runs=number(len(adaptive_runs)),
        fisher_table=table_rows(fisher_rows),
        **baseline_values(baseline, baseline_runs),
        **budget_values(budget, budget_runs, confirmation, confirmation_contrasts),
        **adaptive_values(adaptive, adaptive_means, adaptive_contrasts),
        **stage_figures(results, staged, baseline, budget),
    )


def read_csv(directory, name='runs.csv'):
    with (directory / name).open() as handle:
        return list(csv.DictReader(handle))


def percentage(value):
    return f'{100 * float(value):.2f}%'


def verify_complete(directory, adaptive=False):
    manifest = json.loads((directory / 'manifest.json').read_text())
    config = manifest['config']
    rows = [json.loads(line) for line in (directory / 'runs.jsonl').read_text().splitlines()]
    if adaptive:
        expected = len(config['seeds']) * len(config['sigmas']) * len(config['budgets']) * len(config['caps']) * 4
    else:
        expected = len(config['seeds']) * len(config['chains']) * len(config['budgets']) * len(config['noise']) * len(config['strategies']) * len(config['models'])
    if len(rows) != expected:
        raise ValueError(f'{directory}: expected {expected} results, found {len(rows)}')
    return rows


def report_context(results):
    baseline = verify_complete(results / 'baseline')
    budget = verify_complete(results / 'query_budget')
    confirmation = verify_complete(results / 'confirmation')
    stopping = verify_complete(results / 'stopping_confirmatory', adaptive=True)
    adaptive_statistics(results / 'stopping_confirmatory')
    confirmation_contrasts = summarize_confirmation(results / 'confirmation', write=False)
    values = dict(baseline_runs=len(baseline), budget_runs=len(budget),
                  confirmation_runs=len(confirmation), stopping_runs=len(stopping))
    lines = ['Согласие с чистой функцией PUF при 10000 обучающих CRP и 256 валидационных ответах.']
    slide = []
    for chains in sorted({row['k'] for row in baseline}):
        lines.append(f'\n{chains}-XOR Arbiter PUF')
        for model in ['majority', 'raw_lr', 'lr', 'xor_lr', 'mlp']:
            rows = [r for r in baseline if r['k'] == chains and r['budget'] == 10256 and r['model'] == model]
            if not rows:
                raise ValueError('The report requires the complete baseline configuration')
            mean, low, high = mean_ci([r['accuracy'] for r in rows])
            lines.append(f'{model} — {percentage(mean)}, 95% CI [{percentage(low)}, {percentage(high)}]')
            if model == 'xor_lr':
                successes = sum(r['accuracy'] >= .95 for r in rows)
                lines.append(f'Успешных атак с accuracy ≥95% — {successes} из {len(rows)}.')
                slide.append(f'{chains}-XOR {percentage(mean)}')
    values['baseline_table'] = '\n'.join(lines)
    values['baseline_slide'] = 'Структурная атака при 10000 CRP — ' + ', '.join(slide)
    groups = {}
    for row in budget:
        key = row['noise'], row['budget'], row['strategy']
        groups.setdefault(key, []).append(row['accuracy'])
    values['budget_table'] = '\n'.join(
        f'σ={noise}, B={size}, {strategy} — {percentage(np.mean(accuracy))}'
        for (noise, size, strategy), accuracy in sorted(groups.items())
    )
    values['confirmation_table'] = '\n'.join(
        f"{r['comparison']} — {100*r['mean']:.3f} п.п., парный интервал "
        f"[{100*r['low']:.3f}, {100*r['high']:.3f}] п.п. "
        'Использована поправка Bonferroni на два сравнения по 100 независимым экземплярам.'
        for r in confirmation_contrasts
    )
    contrast = confirmation_contrasts[0]
    values['confirmation_slide'] = f"100 новых PUF — soft_5 против majority_5, Δ={100*contrast['mean']:.2f} п.п."
    values['fisher_table'] = '\n'.join(
        f"r={r['repeats']}, средняя информация {float(r['mean']):.2f}, "
        f"отношение дисперсий {float(r['variance_ratio']):.2f}, теория {r['predicted_ratio']}."
        for r in read_csv(results / 'fisher', 'summary.csv')
    )
    contrasts = read_csv(results / 'stopping_confirmatory', 'contrasts.csv')
    means = read_csv(results / 'stopping_confirmatory', 'summary.csv')
    primary = [r for r in contrasts if r['primary'] == 'True']
    improvements = []
    lines = []
    for row in primary:
        cell = {r['method']: r for r in means if (r['sigma'], r['budget'], r['cap']) == (row['sigma'], row['budget'], row['cap'])}
        old = float(cell['unweighted']['probability_mse'])
        new = float(cell['count_likelihood']['probability_mse'])
        improvement = 100 * (1 - new / old)
        improvements.append(improvement)
        lines.append(f"σ={row['sigma']}, B={row['budget']}, M={row['cap']}\n"
                     f"MSE {old:.6f} → {new:.6f}, снижение {improvement:.1f}%.\n"
                     f"Δ={float(row['difference']):.6f}, семейный 95% CI "
                     f"[{float(row['ci_low']):.6f}, {float(row['ci_high']):.6f}].\n")
    values['stopping_table'] = '\n'.join(lines)
    values['stopping_count_slide'] = f"{len({r['seed'] for r in stopping})} экземпляров, {len(primary)} режимов, {len(stopping)} обучений."
    values['stopping_effect_slide'] = f'Снижение MSE вероятностей относительно unweighted — {min(improvements):.0f}–{max(improvements):.0f}%.'
    significant = sum(float(r['ci_high']) < 0 for r in primary)
    values['stopping_significance_slide'] = f'Интервалы ниже нуля в {significant} из {len(primary)} сравнений после Bonferroni.'
    return values


def compile_pdf(engine, staged, name):
    command = [engine, '-no-shell-escape', '-halt-on-error', '-interaction=nonstopmode',
               '-file-line-error', f'{name}.tex']
    # Resolve cross-references in the article and the total frame count in Beamer.
    for _ in range(2):
        run = subprocess.run(command, cwd=staged, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace')
        if run.returncode:
            tail = '\n'.join(run.stdout.splitlines()[-25:])
            raise RuntimeError(f'{Path(engine).name} could not compile {name}.tex:\n{tail}')


def latex_text(text):
    symbols = {'Δ': r'\Delta', 'Σ': r'\Sigma', 'Φ': r'\Phi',
               'α': r'\alpha', 'β': r'\beta', 'ε': r'\varepsilon',
               'θ': r'\theta', 'σ': r'\sigma', 'φ': r'\varphi',
               '·': r'\cdot', '±': r'\pm', '∈': r'\in', '−': '-',
               '√': r'\surd', '≠': r'\ne', '≤': r'\le', '≥': r'\ge',
               '→': r'\to', '²': '{}^2', '³': '{}^3'}
    special = {'\\': r'\textbackslash{}', '&': r'\&', '%': r'\%',
               '_': r'\_', '#': r'\#', '$': r'\$', '{': r'\{', '}': r'\}'}
    return ''.join(r'\ensuremath{' + symbols[c] + '}' if c in symbols
                   else special.get(c, c) for c in str(text)).replace('\n', '\n\\par\n')


def build(results, output, only='all'):
    names = ('report', 'slides') if only == 'all' else (only,)
    engines = {}
    for name in names:
        compiler = 'pdflatex' if name == 'report' else 'xelatex'
        engines[name] = shutil.which(compiler)
        if engines[name] is None:
            raise RuntimeError(f'{compiler} is required to build {name}. See README.md.')
    output.mkdir(parents=True, exist_ok=True)
    # Publish only after every requested document has compiled successfully.
    with tempfile.TemporaryDirectory(prefix='.puf-report-', dir=output) as directory:
        staged = Path(directory)
        if 'report' in names:
            values = {key: latex_text(value) for key, value in report_context(results).items()}
            source = Template((TEMPLATES / 'report.tex').read_text(encoding='utf-8'))
            (staged / 'report.tex').write_text(source.substitute(values), encoding='utf-8')
            for image in re.findall(r'\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}', source.template):
                target = staged / image
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(results / image, target)
        if 'slides' in names:
            values = context(results, staged)
            shutil.copyfile(TEMPLATES / 'common.tex', staged / 'common.tex')
            for name in ('adaptive_plots', 'slides'):
                source = Template((TEMPLATES / f'{name}.tex').read_text(encoding='utf-8'))
                (staged / f'{name}.tex').write_text(source.substitute(values), encoding='utf-8')
        for name in names:
            compile_pdf(engines[name], staged, name)
        for name in names:
            (staged / f'{name}.pdf').replace(output / f'{name}.pdf')
            print(f'Built {output / (name + ".pdf")}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Build the report with pdfLaTeX and the presentation with XeLaTeX')
    parser.add_argument('--results', type=Path, default=ROOT / 'results')
    parser.add_argument('--output', type=Path, default=ROOT / 'report')
    parser.add_argument('--only', choices=['all', 'report', 'slides'], default='all')
    args = parser.parse_args()
    try:
        build(args.results.resolve(), args.output.resolve(), args.only)
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f'{parser.prog}: {error}\n')
