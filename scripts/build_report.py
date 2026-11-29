"""Build one report and one presentation from the complete PUF results."""
import argparse
import csv
import json
import os
from pathlib import Path
import re
from string import Template
import sys
import tempfile
import textwrap

os.environ.setdefault('MPLCONFIGDIR', '/tmp/puf-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TEMPLATES = Path(__file__).resolve().parent / 'templates'
sys.path.insert(0, str(ROOT / 'src'))
from puf_attacks.experiments import mean_ci
from puf_attacks.stopping.analysis import summarize as summarize_adaptive
from confirmation import summarize as summarize_confirmation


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


def context(results):
    baseline = verify_complete(results / 'baseline')
    budget = verify_complete(results / 'query_budget')
    confirmation = verify_complete(results / 'confirmation')
    stopping = verify_complete(results / 'stopping_confirmatory', adaptive=True)
    summarize_adaptive(results / 'stopping_confirmatory', verbose=False)
    confirmation_contrasts = summarize_confirmation(results / 'confirmation')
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


def wrapped(text, width=76):
    lines = []
    for paragraph in text.split('\n'):
        lines.extend(textwrap.wrap(paragraph, width, break_on_hyphens=False) or [''])
    return lines


def check_bounds(figure, element):
    figure.canvas.draw()
    bounds = element.get_window_extent(figure.canvas.get_renderer()).transformed(figure.transFigure.inverted())
    if bounds.x1 > .97 or bounds.y0 < .07:
        raise ValueError(f'Text exceeds page bounds: {element.get_text()[:80]}')


def report_pages(pdf, sections, results):
    page = 0
    for index, section in enumerate(sections):
        title = section['title'] if index == 0 else f"{index}. {section['title']}"
        lines = wrapped(section['text'])
        for offset in range(0, len(lines), 35):
            figure = plt.figure(figsize=(8.27, 11.69))
            figure.text(.08, .95, '\n'.join(textwrap.wrap(title, 48)), fontsize=15, weight='bold', va='top')
            body = figure.text(.08, .85, '\n'.join(lines[offset:offset+35]), fontsize=10.5, va='top', linespacing=1.55)
            check_bounds(figure, body)
            page += 1
            figure.text(.92, .04, str(page), ha='right', fontsize=9)
            pdf.savefig(figure)
            plt.close(figure)
        images = section['figures']
        for offset in range(0, len(images), 2):
            figure = plt.figure(figsize=(8.27, 11.69))
            figure.text(.08, .95, '\n'.join(textwrap.wrap(title, 48)), fontsize=15, weight='bold', va='top')
            for position, image in enumerate(images[offset:offset+2]):
                axis = figure.add_axes([.05, .5 - position*.39, .9, .36])
                axis.imshow(plt.imread(results / image))
                axis.axis('off')
            page += 1
            figure.text(.92, .04, str(page), ha='right', fontsize=9)
            pdf.savefig(figure)
            plt.close(figure)
    return page


def presentation_pages(pdf, slides):
    for number, (title, bullets) in enumerate(slides, 1):
        figure = plt.figure(figsize=(13.33, 7.5), facecolor='#101b2c')
        figure.text(.06, .91, '\n'.join(textwrap.wrap(title, 62)), fontsize=23, color='white', weight='bold', va='top')
        y = .72
        for bullet in bullets:
            lines = wrapped('• ' + bullet, 85)
            body = figure.text(.065, y, '\n'.join(lines), fontsize=17, color='#e0e8ef', va='top', linespacing=1.4)
            check_bounds(figure, body)
            y -= .115 * len(lines)
        figure.text(.94, .04, f'{number}/{len(slides)}', color='white', ha='right')
        pdf.savefig(figure)
        plt.close(figure)


def build(results, output):
    values = context(results)
    sections = json.loads((TEMPLATES / 'report.json').read_text())
    for section in sections:
        section['text'] = Template(section['text']).substitute(values)
    slides = json.loads((TEMPLATES / 'slides.json').read_text())
    slides = [(title, [Template(line).substitute(values) for line in bullets]) for title, bullets in slides]
    output.mkdir(parents=True, exist_ok=True)
    # Finish both documents before replacing the published copies.
    with tempfile.TemporaryDirectory(prefix='puf-report-', dir=output) as directory:
        staged = Path(directory)
        with PdfPages(staged / 'report.pdf') as pdf:
            pdf.infodict()['Title'] = 'Реализация атак на PUF'
            pages = report_pages(pdf, sections, results)
        with PdfPages(staged / 'slides.pdf') as pdf:
            presentation_pages(pdf, slides)
        for name in ['report.pdf', 'slides.pdf']:
            os.replace(staged / name, output / name)
    print(f'Built {output / "report.pdf"} ({pages} pages) and {output / "slides.pdf"} ({len(slides)} slides)')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Build the unified report and presentation')
    parser.add_argument('--results', type=Path, default=ROOT / 'results')
    parser.add_argument('--output', type=Path, default=ROOT / 'report')
    args = parser.parse_args()
    build(args.results, args.output)
