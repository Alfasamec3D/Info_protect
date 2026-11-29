"""Build the article and defense slides from verified study and archive data."""
import argparse
import sys
import tempfile
from pathlib import Path

from article import data_source, typeset
from check_results import ROOT, FIXED, STOPPED, check_fisher, check_study, read_json, require
from confirmation import contrasts

sys.path.insert(0, str(ROOT/'research/stopping'))
from analyze import aggregate


def build(out, article_only=False):
    studies = {name: check_study(name) for name in FIXED + STOPPED}
    fisher = check_fisher()
    audit = read_json(ROOT/'results/review/verification.json')
    require(len(audit['controls']) == 62, 'incomplete constant controls')
    config = read_json(ROOT/'configs/stopping_confirmatory.json')
    comparisons, means = aggregate(studies['stopping_confirmatory'], config)
    cells = {}
    for row in means:
        cell = row['sigma'], row['budget'], row['cap']
        cells.setdefault(cell, {})[row['method']] = row['probability_mse']
    reductions = [100*(1-r['count_likelihood']/r['unweighted']) for r in cells.values()]
    pairs = contrasts(studies['confirmation'])
    (out/'values.tex').write_text(data_source(studies, fisher, audit, comparisons, reductions, pairs),
                                  encoding='utf-8')
    typeset(out, 'report')
    if not article_only:
        typeset(out, 'slides')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--article-only', action='store_true', help='rebuild just the article')
    args = parser.parse_args()
    target = ROOT/'report'
    with tempfile.TemporaryDirectory(dir=target) as temp:
        stage = Path(temp)
        build(stage, args.article_only)
        (stage/'values.tex').replace(target/'src/values.tex')
        for name in (('report.pdf',) if args.article_only else ('report.pdf','slides.pdf')):
            (stage/name).replace(target/name)
