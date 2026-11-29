"""Typeset the Russian article with XeLaTeX and its verified numeric tables."""
import csv
import shutil
import subprocess

import numpy as np
from check_results import ROOT


ARCHIVE = 'ec741e758ca3e909efbeee6d5398ab0ea87b9595'


def archived_csv(path):
    raw = subprocess.check_output(['git', 'show', f'{ARCHIVE}:results/{path}'], cwd=ROOT, text=True)
    return list(csv.DictReader(raw.splitlines()))


def decimal(x, places=2):
    return f'{x:.{places}f}'.replace('.', ',')


def data_source(studies, fisher, audit, comparisons, reductions, pairs):
    commands = []
    def define(name, value):
        commands.append('\\newcommand{\\' + name + '}{' + str(value) + '}')

    base = studies['baseline']
    rows = []
    for model, name in [('majority','Постоянный ответ'),('raw_lr','Линейная по исходным битам'),
                        ('lr','Линейная по признакам задержки'),('mlp','Нейросеть'),
                        ('xor_lr','Модель с известным числом цепочек')]:
        values = [decimal(100*np.mean([r['accuracy'] for r in base if
                  (r['budget'],r['k'],r['model'])==(10256,k,model)]),1) for k in range(1,5)]
        rows.append(' & '.join([name,*values])+r' \\')
    define('BaselineRows','\n'+'\n'.join(rows))
    for name,row in zip(('Majority','Single'),pairs,strict=True):
        define(name+'Delta',decimal(100*row['mean'],3))
        define(name+'Interval',r'['+decimal(100*row['low'],3)+r'\,;\, '+decimal(100*row['high'],3)+']')
    primary = [r for r in comparisons if r['primary']]
    # Two points per design cell. Positive x-error is the half-width of its paired interval.
    for cap, name in [(5,'Five'),(15,'Fifteen')]:
        coords = []
        for r in primary:
            if r['cap']==cap:
                y = 4 - sorted({(p['sigma'],p['budget']) for p in primary}).index((r['sigma'],r['budget']))
                y += .13 if cap==5 else -.13
                coords.append(f"({1000*r['difference']:.8f},{y:.2f}) +- ({1000*(r['ci_high']-r['difference']):.8f},0)")
        define('Forest'+name, ' '.join(coords))
    define('EffectRange',decimal(min(reductions),1)+'–'+decimal(max(reductions),1))
    values = {int(r['repeats']):[] for r in fisher}
    with (ROOT/'results/fisher/trials.csv').open() as csvfile:
        for r in csv.DictReader(csvfile):
            values[int(r['repeats'])].append(float(r['information']))
    draws = []
    ratios = []
    for row in fisher:
        k = int(row['repeats'])
        lo,q1,med,q3,hi = np.percentile(values[k],[5,25,50,75,95])
        draws.append(r'\distrow'+''.join('{'+f'{v:.3f}'+'}' for v in (len(draws)+1,lo,q1,med,q3,hi)))
        ratios.append(decimal(float(row['variance_ratio'])))
    define('DistributionRows','\n'+'\n'.join(draws))
    define('RatioThree',ratios[1])
    define('RatioFive',ratios[2])
    define('MeanRange',decimal(min(float(r['mean']) for r in fisher),1)+'–'+decimal(max(float(r['mean']) for r in fisher),1))
    define('Records',f'{sum(map(len,studies.values())):,}'.replace(',',r'\,'))
    define('PassedTests',len(audit['passed']))
    define('AllTests',len(audit['passed'])+len(audit['not_run']))
    define('Controls',len(audit['controls']))
    confirmation = studies['confirmation']
    for strategy, name in [('single','Single'),('majority_5','Vote'),('soft_5','Fraction')]:
        values = [r['accuracy'] for r in confirmation if r['strategy']==strategy]
        define(name+'Accuracy',decimal(100*np.mean(values)))
    grid = []
    for sigma in (0.,.25,.75):
        for budget in (1024,4096,16384):
            values = [decimal(100*np.mean([r['accuracy'] for r in studies['query_budget']
                      if (r['noise'],r['budget'],r['strategy'])==(sigma,budget,strategy)]),1)
                      for strategy in ('single','majority_3','soft_3','majority_5','soft_5')]
            grid.append(' & '.join([decimal(sigma),f'{budget:,}'.replace(',',r'\,'),*values])+r' \\')
    for method,name in [('lr','Linear'),('xor_lr','Structural')]:
        points = [100*np.mean([r['accuracy'] for r in base if (r['budget'],r['k'],r['model'])==(10256,k,method)])
                  for k in range(1,5)]
        define(name+'Points',' '.join(f'({k},{value:.4f})' for k,value in enumerate(points,1)))
    define('GridRows','\n'+'\n'.join(grid))
    for path, name in [('forecast/metrics.csv','Main'),('forecast/repeat/metrics.csv','Repeat')]:
        forecast = archived_csv(path)
        rows = []
        if name=='Main':
            for method,series in [('baseline','Current'),('ridge','Ridge'),('boosting','Boost')]:
                points = [100*float(next(r['mae'] for r in forecast if (r['regime'],r['model'])==(regime,method)))
                          for regime in ('stable','persistent','volatile')]
                define(series+'Forecast',' '.join(f'({i},{value:.4f})' for i,value in enumerate(points,1)))
        for regime, title in [('stable','Без дрейфа'),('persistent','Устойчивый'),('volatile','Изменчивый')]:
            models = {r['model']:r for r in forecast if r['regime']==regime}
            baseline, ridge, boosting = [models[k] for k in ('baseline','ridge','boosting')]
            values = [decimal(100*float(r['mae'])) for r in (baseline,ridge,boosting)]
            values += [decimal(100*float(ridge[key])) for key in ('mae_gain','gain_ci_low','gain_ci_high')]
            rows.append(' & '.join([title,*values[:4],r'['+values[4]+'; '+values[5]+']'])+r' \\')
        define('Forecast'+name,'\n'+'\n'.join(rows))
    regimes = ('stable','persistent','volatile')
    gains = {(r['source_regime'],r['regime']):100*float(r['mae_gain'])
             for r in archived_csv('forecast/transfer_metrics.csv') if r['model']=='ridge'}
    gains.update({(r['regime'],r['regime']):100*float(r['mae_gain'])
                  for r in archived_csv('forecast/metrics.csv') if r['model']=='ridge'})
    cells = []
    for row,source in enumerate(regimes):
        for col,target in enumerate(regimes):
            gain = gains[source,target]
            color = 'sea' if gain>=0 else 'rust'
            tint = min(45,10+round(4*abs(gain)))
            value = decimal(gain).replace('-', '−')
            cells.append(fr'\transfercell{{{col}}}{{{2-row}}}{{{value}}}{{{color}}}{{{tint}}}')
    define('TransferCells','\n'+'\n'.join(cells))
    observation = [archived_csv('observation_study/'+folder+'metrics.csv') for folder in ('','repeat/')]
    obs_rows = []
    for model,title in [('single','Разные входы'),('majority_naive','Большинство'),
                        ('majority_aware','Большинство с учётом голосования'),('fraction','Доля единиц')]:
        vals = [next(r['accuracy'] for r in table if r['method']==model) for table in observation]
        obs_rows.append(' & '.join([title,*[decimal(100*float(v)) for v in vals]])+r' \\')
    define('ObservationRows','\n'+'\n'.join(obs_rows))
    return '% Generated from verified study records by scripts/article.py.\n'+'\n'.join(commands)+'\n'


def typeset(directory, name):
    shutil.copyfile(ROOT/'report/src/transfer.tex',directory/'transfer.tex')
    filename = name + '.tex'
    shutil.copyfile(ROOT/'report/src'/filename, directory/filename)
    for _ in range(2):
        process = subprocess.run(['xelatex','-interaction=nonstopmode','-halt-on-error',
                                  '-file-line-error',filename],cwd=directory,
                                 stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        if process.returncode:
            raise RuntimeError('\n'.join(process.stdout.splitlines()[-28:]))
    log = (directory/(name+'.log')).read_text()
    if any(w in log for w in ('Overfull \\hbox','Overfull \\vbox','There were undefined references',
                              'There were undefined citations','Missing character:')):
        raise ValueError('\n'.join(line for line in log.splitlines() if any(
            w in line for w in ('Overfull','undefined','Missing character:'))))
