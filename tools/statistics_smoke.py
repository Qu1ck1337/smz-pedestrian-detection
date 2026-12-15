"""Небольшая синтетическая диагностика BCa; не мощность и не результаты BDD100K."""
from __future__ import annotations
import argparse
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from scipy.stats import binomtest
from smz.statistics import ImageCounts, bca_interval
from smz.manifest import write_json_new


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists(): parser.exit(2,'Отчёт уже существует\n')
    rng=np.random.default_rng(20261101)
    covered,valid=0,0
    repetitions,n,B=100,80,999
    for run in range(repetitions):
        number=rng.integers(1,6,n)
        # Один случайный уровень видимости на кадр создаёт кластерную зависимость.
        probabilities=.7+rng.uniform(-.15,.15,n)
        detected=rng.binomial(number,probabilities)
        gt=np.zeros((n,5),dtype=int); gt[:,1]=number
        tp=np.zeros((n,4,5),dtype=int); tp[:,:,1]=detected[:,None]
        c=ImageCounts(tuple(map(str,range(n))),gt,tp,np.zeros((n,4),dtype=int))
        ci=bca_interval(c,'R_S_640',resamples=B,seed=run)
        if ci['status']=='ok':
            valid+=1
            covered+=int(ci['lower']<=.7<=ci['upper'])
    mc=binomtest(covered,repetitions).proportion_ci(confidence_level=.95)
    report={'kind':'synthetic_smoke_not_empirical_power_or_tail_validation',
            'seed':20261101,'datasets':repetitions,'images_per_dataset':n,
            'bootstrap_resamples':B,'nominal_coverage':.95,'known_population_recall':.7,
            'valid_intervals':valid,'covered_including_invalid_as_failure':covered,
            'observed_coverage':covered/repetitions,'monte_carlo_95pct_interval':[mc.low,mc.high],
            'interpretation':'Диагностика одного синтетического сценария. Не подтверждает покрытие хвостов alpha=0.05/12, мощность H1–H3 или достаточность реальных S/C.'}
    write_json_new(args.output,report)
    print(f'Синтетическая диагностика: {covered}/{repetitions}, вычислимых интервалов: {valid}.')


if __name__=='__main__': main()
