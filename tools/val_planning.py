"""Мощность заданного сценария по центрированным вкладами train-кадров и проверка правого/левого хвоста."""
from pathlib import Path
import json
import sys
import numpy as np
from scipy.special import ndtri
from scipy.stats import binomtest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from smz.batch_statistics import samples,metrics,matrix,evaluate,interval
from smz.statistics import ImageCounts,bca_interval
from smz.geometry import LEVELS
R=Path('reports/technical/2026-12-01_mac_val')
P=Path('reports/technical/2026-12-01_mac_pilot')
KEYS=('H1','H2_difference','H2_double','H3_gain','H3_minimum')

def load_records(rows: list[dict]) -> ImageCounts:
    by={(r['name'],r['level']):r for r in rows}
    names=tuple(sorted({key[0] for key in by}))
    if len(rows)!=len(by) or len(by)!=4*len(names): raise ValueError('Неполные пары')
    for n in names:
        if any(by[n,z]['gt']!=by[n,320]['gt'] or by[n,z]['gt_ids']!=by[n,320]['gt_ids'] for z in LEVELS):
            raise ValueError('Изменился GT')
    return ImageCounts(names,np.array([by[n,320]['gt'] for n in names]),np.array([[by[n,z]['tp'] for z in LEVELS] for n in names]),np.array([[by[n,z]['fp'] for z in LEVELS] for n in names]))

def main() -> None:
    c=load_records(json.loads((P/'run/records.json').read_text()));a=matrix(c);total=a.sum(axis=0,keepdims=True)
    point=metrics(total);jack=metrics(total-a)
    expected=np.array([.05,.07,.09,.015,.09])
    simulation={}
    for n in (2500,5000,10000):
        draws=metrics(samples(a,2000,20261012,n))
        se=np.array([jack[k].std()*np.sqrt(len(a)-1)*np.sqrt(len(a)/n) for k in KEYS])
        passed=np.stack([draws[k]-point[k] for k in KEYS],axis=1)+expected>ndtri(.99)*se
        estimates=passed.mean(axis=0).tolist()+[passed[:,1:3].all(axis=1).mean(),passed[:,3:].all(axis=1).mean()]
        simulation[n]=dict(zip((*KEYS,'H2_joint','H3_joint'),estimates))
    rng=np.random.default_rng(20261201);coverage=np.zeros(3,int)
    for rep in range(1000):
        n=100;num=rng.integers(1,6,n);hits=rng.binomial(num,rng.uniform(.5,.9,n))
        counts=np.column_stack((num,hits));s=counts.sum(axis=0);j=s-counts
        d=samples(counts,10000,rep)
        bounds=interval(s[1]/s[0],d[:,1]/d[:,0],j[:,1]/j[:,0],(.01,.05/12,1-.05/12))
        coverage+=np.array([bounds[0]<=.7,bounds[1]<=.7,.7<=bounds[2]])
    rates=[]
    for x in coverage:
        ci=binomtest(int(x),1000).proportion_ci()
        rates.append(dict(covered=int(x),runs=1000,mc95=[ci.low,ci.high]))
    # Перекрёстная сверка с прямым SciPy BCa на том же пилоте и seed.
    optimized=evaluate(a,1000,832)
    checks={}
    for key in ('H2_double','H3_gain','R_C_1280','FPPI_320'):
        ref=bca_interval(c,key,resamples=1000,seed=832)
        delta=max(abs(ref['lower']-optimized[key]['lo95']),abs(ref['upper']-optimized[key]['hi95']))
        if delta>1e-10: raise ValueError((key,delta))
        checks[key]=delta
    pilot=evaluate(a);replicate=evaluate(a,10000,20261201)
    stability={k:{'lo99_absdiff':abs(pilot[k]['lo99']-replicate[k]['lo99']) if pilot[k]['lo99'] is not None and replicate[k]['lo99'] is not None else None,
                  'quality_bound_absdiff':abs(pilot[k]['hi_quality' if k.startswith('FPPI') else 'lo_quality']-replicate[k]['hi_quality' if k.startswith('FPPI') else 'lo_quality']) if pilot[k]['lo_quality'] is not None and replicate[k]['lo_quality'] is not None else None} for k in pilot}
    (R/'planning.json').write_text(json.dumps(dict(scenario={'delta_S':.15,'delta_L':.03,'G_mid':.11,'G_high':.04},power=simulation,synthetic_coverage=rates,scipy_check=checks,pilot=pilot,seed_stability=stability),indent=2,allow_nan=False))
if __name__=='__main__': main()
