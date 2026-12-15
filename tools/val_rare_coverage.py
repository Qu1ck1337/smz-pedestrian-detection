"""Дополнительная проверка хвостов при редкой C и кластерных ложных детекциях."""
from __future__ import annotations
import json
from pathlib import Path
import sys
import numpy as np
from scipy.stats import binomtest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from smz.batch_statistics import interval
R=Path('reports/technical/2026-12-01_mac_val')
def main() -> None:
    g=np.random.default_rng(20261202);output={}
    hist=json.loads(Path('reports/technical/2026-11-24_data_revision/census_val.json').read_text())['C_objects_per_image_histogram_including_zero']
    cluster=np.repeat([int(x) for x in hist],list(hist.values()));n=len(cluster)
    for label,p in [('C_rare',.02),('C_common',.60),('FPPI',.10)]:
        valid=covered=0;reps=400
        for _ in range(reps):
            if label=='FPPI':
                pairs=np.column_stack((np.ones(n,int),g.poisson(g.gamma(1,p,n))))
            else:
                chances=g.beta(9*p,9*(1-p),n)
                pairs=np.column_stack((cluster,g.binomial(cluster,chances)))
            kinds,freq=np.unique(pairs,axis=0,return_counts=True)
            totals=freq @ kinds
            # Мультиномиальные кратности тех же типов кадров задают тот же эмпирический bootstrap.
            dist=g.multinomial(n,freq/n,size=10000) @ kinds
            jk=totals-pairs
            tail=(1-.05/12,) if label=='FPPI' else (.05/12,)
            bound=interval(totals[1]/totals[0],dist[:,1]/dist[:,0],jk[:,1]/jk[:,0],tail)[0]
            if bound is not None:
                valid+=1;covered+=bool(p<=bound if label=='FPPI' else bound<=p)
        ci=binomtest(covered,reps).proportion_ci()
        output[label]=dict(parameter=p,valid=valid,covered=covered,runs=reps,mc95=[ci.low,ci.high],resamples=10000)
    (R/'coverage_rare.json').write_text(json.dumps(output,indent=2))
if __name__=='__main__':main()
