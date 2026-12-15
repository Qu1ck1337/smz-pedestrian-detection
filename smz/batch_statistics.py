"""Совместный парный BCa по кратностям изображений и точному delete-one jackknife."""
from __future__ import annotations
import numpy as np
from scipy.special import ndtr, ndtri
from smz.geometry import GROUPS, LEVELS
from smz.statistics import ImageCounts

def matrix(counts: ImageCounts) -> np.ndarray:
    n=len(counts.image_ids)
    return np.column_stack((counts.gt,counts.tp.reshape(n,-1),counts.fp,np.ones(n,dtype=int)))

def metrics(totals: np.ndarray) -> dict[str,np.ndarray]:
    a=np.asarray(totals)
    if a.ndim!=2 or a.shape[1]!=30 or np.any(a<0):
        raise ValueError('Некорректная таблица суммарных счётчиков')
    with np.errstate(divide='ignore',invalid='ignore'):
        recall=a[:,5:25].reshape(-1,4,5)/a[:,None,:5]
        fp=a[:,25:29]/a[:,29,None]
    out={f'R_{g}_{z}':recall[:,k,j] for k,z in enumerate(LEVELS) for j,g in enumerate(GROUPS)}
    out.update({f'FPPI_{z}':fp[:,k] for k,z in enumerate(LEVELS)})
    ds=recall[:,3,1]-recall[:,1,1]
    dl=recall[:,3,3]-recall[:,1,3]
    mid=recall[:,2,1]-recall[:,1,1]
    high=recall[:,3,1]-recall[:,2,1]
    out.update(delta_S=ds,delta_L=dl,difference=ds-dl,G_mid=mid,G_high=high,H1=ds-.10,
               H2_difference=ds-dl-.05,H2_double=ds-2*dl,H3_gain=.5*mid-high,H3_minimum=mid-.02)
    return out

def samples(table: np.ndarray, repeats: int, seed: int, size: int|None=None) -> np.ndarray:
    if table.ndim!=2 or len(table)<2 or repeats<2 or (size is not None and size<1):
        raise ValueError('Некорректная выборка')
    rng=np.random.default_rng(seed)
    n=len(table)
    table=table.astype(float)
    batches=[]
    for start in range(0,repeats,32):
        draws=rng.integers(n,size=(min(32,repeats-start),size or n))
        weights=np.stack([np.bincount(row,minlength=n) for row in draws])
        batches.append(weights.astype(float) @ table)
    return np.concatenate(batches)

def interval(point: float, draws: np.ndarray, jack: np.ndarray, tails: tuple[float,...]) -> list[float|None]:
    if any(not 0<x<1 for x in tails) or len(draws)<2 or len(jack)<3: raise ValueError('Параметры BCa')
    if not np.isfinite(point) or not np.isfinite(draws).all() or not np.isfinite(jack).all() or np.ptp(draws)<64*np.finfo(float).eps:
        return [None]*len(tails)
    centered=jack.mean()-jack
    if np.ptp(jack)==0 or not np.any(centered): return [None]*len(tails)
    acc=(centered**3).sum()/(6*(centered@centered)**1.5)
    z=ndtri(((draws<point).sum()+.5*(draws==point).sum())/len(draws))
    v=z+ndtri(tails)
    corrected=ndtr(z+v/(1-acc*v))
    if not np.isfinite(corrected).all(): return [None]*len(tails)
    return np.quantile(draws,corrected).tolist()

def evaluate(table: np.ndarray, repeats: int=10000, seed: int=20261012) -> dict[str,dict]:
    total=table.sum(axis=0,keepdims=True)
    observed=metrics(total)
    draws=metrics(samples(table,repeats,seed))
    jack=metrics(total-table)
    out={}
    for key,point_array in observed.items():
        point=float(point_array[0])
        bounds=interval(point,draws[key],jack[key],(.025,.975,.01,.05/12,1-.05/12))
        out[key]=dict(estimate=point if np.isfinite(point) else None,lo95=bounds[0],hi95=bounds[1],lo99=bounds[2],
                      lo_quality=bounds[3],hi_quality=bounds[4],invalid=int((~np.isfinite(draws[key])).sum()))
    return out
