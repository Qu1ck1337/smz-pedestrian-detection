"""Итоговые счётчики val, парные интервалы, диагностика IoU и контекст пропусков."""
from __future__ import annotations
from collections import Counter,defaultdict
import csv
import json
from pathlib import Path
import zipfile
import numpy as np
from val_planning import R,KEYS,load_records
from smz.batch_statistics import matrix,evaluate
from smz.geometry import GROUPS,LEVELS,groups_for_box,legacy_bdd_box_to_xyxy
from smz.legacy_bdd import normalize_legacy_frame,exclude_degenerate_boxes
from smz.matching import match_frame
from smz.selection import choose_mode

def main() -> None:
    if not (R/'planning.json').exists(): raise ValueError('Ожидается завершение планирования')
    rows=[]
    for i in range(100):
        batch=json.loads((R/'run'/f'block_{i:03}.json').read_text())
        if len(batch)!=400:raise ValueError(i)
        rows.extend(batch)
    c=load_records(rows);names=c.image_ids;counts=matrix(c)
    census=json.load(open('reports/technical/2026-11-24_data_revision/census_val.json'))
    cref={r['name']:list(r['groups'][g] for g in GROUPS) for r in census['per_image']}
    if set(names)!=set(cref) or len(names)!=10000 or not np.array_equal(c.gt,[cref[n] for n in names]):raise ValueError('Перепись не совпала')
    res=evaluate(counts);rep=evaluate(counts,10000,20261201)
    prefix,idx=np.unique([n.split('-')[0] for n in names],return_inverse=True)
    byprefix=np.zeros((len(prefix),counts.shape[1]),dtype=np.int64)
    np.add.at(byprefix,idx,counts)
    sensitivity=evaluate(byprefix)
    joined={(r['name'],r['level']):r for r in rows}
    statuses=Counter();contexts=defaultdict(Counter);diagnostic=defaultdict(Counter);errors=[]
    paired=defaultdict(Counter)
    shapes=defaultdict(set)
    ignored=Counter()
    for r in rows:
        shapes[r['level']].add(tuple(r['shape']));ignored[r['level']]+=len(r['matches']['ignored_rider'])
    with zipfile.ZipFile('data/annotations/legacy_2018/bdd100k_labels.zip') as archive:
        for name in names:
            member='bdd100k/labels/100k/val/'+Path(name).stem+'.json'
            frame=normalize_legacy_frame(json.loads(archive.read(member)),member)
            frames,_=exclude_degenerate_boxes([frame])
            people=[o for o in frames[0]['labels'] if o['category']=='person']
            if [o['id'] for o in people]!=joined[name,320]['gt_ids']:raise ValueError(name)
            boxes=[legacy_bdd_box_to_xyxy(o['box2d']) for o in people]
            riders=[legacy_bdd_box_to_xyxy(o['box2d']) for o in frames[0]['labels'] if o['category']=='rider']
            groups=[groups_for_box(b,o['attributes'].get('occluded'),o['attributes'].get('truncated')) for b,o in zip(boxes,people)]
            found=[]
            for z in LEVELS:
                row=joined[name,z];found.append({j for _,j in row['matches']['pairs']})
                if 'T' in {g for gs in groups for g in gs}:
                    relaxed=match_frame(row['boxes'],row['scores'],boxes,riders,iou_threshold=.3)
                    relaxed_ids={j for _,j in relaxed.pairs}
                    for j,gs in enumerate(groups):
                        if 'T' in gs:
                            x,y,xx,yy=boxes[j];s=((xx-x)*(yy-y))**.5
                            band='0–2' if s<2 else '2–8' if s<8 else '8–16'
                            for key in ('all',band):
                                d=diagnostic[f'{z}/{key}'];d['gt']+=1;d['tp30']+=j in relaxed_ids;d['tp50']+=j in found[-1]
            for j,(box,o,gs) in enumerate(zip(boxes,people,groups)):
                flags=[j in k for k in found];pat=''.join('1' if v else '0' for v in flags)
                for g in gs:paired[g][pat]+=1
                attrs=o['attributes'];light=frame['attributes'].get('timeofday','unknown')
                for g in gs:
                    for context in (f'light={light}',f'occluded={attrs.get("occluded")}',f'truncated={attrs.get("truncated")}'):
                        d=contexts[g+'/'+context];d['gt']+=1
                        for z,hit in zip(LEVELS,flags):d[str(z)]+=hit
                if pat=='0000' or (flags[3] and not all(flags[:3])):
                    x,y,xx,yy=box
                    errors.append(dict(name=name,id=o['id'],box=box,s=((xx-x)*(yy-y))**.5,h=yy-y,groups=gs,
                                       outcomes=pat,light=light,attrs=attrs,border=min(x,y,1280-xx,720-yy)<=2))
                    statuses['miss_all' if pat=='0000' else 'native_found_smaller_missing']+=1
    with (R/'measurements.csv').open('w',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['imgsz','metric','numerator','denominator','estimate','BCa_lo95','BCa_hi95','quality_lower','quality_upper'])
        for k,z in enumerate(LEVELS):
            for j,g in enumerate((*GROUPS,'FPPI')):
                fp=g=='FPPI';r=res[f'FPPI_{z}' if fp else f'R_{g}_{z}']
                writer.writerow([z,g,c.fp[:,k].sum() if fp else c.tp[:,k,j].sum(),len(names) if fp else c.gt[:,j].sum(),
                    r['estimate'],r['lo95'],r['hi95'],r['lo_quality'] if g in ('S','C') else '',r['hi_quality'] if fp else ''])
    selection_inputs=[dict(imgsz=z,RS_lower=res[f'R_S_{z}']['lo_quality'],RC_lower=res[f'R_C_{z}']['lo_quality'],
                          FPPI_upper=res[f'FPPI_{z}']['hi_quality'],pipeline_p95_ms=None,quality_bounds_family='bonferroni_12_one_sided_alpha_0.05',
                          quality_precision_validated=all(res[k]['lo_quality'] is not None for k in (f'R_S_{z}',f'R_C_{z}',f'FPPI_{z}'))) for z in LEVELS]
    out=dict(n=len(names),metrics=res,second_seed=rep,prefix_sensitivity=sensitivity,n_prefix=len(prefix),
             hypotheses={k:res[k]['lo99'] is not None and res[k]['lo99']>0 for k in KEYS},selection_inputs=selection_inputs,
             selection_rtx=choose_mode(selection_inputs),totals=dict(gt=c.gt.sum(axis=0).tolist(),tp=c.tp.sum(axis=0).tolist(),fp=c.fp.sum(axis=0).tolist()),
             shapes={k:list(v) for k,v in shapes.items()},ignored_rider=ignored,errors=statuses,patterns=paired,contexts=contexts,tiny=diagnostic)
    (R/'analysis.json').write_text(json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False))
    (R/'errors.json').write_text(json.dumps(errors,ensure_ascii=False))
if __name__=='__main__':main()
