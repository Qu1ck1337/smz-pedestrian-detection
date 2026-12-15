"""Дополнительные измерения на CPU Mac. В поле RTX результаты не записываются."""
from __future__ import annotations
import hashlib
import json
import random
from pathlib import Path
from time import perf_counter_ns
import cv2
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.utils.nms import non_max_suppression
from train20_debug import ROOT, WEIGHT_HASH, checked_input, prepare_image, LEVELS

R=ROOT/'reports/technical/2026-12-01_mac_val'
def measure(raw: bytes, level: int, model: torch.nn.Module) -> tuple[float,float]:
    start=perf_counter_ns()
    image=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
    checked_input(image,'timing')
    array,mapping=prepare_image(image,level)
    tensor=torch.from_numpy(array)
    before=perf_counter_ns()
    out=model(tensor)
    after=perf_counter_ns()
    pred=out[0] if isinstance(out,tuple) else out
    det=non_max_suppression(pred.clone(),conf_thres=.25,iou_thres=.7,max_det=300,nc=80)[0].numpy()
    people=det[det[:,5]==0]
    mapping.inverse(people[:,:4])
    end=perf_counter_ns()
    return (after-before)/1e6,(end-start)/1e6

def main() -> None:
    plan=json.loads((R/'timing_plan.json').read_text())
    weights=ROOT/'weights/mac_smoke_yolo11s.pt'
    if hashlib.sha256(weights.read_bytes()).hexdigest()!=WEIGHT_HASH:raise ValueError('Вес модели')
    names=plan['images']
    if len(set(names))!=2000: raise ValueError('Выборка времени')
    images=[(ROOT/'data/mac_val'/n).read_bytes() for n in names]
    model=YOLO(str(weights)).model.cpu().float().eval()
    torch.set_num_threads(4)
    with torch.inference_mode():
        for level in LEVELS:
            for img in images[:100]: measure(img,level,model)
        for k,levels in enumerate(plan['orders']):
            for z in levels:
                file=R/f'time_{k+1}_{z}.npy'
                if file.exists(): continue
                times=np.array([measure(img,z,model) for img in images])
                np.save(file,times)
                print(k+1,z,flush=True)
    stats={}
    for z in LEVELS:
        blocks=[np.load(R/f'time_{i}_{z}.npy') for i in (1,2,3)];stats[z]={}
        for key,a in zip(('1','2','3','pooled'),[*blocks,np.concatenate(blocks)]):
            stats[z][key]=dict(n=len(a),det50=np.median(a[:,0]),det95=np.quantile(a[:,0],.95),
                               pipe50=np.median(a[:,1]),pipe95=np.quantile(a[:,1],.95),over50=np.mean(a[:,1]>50))
    (R/'timing.json').write_text(json.dumps(stats,indent=2))
if __name__=='__main__': main()
